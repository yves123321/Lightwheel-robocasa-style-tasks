"""
Minimal PPO training on OpenDrawer task.
Compares USE_CONTACT=0 (no contact in obs) vs USE_CONTACT=1 (contact in obs).
Self-contained: does NOT use LW-BenchHub's RL config system.
"""
import os
import sys
import time
import importlib
import json
from pathlib import Path

from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Import lw_benchhub tasks
for m in ["lw_benchhub_tasks", "lw_benchhub_tasks.lightwheel_libero_tasks",
          "lw_benchhub_tasks.lightwheel_libero_tasks.libero_90"]:
    importlib.import_module(m)

from lw_benchhub.utils.env import ExecuteMode, parse_env_cfg

# ============================================================
# CONFIG
# ============================================================
TASK = "L90K1OpenTheTopDrawerOfTheCabinet"
ROBOT = "DoublePiper-Abs"
LAYOUT = "libero-1-1"
DEVICE = "cuda:0"

NUM_ENVS = int(os.environ.get("NUM_ENVS", "8"))
NUM_ITER = int(os.environ.get("NUM_ITER", "50"))    # PPO iterations
STEPS_PER_ITER = int(os.environ.get("STEPS_PER_ITER", "32"))  # steps per env per iter
USE_CONTACT = int(os.environ.get("USE_CONTACT", "0"))
SEED = int(os.environ.get("SEED", "42"))
OUT = Path(os.environ.get("OUT", "drawer_rl_summary.json"))

# PPO hyperparams (minimal)
LR = 3e-4
GAMMA = 0.99
GAE_LAM = 0.95
CLIP = 0.2
EPOCHS = 4
MINIBATCH = 64
ENTROPY_COEF = 0.005
VALUE_COEF = 0.5

print(f"[CFG] USE_CONTACT={USE_CONTACT} NUM_ENVS={NUM_ENVS} NUM_ITER={NUM_ITER} SEED={SEED}", flush=True)


def make_env():
    env_cfg = parse_env_cfg(
        scene_backend="robocasa", task_backend="robocasa",
        task_name=TASK, robot_name=ROBOT, scene_name=LAYOUT,
        robot_scale=1.0, device=DEVICE, num_envs=NUM_ENVS,
        use_fabric=True, first_person_view=False, enable_cameras=False,
        execute_mode=ExecuteMode.EVAL, seed=SEED,
        sources=["objaverse", "lightwheel", "aigen_objs"], object_projects=[],
        headless_mode=True, usd_simplify=False,
    )
    env_name = f"Robocasa-{TASK}-{ROBOT}-RL-v0"
    env_cfg.env_name = env_name
    if env_name in gym.envs.registry:
        gym.envs.registry.pop(env_name)
    gym.register(id=env_name, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                 kwargs={}, disable_env_checker=True)
    return gym.make(env_name, cfg=env_cfg).unwrapped


def extract_obs(env_obs_dict, env_unwrapped):
    """
    Build observation vector. env_obs_dict is what gym.step returns (dict-like).
    Returns torch.Tensor of shape (num_envs, obs_dim).
    """
    chunks = []
    def visit(x):
        if isinstance(x, torch.Tensor):
            chunks.append(x.reshape(NUM_ENVS, -1).float())
        elif isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
    visit(env_obs_dict)
    
    if len(chunks) == 0:
        base_obs = torch.zeros((NUM_ENVS, 0), device=DEVICE)
    else:
        base_obs = torch.cat(chunks, dim=-1)
    
    if USE_CONTACT:
        # Read contact force from plate_contact sensor
        sensor = env_unwrapped.scene.sensors.get("plate_contact", None)
        if sensor is not None and sensor.data.net_forces_w is not None:
            force = sensor.data.net_forces_w  # (num_envs, num_bodies, 3)
            contact_norm = torch.linalg.norm(force, dim=-1).reshape(NUM_ENVS, -1)
        else:
            contact_norm = torch.zeros((NUM_ENVS, 1), device=DEVICE)
        return torch.cat([base_obs, contact_norm], dim=-1)
    return base_obs


def compute_reward(env_unwrapped):
    """
    Custom dense reward for OpenDrawer task.
      r_progress  = top-drawer joint position * 10        (want large)
      r_distance  = -dist(right_ee, drawer)               (want small dist)
      r_success   = 100 if top joint > 0.99 else 0
    """
    drawer = env_unwrapped.scene._articulations["storage_furniture_right_group_1"]
    drawer_joint_pos = drawer.data.joint_pos  # (num_envs, 3)
    top_joint = drawer_joint_pos[:, 0]  # top drawer joint
    
    # Drawer root position
    drawer_pos = drawer.data.root_pos_w  # (num_envs, 3)
    
    # Right arm ee position (target_pos_w shape: (num_envs, 2, 3), index 1 is ee_tcp_r)
    ee_frame = env_unwrapped.scene.sensors["ee_frame"]
    ee_r = ee_frame.data.target_pos_w[:, 1, :]  # right ee position
    
    distance = torch.linalg.norm(ee_r - drawer_pos, dim=-1)
    
    r_progress = top_joint * 10.0
    r_distance = -distance * 0.5
    r_success = (top_joint > 0.99).float() * 100.0
    
    return r_progress + r_distance + r_success


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden=128):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.actor_mean = nn.Linear(hidden, action_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        self.critic = nn.Linear(hidden, 1)
    
    def forward(self, x):
        h = self.shared(x)
        return self.actor_mean(h), self.actor_log_std.expand_as(self.actor_mean(h)), self.critic(h)
    
    def get_action(self, x):
        mean, log_std, value = self(x)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        return action, log_prob, value.squeeze(-1)
    
    def evaluate(self, x, action):
        mean, log_std, value = self(x)
        std = log_std.exp()
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value.squeeze(-1)


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    
    print(f"[INIT] Creating env...", flush=True)
    env = make_env()
    obs_dict_or_tuple = env.reset()
    obs_dict = obs_dict_or_tuple[0] if isinstance(obs_dict_or_tuple, tuple) else obs_dict_or_tuple
    
    obs = extract_obs(obs_dict, env)
    obs_dim = obs.shape[-1]
    action_dim = env.action_space.shape[-1]
    print(f"[INIT] obs_dim={obs_dim} action_dim={action_dim} num_envs={NUM_ENVS}", flush=True)
    
    model = ActorCritic(obs_dim, action_dim).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    
    summary = {
        "config": {
            "task": TASK, "robot": ROBOT, "layout": LAYOUT,
            "use_contact": USE_CONTACT, "num_envs": NUM_ENVS,
            "num_iter": NUM_ITER, "steps_per_iter": STEPS_PER_ITER,
            "seed": SEED, "obs_dim": obs_dim, "action_dim": action_dim,
        },
        "iterations": [],
    }
    
    t_start = time.time()
    for it in range(NUM_ITER):
        # Rollout
        obs_buf, act_buf, logp_buf, val_buf, rew_buf = [], [], [], [], []
        
        for step in range(STEPS_PER_ITER):
            with torch.no_grad():
                action, log_prob, value = model.get_action(obs)
            
            # Clip action to reasonable range
            action_clipped = action.clamp(-1.0, 1.0)
            
            step_out = env.step(action_clipped)
            new_obs_dict = step_out[0] if isinstance(step_out, tuple) else step_out
            
            reward = compute_reward(env)
            
            obs_buf.append(obs)
            act_buf.append(action)
            logp_buf.append(log_prob)
            val_buf.append(value)
            rew_buf.append(reward)
            
            obs = extract_obs(new_obs_dict, env)
        
        # Get last value
        with torch.no_grad():
            _, _, last_val = model.get_action(obs)
        
        # GAE
        rew_buf = torch.stack(rew_buf)  # (steps, num_envs)
        val_buf = torch.stack(val_buf + [last_val])  # (steps+1, num_envs)
        adv_buf = torch.zeros_like(rew_buf)
        gae = 0
        for t in reversed(range(STEPS_PER_ITER)):
            delta = rew_buf[t] + GAMMA * val_buf[t+1] - val_buf[t]
            gae = delta + GAMMA * GAE_LAM * gae
            adv_buf[t] = gae
        ret_buf = adv_buf + val_buf[:-1]
        
        # Flatten
        obs_flat = torch.cat(obs_buf, dim=0)
        act_flat = torch.cat(act_buf, dim=0)
        logp_flat = torch.cat(logp_buf, dim=0)
        adv_flat = adv_buf.reshape(-1)
        ret_flat = ret_buf.reshape(-1)
        
        # Normalize advantage
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
        
        # PPO update
        n_samples = obs_flat.shape[0]
        for epoch in range(EPOCHS):
            idx = torch.randperm(n_samples, device=DEVICE)
            for start in range(0, n_samples, MINIBATCH):
                mb = idx[start:start+MINIBATCH]
                new_logp, entropy, new_val = model.evaluate(obs_flat[mb], act_flat[mb])
                
                ratio = (new_logp - logp_flat[mb]).exp()
                surr1 = ratio * adv_flat[mb]
                surr2 = ratio.clamp(1-CLIP, 1+CLIP) * adv_flat[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.mse_loss(new_val, ret_flat[mb])
                ent_loss = -entropy.mean()
                
                loss = policy_loss + VALUE_COEF * value_loss + ENTROPY_COEF * ent_loss
                
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
        
        # Log
        mean_rew = rew_buf.mean().item()
        max_rew = rew_buf.max().item()
        drawer = env.scene._articulations["storage_furniture_right_group_1"]
        top_joint_now = drawer.data.joint_pos[:, 0].mean().item()
        
        elapsed = time.time() - t_start
        log_entry = {
            "iter": it,
            "mean_reward": mean_rew,
            "max_reward": max_rew,
            "top_joint_pos": top_joint_now,
            "elapsed_sec": elapsed,
        }
        summary["iterations"].append(log_entry)
        
        print(f"[ITER {it:3d}] mean_rew={mean_rew:+.3f} max_rew={max_rew:+.3f} "
              f"top_joint={top_joint_now:.3f} elapsed={elapsed:.1f}s", flush=True)
    
    # Save summary
    with OUT.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Summary saved to {OUT}", flush=True)
    print(f"[DONE] Total time: {time.time() - t_start:.1f}s", flush=True)


try:
    main()
except Exception:
    import traceback
    traceback.print_exc()

import os as _os
_os._exit(0)
