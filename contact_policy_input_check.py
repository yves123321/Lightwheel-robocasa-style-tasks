import os
import importlib
import traceback
from pathlib import Path

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import gymnasium as gym
import torch

for m in [
    "lw_benchhub_tasks",
    "lw_benchhub_tasks.lightwheel_robocasa_tasks",
    "lw_benchhub_tasks.lightwheel_robocasa_tasks.single_stage",
    "lw_benchhub_tasks.lightwheel_robocasa_tasks.multi_stage",
]:
    importlib.import_module(m)

from lw_benchhub.utils.env import ExecuteMode, parse_env_cfg

TASK = os.environ.get("TASK", "L90K1PutTheBlackBowlOnThePlate")
ROBOT = os.environ.get("ROBOT", "DoublePiper-Abs")
LAYOUT = os.environ.get("LAYOUT", "libero-1-1")
DEVICE = os.environ.get("DEVICE", "cuda:0")
RL = os.environ.get("RL", "")
MODE = os.environ.get("MODE", "EVAL").upper()
NUM_ENVS = int(os.environ.get("NUM_ENVS", "1"))
NUM_STEPS = int(os.environ.get("NUM_STEPS", "30"))
USE_CONTACT = int(os.environ.get("USE_CONTACT", "0"))
OUT = Path(os.environ.get("OUT", "policy_input_summary.txt"))

SOURCES_STR = os.environ.get("SOURCES", "objaverse,lightwheel,aigen_objs")
SOURCES = [x.strip() for x in SOURCES_STR.split(",") if x.strip()]


def write(line):
    print(line, flush=True)
    with OUT.open("a") as f:
        f.write(line + "\n")


def make_env():
    env_cfg = parse_env_cfg(
        scene_backend="robocasa",
        task_backend="robocasa",
        task_name=TASK,
        rl_name=RL if RL else None,
        robot_name=ROBOT,
        scene_name=LAYOUT,
        robot_scale=1.0,
        device=DEVICE,
        num_envs=NUM_ENVS,
        use_fabric=True,
        first_person_view=False,
        enable_cameras=False,
        execute_mode=ExecuteMode.TRAIN if MODE == "TRAIN" else ExecuteMode.EVAL,
        seed=42,
        sources=SOURCES,
        object_projects=[],
        headless_mode=True,
        usd_simplify=False,
    )

    env_name = f"Robocasa-{TASK}-{ROBOT}-v0"
    env_cfg.env_name = env_name

    if env_name in gym.envs.registry:
        gym.envs.registry.pop(env_name)

    gym.register(
        id=env_name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={},
        disable_env_checker=True,
    )

    return gym.make(env_name, cfg=env_cfg).unwrapped


def get_obs(out):
    if isinstance(out, tuple):
        return out[0]
    return out


def flatten_obs(obs, num_envs, device):
    chunks = []

    def visit(x):
        if isinstance(x, torch.Tensor):
            chunks.append(x.to(device).reshape(num_envs, -1).float())
        elif isinstance(x, dict):
            for v in x.values():
                visit(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)

    visit(obs)

    if not chunks:
        return torch.zeros((num_envs, 0), device=device)

    return torch.cat(chunks, dim=-1)


def extract_contact_features(env):
    feats = []
    names = []

    sensors = getattr(env.scene, "sensors", {})

    for sensor_name, sensor in sensors.items():
        data = getattr(sensor, "data", None)
        if data is None:
            data = getattr(sensor, "_data", None)
        if data is None:
            continue

        force = getattr(data, "net_forces_w", None)
        if force is None:
            continue

        norm = torch.linalg.norm(force, dim=-1)
        flat = norm.reshape(env.num_envs, -1)
        feats.append(flat)

        for i in range(flat.shape[1]):
            names.append(f"{sensor_name}_force_norm_{i}")

    if not feats:
        return torch.zeros((env.num_envs, 0), device=env.device), []

    return torch.cat(feats, dim=-1), names


def make_policy_input(env, obs):
    base = flatten_obs(obs, env.num_envs, env.device)
    contact, names = extract_contact_features(env)

    if USE_CONTACT:
        policy_input = torch.cat([base, contact], dim=-1)
    else:
        policy_input = base

    return policy_input, base, contact, names


try:
    if OUT.exists():
        OUT.unlink()

    write("[START]")
    write(f"task={TASK}")
    write(f"robot={ROBOT}")
    write(f"layout={LAYOUT}")
    write(f"num_envs={NUM_ENVS}")
    write(f"device={DEVICE}")
    write(f"rl={RL}")
    write(f"mode={MODE}")
    write(f"use_contact={USE_CONTACT}")

    env = make_env()
    obs = get_obs(env.reset())

    policy_input, base, contact, names = make_policy_input(env, obs)

    write("[AFTER_RESET]")
    write(f"base_obs_shape={tuple(base.shape)}")
    write(f"contact_obs_shape={tuple(contact.shape)}")
    write(f"policy_input_shape={tuple(policy_input.shape)}")
    write(f"contact_names={names}")

    action_dim = env.action_space.shape[-1]
    actions = torch.zeros((env.num_envs, action_dim), device=env.device)

    with torch.inference_mode():
        for i in range(NUM_STEPS):
            obs = get_obs(env.step(actions))
            policy_input, base, contact, names = make_policy_input(env, obs)

            if i in [0, 1, 2, 5, 10, NUM_STEPS - 1]:
                write(f"[STEP {i}]")
                write(f"base_obs_shape={tuple(base.shape)}")
                write(f"contact_obs_shape={tuple(contact.shape)}")
                write(f"policy_input_shape={tuple(policy_input.shape)}")
                write(f"contact_max={contact.max().item() if contact.numel() else 0.0}")
                write(f"contact_mean={contact.mean().item() if contact.numel() else 0.0}")

    write("[RESULT] OK")

except Exception:
    write("[FAILED]")
    with OUT.open("a") as f:
        traceback.print_exc(file=f)
    traceback.print_exc()

os._exit(0)