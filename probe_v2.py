import sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})

import gymnasium as gym
import torch
import importlib

for m in ["lw_benchhub_tasks", "lw_benchhub_tasks.lightwheel_libero_tasks",
          "lw_benchhub_tasks.lightwheel_libero_tasks.libero_90"]:
    importlib.import_module(m)

from lw_benchhub.utils.env import ExecuteMode, parse_env_cfg

env_cfg = parse_env_cfg(
    scene_backend="robocasa", task_backend="robocasa",
    task_name="L90K1OpenTheTopDrawerOfTheCabinet",
    robot_name="DoublePiper-Abs", scene_name="libero-1-1",
    robot_scale=1.0, device="cuda:0", num_envs=1,
    use_fabric=True, first_person_view=False, enable_cameras=False,
    execute_mode=ExecuteMode.EVAL, seed=42,
    sources=["objaverse","lightwheel","aigen_objs"], object_projects=[],
    headless_mode=True, usd_simplify=False,
)
env_name = "Robocasa-L90K1OpenTheTopDrawerOfTheCabinet-DoublePiper-Abs-v0"
env_cfg.env_name = env_name
if env_name in gym.envs.registry:
    gym.envs.registry.pop(env_name)
gym.register(id=env_name, entry_point="isaaclab.envs:ManagerBasedRLEnv",
             kwargs={}, disable_env_checker=True)
env = gym.make(env_name, cfg=env_cfg).unwrapped
env.reset()

print("XXXX articulations:", list(env.scene._articulations.keys()), file=sys.stderr, flush=True)
print("XXXX rigid_objects:", list(env.scene.rigid_objects.keys()) if hasattr(env.scene, "rigid_objects") else "?", file=sys.stderr, flush=True)
print("XXXX sensors:", list(env.scene.sensors.keys()), file=sys.stderr, flush=True)

for k in env.scene._articulations.keys():
    art = env.scene._articulations[k]
    print(f"XXXX articulation '{k}': joint_pos shape =", art.data.joint_pos.shape, "values =", art.data.joint_pos.detach().cpu().tolist(), file=sys.stderr, flush=True)

if "ee_frame" in env.scene.sensors:
    ee = env.scene.sensors["ee_frame"]
    print("XXXX ee_frame target_pos_w shape:", ee.data.target_pos_w.shape, file=sys.stderr, flush=True)
    print("XXXX ee_frame target_pos_w:", ee.data.target_pos_w.detach().cpu().tolist(), file=sys.stderr, flush=True)

import os
os._exit(0)
