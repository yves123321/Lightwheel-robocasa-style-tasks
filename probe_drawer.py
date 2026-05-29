import os
import importlib
import traceback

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

TASK = "L90K1OpenTheTopDrawerOfTheCabinet"
ROBOT = "DoublePiper-Abs"
LAYOUT = "libero-1-1"

def make_env():
    env_cfg = parse_env_cfg(
        scene_backend="robocasa", task_backend="robocasa",
        task_name=TASK, robot_name=ROBOT, scene_name=LAYOUT,
        robot_scale=1.0, device="cuda:0", num_envs=1,
        use_fabric=True, first_person_view=False, enable_cameras=False,
        execute_mode=ExecuteMode.EVAL, seed=42,
        sources=["objaverse","lightwheel","aigen_objs"], object_projects=[],
        headless_mode=True, usd_simplify=False,
    )
    env_name = f"Robocasa-{TASK}-{ROBOT}-v0"
    env_cfg.env_name = env_name
    if env_name in gym.envs.registry:
        gym.envs.registry.pop(env_name)
    gym.register(id=env_name, entry_point="isaaclab.envs:ManagerBasedRLEnv",
                 kwargs={}, disable_env_checker=True)
    return gym.make(env_name, cfg=env_cfg).unwrapped

try:
    env = make_env()
    env.reset()
    print("=" * 80)
    print("[PROBE] Scene articulations:", list(env.scene._articulations.keys()) if hasattr(env.scene, "_articulations") else "N/A")
    print("[PROBE] Scene sensors:", list(env.scene.sensors.keys()))
    
    # 探测 task 对象里有没有 drawer
    task = getattr(env, "task", None) or getattr(env.cfg, "task", None)
    print("[PROBE] task object:", task)
    if task is not None:
        print("[PROBE] task attrs:", [a for a in dir(task) if not a.startswith("_")][:30])
        drawer = getattr(task, "drawer", None)
        print("[PROBE] task.drawer:", drawer)
        if drawer is not None:
            print("[PROBE] drawer attrs:", [a for a in dir(drawer) if not a.startswith("_")][:30])
            # 看 joint info
            jinfo = getattr(drawer, "_joint_infos", None)
            print("[PROBE] drawer._joint_infos:", jinfo)
            # 试试 get_door_state
            try:
                state = drawer.get_door_state(env)
                print("[PROBE] drawer.get_door_state(env):", state)
            except Exception as e:
                print("[PROBE] get_door_state error:", repr(e))
    
    # 探测 articulations 里是不是有 cabinet
    if hasattr(env.scene, "_articulations"):
        for k, art in env.scene._articulations.items():
            jp = art.data.joint_pos if hasattr(art.data, "joint_pos") else None
            print(f"[PROBE] articulation '{k}': joint_pos shape =", jp.shape if jp is not None else "None")
            if jp is not None and jp.shape[-1] < 20:
                print(f"  joint_pos values:", jp.detach().cpu().tolist())
    
    print("=" * 80)
    print("[RESULT] probe finished")
except Exception:
    print("[FAILED]")
    traceback.print_exc()

import os as _os
_os._exit(0)
