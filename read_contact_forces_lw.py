import os
import importlib
import traceback

from isaacsim import SimulationApp

print("[STEP 1] Starting Isaac Sim...", flush=True)
app = SimulationApp({"headless": True})
print("[STEP 1] Isaac Sim started.", flush=True)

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
NUM_ENVS = int(os.environ.get("NUM_ENVS", "1"))
NUM_STEPS = int(os.environ.get("NUM_STEPS", "30"))

SOURCES_STR = os.environ.get("SOURCES", "objaverse,lightwheel,aigen_objs")
SOURCES = [x.strip() for x in SOURCES_STR.split(",") if x.strip()]


def print_contact_forces(env, step_idx):
    print(f"\n[CONTACT] step = {step_idx}", flush=True)

    sensors = getattr(env.scene, "sensors", {})
    print("[CONTACT] sensor names:", list(sensors.keys()), flush=True)

    for name, sensor in sensors.items():
        data = getattr(sensor, "data", None)
        if data is None:
            data = getattr(sensor, "_data", None)

        if data is None:
            print(f"[CONTACT] {name}: no data", flush=True)
            continue

        force = getattr(data, "net_forces_w", None)

        if force is None:
            print(f"[CONTACT] {name}: net_forces_w = None", flush=True)
            continue

        try:
            norm = torch.norm(force, dim=-1)
            print(
                f"[CONTACT] {name}: "
                f"force_shape={tuple(force.shape)}, "
                f"max_norm={norm.max().item():.6f}, "
                f"mean_norm={norm.mean().item():.6f}",
                flush=True,
            )
        except Exception as e:
            print(f"[CONTACT] {name}: failed to read force: {repr(e)}", flush=True)


try:
    print("[STEP 2] Parsing env cfg...", flush=True)

    env_cfg = parse_env_cfg(
        scene_backend="robocasa",
        task_backend="robocasa",
        task_name=TASK,
        robot_name=ROBOT,
        scene_name=LAYOUT,
        robot_scale=1.0,
        device=DEVICE,
        num_envs=NUM_ENVS,
        use_fabric=True,
        first_person_view=False,
        enable_cameras=False,
        execute_mode=ExecuteMode.EVAL,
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

    print("[STEP 3] Creating env...", flush=True)
    env = gym.make(env_name, cfg=env_cfg).unwrapped
    print("[STEP 3] gym.make OK", flush=True)

    print("[STEP 4] Reset env...", flush=True)
    env.reset()
    print("[STEP 4] reset OK", flush=True)

    action_dim = env.action_space.shape[-1]
    actions = torch.zeros((env.num_envs, action_dim), device=env.device)

    print_contact_forces(env, "after_reset")

    with torch.inference_mode():
        for i in range(NUM_STEPS):
            env.step(actions)

            if i in [0, 1, 2, 5, 10, NUM_STEPS - 1]:
                print_contact_forces(env, i)

    print("\n[RESULT] Contact force reading finished successfully.", flush=True)

except Exception:
    print("[FAILED]", flush=True)
    traceback.print_exc()

os._exit(0)