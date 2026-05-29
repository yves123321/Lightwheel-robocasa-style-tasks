import os
import time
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
NUM_STEPS = int(os.environ.get("NUM_STEPS", "200"))

SOURCES_STR = os.environ.get("SOURCES", "objaverse,lightwheel,aigen_objs")
SOURCES = [x.strip() for x in SOURCES_STR.split(",") if x.strip()]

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

    print("[STEP 5] Warmup...", flush=True)
    with torch.inference_mode():
        for _ in range(10):
            env.step(actions)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        print("[STEP 6] Benchmarking...", flush=True)
        t0 = time.perf_counter()

        for _ in range(NUM_STEPS):
            env.step(actions)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t1 = time.perf_counter()

    elapsed = t1 - t0
    sim_steps_per_sec = NUM_STEPS / elapsed
    env_steps_per_sec = env.num_envs * NUM_STEPS / elapsed

    print("=" * 80, flush=True)
    print("[RESULT]", flush=True)
    print(f"task                : {TASK}", flush=True)
    print(f"robot               : {ROBOT}", flush=True)
    print(f"layout              : {LAYOUT}", flush=True)
    print(f"num_envs            : {env.num_envs}", flush=True)
    print(f"num_steps           : {NUM_STEPS}", flush=True)
    print(f"elapsed_time_sec    : {elapsed:.4f}", flush=True)
    print(f"sim_steps_per_sec   : {sim_steps_per_sec:.2f}", flush=True)
    print(f"env_steps_per_sec   : {env_steps_per_sec:.2f}", flush=True)
    print("=" * 80, flush=True)

except Exception:
    print("[FAILED]", flush=True)
    traceback.print_exc()

os._exit(0)