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
NUM_STEPS = int(os.environ.get("NUM_STEPS", "20"))

SOURCES_STR = os.environ.get("SOURCES", "objaverse,lightwheel,aigen_objs")
SOURCES = [x.strip() for x in SOURCES_STR.split(",") if x.strip()]


def make_env():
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

    return gym.make(env_name, cfg=env_cfg).unwrapped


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

        # force shape usually: [num_envs, num_bodies, 3]
        norm = torch.linalg.norm(force, dim=-1)
        flat = norm.reshape(env.num_envs, -1)

        feats.append(flat)

        for i in range(flat.shape[1]):
            names.append(f"{sensor_name}_force_norm_{i}")

    if len(feats) == 0:
        return torch.zeros((env.num_envs, 0), device=env.device), []

    return torch.cat(feats, dim=-1), names


try:
    print("[STEP 2] Creating env...", flush=True)
    env = make_env()
    print("[STEP 2] gym.make OK", flush=True)

    print("[STEP 3] Reset env...", flush=True)
    obs = env.reset()
    print("[STEP 3] reset OK", flush=True)

    contact_feat, contact_names = extract_contact_features(env)

    print("=" * 80)
    print("[CONTACT OBS AFTER RESET]")
    print("contact feature names:", contact_names)
    print("contact feature shape:", tuple(contact_feat.shape))
    print("contact feature tensor:", contact_feat.detach().cpu())
    print("=" * 80)

    action_dim = env.action_space.shape[-1]
    actions = torch.zeros((env.num_envs, action_dim), device=env.device)

    with torch.inference_mode():
        for i in range(NUM_STEPS):
            env.step(actions)

            contact_feat, contact_names = extract_contact_features(env)

            if i in [0, 1, 2, 5, 10, NUM_STEPS - 1]:
                print("=" * 80)
                print(f"[CONTACT OBS STEP {i}]")
                print("contact feature names:", contact_names)
                print("contact feature shape:", tuple(contact_feat.shape))
                print("max contact feature:", contact_feat.max().item() if contact_feat.numel() > 0 else 0.0)
                print("mean contact feature:", contact_feat.mean().item() if contact_feat.numel() > 0 else 0.0)
                print("contact feature tensor:", contact_feat.detach().cpu())
                print("=" * 80)

    print("[RESULT] Contact observation wrapper check finished successfully.", flush=True)

except Exception:
    print("[FAILED]", flush=True)
    traceback.print_exc()

os._exit(0)