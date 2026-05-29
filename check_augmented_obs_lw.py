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

TASK = os.environ.get("TASK", "L90K1PutTheBlackBowlOnThePlate")
ROBOT = os.environ.get("ROBOT", "DoublePiper-Abs")
LAYOUT = os.environ.get("LAYOUT", "libero-1-1")
DEVICE = os.environ.get("DEVICE", "cuda:0")
NUM_ENVS = int(os.environ.get("NUM_ENVS", "1"))
NUM_STEPS = int(os.environ.get("NUM_STEPS", "30"))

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


def get_obs_from_reset_or_step(out):
    if isinstance(out, tuple):
        return out[0]
    return out


def flatten_obs(obs, num_envs, device):
    chunks = []

    def visit(x):
        if x is None:
            return

        if isinstance(x, torch.Tensor):
            t = x.to(device)
            if t.ndim == 1:
                t = t.reshape(num_envs, -1)
            else:
                t = t.reshape(num_envs, -1)
            chunks.append(t.float())

        elif isinstance(x, dict):
            for v in x.values():
                visit(v)

        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)

    visit(obs)

    if len(chunks) == 0:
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

    if len(feats) == 0:
        return torch.zeros((env.num_envs, 0), device=env.device), []

    return torch.cat(feats, dim=-1), names


try:
    env = make_env()
    reset_out = env.reset()
    obs = get_obs_from_reset_or_step(reset_out)

    base_obs = flatten_obs(obs, env.num_envs, env.device)
    contact_obs, contact_names = extract_contact_features(env)
    aug_obs = torch.cat([base_obs, contact_obs], dim=-1)

    print("=" * 80)
    print("[AUGMENTED OBS AFTER RESET]")
    print(f"task                : {TASK}")
    print(f"robot               : {ROBOT}")
    print(f"layout              : {LAYOUT}")
    print(f"num_envs            : {env.num_envs}")
    print(f"base_obs_shape      : {tuple(base_obs.shape)}")
    print(f"contact_obs_shape   : {tuple(contact_obs.shape)}")
    print(f"aug_obs_shape       : {tuple(aug_obs.shape)}")
    print(f"contact_names       : {contact_names}")
    print("=" * 80)

    action_dim = env.action_space.shape[-1]
    actions = torch.zeros((env.num_envs, action_dim), device=env.device)

    with torch.inference_mode():
        for i in range(NUM_STEPS):
            step_out = env.step(actions)
            obs = get_obs_from_reset_or_step(step_out)

            base_obs = flatten_obs(obs, env.num_envs, env.device)
            contact_obs, contact_names = extract_contact_features(env)
            aug_obs = torch.cat([base_obs, contact_obs], dim=-1)

            if i in [0, 1, 2, 5, 10, NUM_STEPS - 1]:
                print("=" * 80)
                print(f"[AUGMENTED OBS STEP {i}]")
                print(f"base_obs_shape      : {tuple(base_obs.shape)}")
                print(f"contact_obs_shape   : {tuple(contact_obs.shape)}")
                print(f"aug_obs_shape       : {tuple(aug_obs.shape)}")
                print(f"contact_max         : {contact_obs.max().item() if contact_obs.numel() > 0 else 0.0}")
                print(f"contact_mean        : {contact_obs.mean().item() if contact_obs.numel() > 0 else 0.0}")
                print("=" * 80)

    print("[RESULT] Augmented observation check finished successfully.")

except Exception:
    print("[FAILED]")
    traceback.print_exc()

os._exit(0)