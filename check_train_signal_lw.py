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
NUM_ENVS = int(os.environ.get("NUM_ENVS", "1"))
NUM_STEPS = int(os.environ.get("NUM_STEPS", "50"))
OUT = Path(os.environ.get("OUT", "train_signal_summary.txt"))

SOURCES_STR = os.environ.get("SOURCES", "objaverse,lightwheel,aigen_objs")
SOURCES = [x.strip() for x in SOURCES_STR.split(",") if x.strip()]


def write(x):
    print(x, flush=True)
    with OUT.open("a") as f:
        f.write(str(x) + "\n")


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
        execute_mode=ExecuteMode.TRAIN,
        seed=42,
        sources=SOURCES,
        object_projects=[],
        headless_mode=True,
        usd_simplify=False,
    )

    env_name = f"Robocasa-{TASK}-{ROBOT}-Train-v0"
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
    write("execute_mode=TRAIN")

    env = make_env()

    write("[MANAGERS]")
    try:
        write(f"reward_manager={env.reward_manager}")
    except Exception as e:
        write(f"reward_manager_error={repr(e)}")

    try:
        write(f"termination_manager={env.termination_manager}")
    except Exception as e:
        write(f"termination_manager_error={repr(e)}")

    out = env.reset()
    write("[RESET OK]")

    action_dim = env.action_space.shape[-1]
    actions = torch.zeros((env.num_envs, action_dim), device=env.device)

    total_reward = torch.zeros((env.num_envs,), device=env.device)
    any_done = torch.zeros((env.num_envs,), dtype=torch.bool, device=env.device)

    with torch.inference_mode():
        for i in range(NUM_STEPS):
            step_out = env.step(actions)

            # Gymnasium usually returns obs, reward, terminated, truncated, info
            if isinstance(step_out, tuple) and len(step_out) >= 5:
                obs, reward, terminated, truncated, info = step_out[:5]
                done = torch.logical_or(terminated, truncated)
            elif isinstance(step_out, tuple) and len(step_out) >= 4:
                obs, reward, done, info = step_out[:4]
            else:
                write(f"[STEP {i}] unexpected_step_out_type={type(step_out)}")
                continue

            if not isinstance(reward, torch.Tensor):
                reward = torch.as_tensor(reward, device=env.device)

            if not isinstance(done, torch.Tensor):
                done = torch.as_tensor(done, device=env.device)

            total_reward += reward.reshape(-1)
            any_done |= done.reshape(-1).bool()

            if i in [0, 1, 2, 5, 10, NUM_STEPS - 1]:
                write(f"[STEP {i}]")
                write(f"reward={reward.detach().cpu().reshape(-1).tolist()}")
                write(f"done={done.detach().cpu().reshape(-1).tolist()}")
                write(f"info_keys={list(info.keys()) if isinstance(info, dict) else type(info)}")

                if isinstance(info, dict):
                    for k, v in info.items():
                        if "success" in str(k).lower() or "reward" in str(k).lower() or "termination" in str(k).lower():
                            write(f"info[{k}]={v}")

    write("[SUMMARY]")
    write(f"total_reward={total_reward.detach().cpu().tolist()}")
    write(f"any_done={any_done.detach().cpu().tolist()}")
    write("[RESULT] OK")

except Exception:
    write("[FAILED]")
    with OUT.open("a") as f:
        traceback.print_exc(file=f)
    traceback.print_exc()

os._exit(0)