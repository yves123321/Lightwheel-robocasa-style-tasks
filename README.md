# RoboCasa-style Tasks in Isaac Sim / Lightwheel

This repository snapshot is used for a feasibility study: can RoboCasa-style kitchen manipulation tasks, originally built around MuJoCo, be run or adapted in NVIDIA Isaac Sim / Lightwheel so that large numbers of parallel simulation environments can be used for higher-throughput training and evaluation?

The current code is not a full RoboCasa migration. It contains two related experiment tracks:

- Early Isaac Sim proxy experiments: simplified `ButtonPressProxy` tasks outside this LW-BenchHub tree, used to validate parallel scene construction and step-throughput measurement.
- Lightwheel / LW-BenchHub experiments: real Lightwheel RoboCasa/LIBERO-style tasks running in Isaac Sim / Isaac Lab, with benchmark scripts and contact-observation probes in this repository.

The most important current result is that the real Lightwheel task `L90K1PutTheBlackBowlOnThePlate` with `DoublePiper-Abs` in layout `libero-1-1` runs with multiple parallel environments on `cuda:0`, and environment throughput scales nearly linearly up to 16 environments in the recorded benchmark.

## Directory Structure

Important paths in this workspace:

```text
/home/ubuntu/isaacsim_mycode/
  isaac_button_gpu_benchmark*.py       # early Isaac Sim ButtonPressProxy benchmarks
  speed_results-*.csv                  # early proxy benchmark CSVs
  gpu_check.log, test_gpu16.log        # GPU Dynamics API/debug logs

/home/ubuntu/isaacsim_mycode/optionB_lightwheel/
  envs/lw_benchhub/                    # local conda environment used in logs
  logs/                                # raw experiment logs and intermediate summaries
  final_results/                       # curated result summaries used by this README
  src/LW-BenchHub/                     # Lightwheel / LW-BenchHub source tree
```

Inside `src/LW-BenchHub/`:

```text
bench_robocasa_lw.py                  # throughput benchmark for Lightwheel RoboCasa tasks
read_contact_forces_lw.py             # reads ContactSensor data.net_forces_w from env.scene.sensors
check_augmented_obs_lw.py             # prints base/contact/augmented observation shapes
check_augmented_obs_summary.py        # same idea as above, but writes a compact summary file
contact_policy_input_check.py         # toggles USE_CONTACT and reports policy input shape
check_contact_obs_wrapper.py          # contact-feature extraction smoke test
check_contact_obs_drawer.py           # drawer-task variant of contact observation smoke test
check_train_signal_lw.py              # TRAIN-mode smoke test; prints reward/done/info signals
drawer_rl_train.py                    # minimal experimental PPO loop for drawer contact/no-contact comparison
analyze_drawer_rl.py                  # analyzes two drawer RL JSON outputs
analyze_drawer_rl_multiseed.py        # analyzes multi-seed drawer RL outputs
probe_drawer.py, probe_v2.py          # exploratory scripts for drawer task internals
try_make_robocasa_env_lw.py           # currently appears to be a patch helper, not the original env smoke test

configs/                              # upstream LW-BenchHub configs for teleop/RL/env server
docker/                               # docker and environment setup files
lw_benchhub/                          # upstream Lightwheel core package
lw_benchhub_tasks/                    # task definitions, including Lightwheel LIBERO/RoboCasa tasks
lw_benchhub_rl/                       # upstream RL configs and helpers
policy/                               # policy deployment code for PI / GR00T
third_party/IsaacLab-Arena/           # Isaac Lab-Arena dependency
```

Locally modified source files found by `git status`:

- `lw_benchhub/core/tasks/base.py`: wraps `from lightwheel_sdk.loader import ENDPOINT` in an `ImportError` fallback using `LIGHTWHEEL_ENDPOINT` or `https://api.lightwheel.net`.
- `lw_benchhub_tasks/lightwheel_libero_tasks/libero_90/L90K1_open_the_bottom_drawer_of_the_cabinet.py`: removes one `akita_black_bowl` object config from `_get_obj_cfgs`.
- Several USD/ONNX asset files are marked modified because Git LFS pointer files appear to have been replaced by full local assets/checkpoints.
- `.bak`, `__pycache__`, and local experiment scripts are untracked.

## Environment Setup

The recorded Lightwheel environment uses:

- OS/GPU from logs: Ubuntu 22.04.5, NVIDIA GeForce RTX 4090, driver `560.35.05`.
- Python: `3.11`; install logs show `Python 3.11.15` in `/isaac-sim/mycode/optionB_lightwheel/envs/lw_benchhub`.
- Isaac Sim: `isaacsim[all,extscache]==5.0.0`.
- Isaac Lab: installed from `third_party/IsaacLab-Arena/submodules/IsaacLab`.
- Isaac Lab-Arena: editable install from `third_party/IsaacLab-Arena`.
- LW-BenchHub: editable install from this repository, package version `0.1.0`.
- Lightwheel SDK: install logs show `lightwheel-sdk==1.0.3`; `pyproject.toml` requires `lightwheel-sdk>=1.0.0`.
- CUDA/PyTorch: `install.sh` installs `torch==2.7.0` / `torchvision==0.22.0` from CUDA 12.8 wheels. `docker/environment.yml` is older and lists `torch==2.5.1`, so prefer the live `install.sh` / install logs for this local setup.
- Pinocchio: install logs show conda `pinocchio==4.0.0`; `docker/environment.yml` lists `pinocchio=3.6.0`, again likely older than the current local environment.

Typical activation in this workspace:

```bash
source /home/ubuntu/isaacsim_mycode/optionB_lightwheel/opt/miniforge3/etc/profile.d/conda.sh
conda activate /home/ubuntu/isaacsim_mycode/optionB_lightwheel/envs/lw_benchhub
cd /home/ubuntu/isaacsim_mycode/optionB_lightwheel/src/LW-BenchHub
```

Some logs use the mounted path `/isaac-sim/mycode/optionB_lightwheel/...` for the same project tree. If running inside that container/mount, use that prefix instead.

If Pinocchio/shared-library errors occur, check `LD_LIBRARY_PATH`. A useful pattern is to include the conda environment libraries before launching Isaac Sim scripts:

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
```

## How to Run

All Lightwheel scripts below are meant to be run from `src/LW-BenchHub` after activating the environment.

### Early Isaac Sim ButtonPressProxy benchmark

The early proxy benchmark code is outside this repository:

```bash
cd /home/ubuntu/isaacsim_mycode
python isaac_button_gpu_benchmark_v4.py --num_envs 256 --num_steps 2000 --gpu 0 --csv speed_results-cpu-256.csv
python isaac_button_gpu_benchmark_v4.py --num_envs 256 --num_steps 2000 --gpu 1 --csv speed_results-gpu-256.csv
```

Important: the recorded `gpu_set_ok=False` means the GPU-requested run did not actually enable PhysX GPU Dynamics, so these results should be treated as default-physics/pipeline baselines only.

### Lightwheel RoboCasa throughput benchmark

Default task values in `bench_robocasa_lw.py`:

- `TASK=L90K1PutTheBlackBowlOnThePlate`
- `ROBOT=DoublePiper-Abs`
- `LAYOUT=libero-1-1`
- `DEVICE=cuda:0`
- `NUM_ENVS=1`
- `NUM_STEPS=200`
- `SOURCES=objaverse,lightwheel,aigen_objs`

Example:

```bash
TASK=L90K1PutTheBlackBowlOnThePlate \
ROBOT=DoublePiper-Abs \
LAYOUT=libero-1-1 \
DEVICE=cuda:0 \
NUM_ENVS=16 \
NUM_STEPS=200 \
python bench_robocasa_lw.py
```

To reproduce the scaling sweep:

```bash
for n in 1 2 4 8 16; do
  TASK=L90K1PutTheBlackBowlOnThePlate \
  ROBOT=DoublePiper-Abs \
  LAYOUT=libero-1-1 \
  DEVICE=cuda:0 \
  NUM_ENVS=$n \
  NUM_STEPS=200 \
  python bench_robocasa_lw.py 2>&1 | tee /home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs/bench_l90k1_numenvs_${n}.log
done
```

### Contact force reading

```bash
TASK=L90K1PutTheBlackBowlOnThePlate \
ROBOT=DoublePiper-Abs \
LAYOUT=libero-1-1 \
DEVICE=cuda:0 \
NUM_ENVS=1 \
NUM_STEPS=30 \
python read_contact_forces_lw.py
```

This iterates over `env.scene.sensors`, reads `sensor.data.net_forces_w` when present, and prints force tensor shape plus norm statistics.

### Augmented observation check

```bash
TASK=L90K1PutTheBlackBowlOnThePlate \
ROBOT=DoublePiper-Abs \
LAYOUT=libero-1-1 \
DEVICE=cuda:0 \
NUM_ENVS=1 \
NUM_STEPS=30 \
OUT=/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs/aug_obs_summary_l90k1.txt \
python check_augmented_obs_summary.py
```

`check_augmented_obs_lw.py` prints the same information to stdout without the compact summary-file interface.

### Contact-aware policy input check

Without contact features:

```bash
USE_CONTACT=0 \
OUT=/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs/policy_input_l90k1_nocontact.txt \
python contact_policy_input_check.py
```

With contact features:

```bash
USE_CONTACT=1 \
OUT=/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs/policy_input_l90k1_contact.txt \
python contact_policy_input_check.py
```

For the RL-ready LiftObj smoke test:

```bash
TASK=LiftObj \
ROBOT=LeRobot-RL \
LAYOUT=robocasakitchen-9-8 \
RL=LeRobotLiftObjStateRL \
MODE=TRAIN \
USE_CONTACT=1 \
python contact_policy_input_check.py
```

### TRAIN-mode reward / termination smoke test

```bash
TASK=L90K1PutTheBlackBowlOnThePlate \
ROBOT=DoublePiper-Abs \
LAYOUT=libero-1-1 \
DEVICE=cuda:0 \
NUM_ENVS=1 \
NUM_STEPS=50 \
OUT=/home/ubuntu/isaacsim_mycode/optionB_lightwheel/logs/train_signal_l90k1.txt \
python check_train_signal_lw.py
```

For the LiftObj RL config:

```bash
TASK=LiftObj \
ROBOT=LeRobot-RL \
LAYOUT=robocasakitchen-9-8 \
RL=LeRobotLiftObjStateRL \
MODE=TRAIN \
NUM_ENVS=8 \
python check_train_signal_lw.py
```

## Benchmark Results

Curated results are in:

- `/home/ubuntu/isaacsim_mycode/optionB_lightwheel/final_results/bench_l90k1_summary.csv`
- `/home/ubuntu/isaacsim_mycode/optionB_lightwheel/final_results/final_experiment_summary.txt`

Lightwheel real RoboCasa-style task benchmark:

| task | robot | layout | device | num_envs | num_steps | elapsed_time_sec | sim_steps_per_sec | env_steps_per_sec | speedup_vs_1env |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| L90K1PutTheBlackBowlOnThePlate | DoublePiper-Abs | libero-1-1 | cuda:0 | 1 | 200 | 3.8974 | 51.32 | 51.32 | 1.00 |
| L90K1PutTheBlackBowlOnThePlate | DoublePiper-Abs | libero-1-1 | cuda:0 | 2 | 200 | 4.0131 | 49.84 | 99.67 | 1.94 |
| L90K1PutTheBlackBowlOnThePlate | DoublePiper-Abs | libero-1-1 | cuda:0 | 4 | 200 | 3.9702 | 50.38 | 201.50 | 3.93 |
| L90K1PutTheBlackBowlOnThePlate | DoublePiper-Abs | libero-1-1 | cuda:0 | 8 | 200 | 3.9698 | 50.38 | 403.04 | 7.85 |
| L90K1PutTheBlackBowlOnThePlate | DoublePiper-Abs | libero-1-1 | cuda:0 | 16 | 200 | 4.0752 | 49.08 | 785.25 | 15.30 |

Early Isaac Sim proxy baseline examples:

| backend | task | num_envs | num_steps | elapsed_time_sec | sim_steps_per_sec | env_steps_per_sec | gpu_requested | gpu_set_ok |
|---|---|---:|---:|---:|---:|---:|---|---|
| IsaacSim-CPU | ButtonPressProxy | 256 | 2000 | 304.1994 | 6.57 | 1683.11 | False | False |
| IsaacSim-GPU | ButtonPressProxy | 256 | 2000 | 307.4152 | 6.51 | 1665.50 | True | False |

Because `gpu_set_ok=False`, the second proxy row is not evidence of actual GPU Dynamics speedup.

## Contact Sensor Extension

For `L90K1PutTheBlackBowlOnThePlate`, the contact-force script observed these scene sensors:

- `ee_frame`: present, but no `net_forces_w` field.
- `akita_black_bowl_contact`: `net_forces_w` shape `(1, 1, 3)`.
- `plate_contact`: `net_forces_w` shape `(1, 1, 3)`.

Recorded non-zero contact examples from `logs/contact_l90k1.log`:

- Step 2: `akita_black_bowl_contact` max norm `35.374809`, `plate_contact` max norm `0.000000`.
- Step 5: `akita_black_bowl_contact` max norm `5.903462`, `plate_contact` max norm `14.725915`.
- Step 29: `akita_black_bowl_contact` max norm `5.896498`, `plate_contact` max norm `14.713237`.

The observation augmentation code:

1. Flattens the base observation returned by `env.reset()` / `env.step()`.
2. Iterates over `env.scene.sensors`.
3. Reads `data.net_forces_w`.
4. Computes `torch.linalg.norm(force, dim=-1)`.
5. Reshapes each sensor feature to `(num_envs, -1)`.
6. Concatenates contact features to the base observation.

For `L90K1PutTheBlackBowlOnThePlate`:

| mode | base_obs_shape | contact_obs_shape | policy/augmented shape |
|---|---:|---:|---:|
| no contact in policy input | `(1, 83)` | `(1, 2)` | `(1, 83)` |
| with contact in policy input | `(1, 83)` | `(1, 2)` | `(1, 85)` |

Contact feature names:

```text
akita_black_bowl_contact_force_norm_0
plate_contact_force_norm_0
```

For `LiftObj` with `LeRobot-RL`, `LeRobotLiftObjStateRL`, layout `robocasakitchen-9-8`:

| mode | base_obs_shape | contact_obs_shape | policy_input_shape |
|---|---:|---:|---:|
| no contact | `(1, 57)` | `(1, 8)` | `(1, 57)` |
| with contact | `(1, 57)` | `(1, 8)` | `(1, 65)` |

The LiftObj contact names recorded are:

```text
base_contact_force_norm_0
left_gripper_contact_force_norm_0
right_gripper_contact_force_norm_0
gripper_table_contact_force_norm_0
jaw_table_contact_force_norm_0
gripper_object_contact_force_norm_0
jaw_object_contact_force_norm_0
object_contact_force_norm_0
```

## Important Notes

- The early Isaac Sim proxy task is useful for pipeline validation but is not a real RoboCasa task.
- `gpu_requested=True` is not the same as verified GPU Dynamics. The recorded proxy logs/CSVs show `gpu_set_ok=False`, so those numbers must not be described as actual GPU physics acceleration.
- The Lightwheel benchmark is the stronger result because it runs a real Lightwheel RoboCasa-style task with parallel environments.
- Lightwheel running on `cuda:0` and Isaac Sim/Isaac Lab using GPU tensors does not automatically prove that every PhysX component is using GPU Dynamics. Phrase conclusions as "parallel Isaac Sim / Lightwheel throughput" unless GPU Dynamics has been independently verified.

## Known Issues

- Isaac Sim / Isaac Lab / Lightwheel setup is dependency-sensitive. Pinocchio, editable Isaac Lab installs, Git LFS assets, CUDA/PyTorch versions, and shared-library paths can all affect startup.
- `try_make_robocasa_env_lw.py` currently looks like a patch helper that rewrites itself, not a clean smoke-test script.
- Several generated/local files are untracked (`*.bak`, `__pycache__`, `py_compile`, experiment scripts).
- Several asset/checkpoint files are marked modified because local full binaries replaced Git LFS pointer placeholders.
- Contact observations are extracted and concatenated, but they are not yet cleanly integrated into the official policy-learning pipeline.
- The official skrl PPO pipeline was smoke-tested for LiftObj; the environment and reward terms were created, but model initialization failed because the observation input was `None`.
- The minimal `drawer_rl_train.py` is experimental and self-contained; it should not be treated as a final learning benchmark yet.
- A rigorous with-contact vs without-contact learning-performance comparison is still missing.

## Future Work

- Compare Lightwheel / Isaac Sim throughput against original RoboCasa / MuJoCo on matched tasks, robots, and observation settings.
- Test more Lightwheel RoboCasa tasks beyond `L90K1PutTheBlackBowlOnThePlate`.
- Verify actual PhysX GPU Dynamics separately from general CUDA/device use.
- Move local experiment scripts into a dedicated `experiments/` or `scripts/feasibility/` directory.
- Add clean CSV writers for benchmark and contact-observation scripts.
- Integrate contact observations into the official RL observation pipeline instead of only constructing policy inputs in standalone scripts.
- Run controlled with-contact vs without-contact learning comparisons across multiple seeds.
- Prepare a final report that separates proxy-task evidence from real Lightwheel task evidence.

## Suggested Script Renaming

No large code rename has been performed. Suggested cleanup names:

- `bench_robocasa_lw.py` -> `experiments/benchmark_lightwheel_robocasa.py`
- `read_contact_forces_lw.py` -> `experiments/read_contact_forces.py`
- `check_augmented_obs_summary.py` -> `experiments/check_augmented_observation.py`
- `contact_policy_input_check.py` -> `experiments/check_contact_policy_input.py`
- `check_train_signal_lw.py` -> `experiments/check_train_signals.py`
- `try_make_robocasa_env_lw.py` -> inspect first; it currently appears mislabeled and should either be restored as an env smoke test or renamed as a patch helper.

## Upstream LW-BenchHub

This codebase is based on LW-BenchHub, a Lightwheel benchmark hub built on Isaac Lab-Arena for embodied AI and kitchen manipulation tasks. Upstream documentation and package metadata are still relevant for general installation, teleoperation, and RL workflows, but this README focuses on the local RoboCasa/Isaac Sim feasibility experiments.
