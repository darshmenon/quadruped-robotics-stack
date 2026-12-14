<div align="center">

# quadruped-robotics-stack

### RL · NMPC · CHAMP · SLAM · Nav2

![ROS2](https://img.shields.io/badge/ROS2-Humble-blue.svg)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.1-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

<img src="docs/images/go2_walking.gif" alt="Go2 walking under Quad-SDK NMPC control" width="600">

<sub>Go2 under Quad-SDK NMPC control in Gazebo</sub>

</div>

---

**Walk a simulated Unitree Go2 with a learned policy, an NMPC planner or a gait engine, in one ROS 2 workspace.** You choose the parts:

| | Options |
|---|---|
| Locomotion | PPO policy (trained in MuJoCo), Quad-SDK NMPC, CHAMP gait engine |
| Simulator | MuJoCo, Gazebo Harmonic, Isaac Gym (training only) |
| Mapping & navigation | SLAM Toolbox, RTAB-Map 3D lidar, frontier exploration, Nav2 |
| Worlds | stairs and ledges, indoor room, arena, warehouse, moving obstacles |
| Add-ons | step climbing, fall recovery, 5-DOF arm (not yet useful), LLM commander |

```bash
ros2 launch launch/slam3d_go2.launch.py headless:=true explore:=true   # map a room (after Setup)
./scripts/walk_quadsdk_go2.sh                                          # NMPC walk to a goal (extra setup below)
```

Everything here is simulation: nothing has been validated on a real robot. Measured results come with their sources, and failures stay in the write-up: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

## Demos

**Walking (RL, `go2_walk_lat2`, MuJoCo)**

| Walking | Rotating in place |
|:---:|:---:|
| ![Go2 walking in MuJoCo](docs/images/go2_mujoco_plain_walk.gif) | ![Go2 rotating in place in MuJoCo](docs/images/go2_mujoco_plain_spin.gif) |

**Step climbing (RL + height scan, MuJoCo)**

| Four 5 cm steps | Four 3 cm steps |
|:---:|:---:|
| ![Go2 climbing four 5 cm steps in MuJoCo](docs/images/go2_mujoco_window_climb_h05.gif) | ![Go2 climbing four 3 cm steps in MuJoCo](docs/images/go2_mujoco_climb_h03.gif) |

<sub>The 3 cm climber reached the top in 10 of 10 evaluation episodes. The 5 cm clip is the best of 3 live attempts, recorded with a different policy run than the measured 5 cm checkpoint, and an earlier note says a later re-evaluation of that policy fell every time. Numbers: [Step climbing](#step-climbing-in-progress). Demo command: `python3 training/office_demo.py --steps --cam side --record out.mp4`.</sub>

**Wheel-legged robots (MuJoCo)**

| Go2-W drives to a goal (learned) | Go2-W drives to a goal (second seed, includes a fall) |
|:---:|:---:|
| ![Go2-W goal driving, seed 3](assets/gifs/go2w_goal_d.gif) | ![Go2-W goal driving, seed 4](assets/gifs/go2w_goal_e.gif) |

| What | Result |
|---|---|
| Learned goal driving (Go2-W, PPO, 600k steps) | 29 of 30 goals reached (seed 3), 25 of 30 (seed 4) |
| How it was tested | 30 random goals 1 to 2.5 m away, reached = within 0.25 m, flat floor, legs fixed, no pushes |
| Not learned, open-loop only | Go2-W and B2W + Z1 arm driving at a constant wheel speed, no controller (clips below) |

| Go2-W open-loop | B2W + Z1 arm open-loop, arm sweeping |
|:---:|:---:|
| ![Go2-W open-loop driving](assets/gifs/go2w_drive_physics.gif) | ![B2W with Z1 arm open-loop driving](assets/gifs/b2w_z1_drive_arm_physics.gif) |

<sub>Models come from `legged-robots-manipulation`, converted in `training/wheeled/` (see its README). All clips are recoloured by `colorize_go2w.py` because the source model is all white. Two earlier training attempts failed (8 and 1 of 30) until the step and action penalties were removed.</sub>

**Mapping (3D lidar SLAM, CHAMP)**

<p align="center"><img src="docs/images/go2_slam3d_rtabmap.gif" alt="Go2 3D LiDAR SLAM with RTAB-Map in RViz" width="600"></p>

---

## How It Fits Together

<img src="docs/images/architecture_stack.svg" alt="How the Go2 stack fits together: goal point to Quad-SDK, cmd_vel to CHAMP and the RL policy, all driving Go2 in Gazebo, which feeds SLAM" width="100%">

---

## What Works

| Part | State |
|---|---|
| **RL walking** | Trot-prior PPO walker runs in MuJoCo and Gazebo; reliable turning only in place. [Details](#walking-policies) |
| **RL step climbing** | 3 cm and 5 cm steps in MuJoCo; partial in Gazebo. [Details](#step-climbing-in-progress) |
| **Quad-SDK NMPC** | Walks a 5 m flat-ground goal at about 0.63 m/s; median solve cycle about 20 ms (p95 about 67 ms, lightly loaded machine, from log lines). Terrain is partial. [Details](#quad-sdk-nmpc-locomotion--go2-walks) |
| **CHAMP** | Default SLAM backend on Go2; gait not tuned to Go2's physics. The generic-robot setup does not run end to end on Harmonic. |
| **SLAM** | 2D and 3D mapping with frontier exploration on CHAMP. The NMPC option is unmeasured, and its 2026-08-27 room run did not walk. [Details](#slam--autonomy) |
| **Weights** | SB3 `.zip` checkpoints plus downloadable `.pt` files. [docs/PRETRAINED.md](docs/PRETRAINED.md) |
| **Papers** | 14 PDFs in [docs/papers/](docs/papers/README.md) |

**Go2 is the only robot set up end to end** (real URDF and meshes). The other `urdf/*_config/` folders are CHAMP stubs and don't spawn as-is.

---

<details>
<summary><strong>Table of Contents</strong></summary>

- [Demos](#demos)
- [How It Fits Together](#how-it-fits-together)
- [What Works](#what-works)
- [Repository Structure](#repository-structure)
- [Setup](#setup)
- [Quick Start](#quick-start)
- [Locomotion Backends](#locomotion-backends)
- [RL Policy Training](#rl-policy-training)
  - [Walking policies](#walking-policies)
  - [Step climbing](#step-climbing-in-progress)
  - [Other RL pipelines](#rough-terrain--vision-blind-vs-sighted)
- [Model Policies](#model-policies)
- [SLAM & Autonomy](#slam--autonomy)
  - [2D SLAM](#2d-slam-slam-toolbox)
  - [3D LiDAR SLAM (RTAB-Map)](#3d-lidar-slam--mapping-rtab-map)
  - [Nav2](#nav2)
- [Available Robots](#available-robots)
- [Manipulator Arm](#manipulator-arm)
- [Intelligence Modules](#intelligence-modules)
- [Roadmap](#roadmap)
- [Additional Docs](#additional-docs)
- [References](#references)

</details>

---

## Repository Structure

```
quadruped-robotics-stack/
├── urdf/go2_unitree/        # Unitree Go2 URDF + meshes — fully working
├── ros2/                    # CHAMP + Quad-SDK ROS2 packages
├── launch/                  # Top-level launch files (champ_go2_gazebo, stairs, indoor autonomy, slam3d, nav2, ...)
├── scripts/                 # Train/play/setup helper scripts
├── training/
│   ├── envs/                # Gazebo SDF + MuJoCo XML worlds/scenes
│   ├── terrain/             # Terrain generators
│   ├── pretrained/          # Downloaded .pt weights (gitignored)
│   └── logs/mujoco/         # Local SB3 checkpoints
├── intelligence/            # Gait, perception, navigation, LLM commander
└── docs/                    # DEMOS, PRETRAINED, BENCHMARKS, TROUBLESHOOTING, CHANGELOG, papers/
```

---

## Setup

- Ubuntu 22.04, ROS2 Humble, Gazebo Harmonic (gz-sim8) via `ros_gz_sim`, Python 3.8+
- NVIDIA GPU with 10GB+ VRAM for RL training

```bash
git clone https://github.com/darshmenon/quadruped-robotics-stack.git
cd quadruped-robotics-stack/ros2
source /opt/ros/humble/setup.bash
colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF
source install/setup.bash
cd ..    # launch commands below run from the repo root
```

---

## Quick Start

**View Go2 in RViz2:**
```bash
ros2 launch launch/view_go2.launch.py
```

**Spawn Go2 in Gazebo Harmonic + drive with `/cmd_vel`:**
```bash
ros2 launch launch/gazebo_go2.launch.py
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}, angular: {z: 0.2}}" --rate 10
```
Or keyboard teleop: `ros2 launch champ_teleop teleop.launch.py`.

**Train and run an RL policy (MuJoCo):**
```bash
pip install -r requirements.txt
./scripts/train_policy.sh mujoco --timesteps 2000000
python3 training/play_policy.py --model training/logs/mujoco/go2_mujoco_final.zip --cmd 0.5 0 0
```
See [RL Policy Training](#rl-policy-training) for details.

**Stairs & ledges (CHAMP walk):**
```bash
ros2 launch launch/stairs_ledges_go2.launch.py course:=stairs   # or course:=ledges
```

**Indoor autonomy (room + 3D SLAM):**
```bash
ros2 launch launch/indoor_autonomy_go2.launch.py
```
Full checklist: [docs/DEMOS.md](docs/DEMOS.md).

---

## Locomotion Backends

| Backend | Approach | Status |
|---------|----------|--------|
| Native gz-sim (`training/launch/gazebo_rl.launch.py`) | RL policy or IK trot, direct `JointPositionController` | Working |
| CHAMP, generic robot (`ros2/champ_config`) | Kinematic gait engine | Wired for CHAMP's generic reference robot only, not Go2 — `champ_gazebo` needs Gazebo Classic, this repo runs Gazebo Harmonic |
| CHAMP, Go2 (`launch/champ_go2_gazebo.launch.py`) | Kinematic gait engine, driving the real Go2 URDF via a joint-trajectory adapter, native Gazebo Harmonic | **Working** — default backend for [SLAM & Autonomy](#slam--autonomy) |
| **Quad-SDK** (`ros2/quad_sdk`) | NMPC + global/local planner | **Walking on flat ground** (10/10 reached a 5 m goal in simulation, [docs/BENCHMARKS.md](docs/BENCHMARKS.md)); terrain worlds are partial, with planner crashes on several ([docs/quadsdk_notes.md](docs/quadsdk_notes.md)) |

Generic-robot CHAMP standalone: `ros2 launch ros2/champ_config/launch/gazebo.launch.py` + `ros2 launch champ_teleop teleop.launch.py` (doesn't fully launch end-to-end on this repo's Gazebo Harmonic setup, see the table above).

### Quad-SDK (NMPC locomotion) — Go2 walks

[Quad-SDK](https://github.com/robomechanics/quad-sdk) is vendored in `ros2/quad_sdk/`, with RBDL/IPOPT built locally into `ros2/quad_sdk_external/`. Full porting history and terrain test results: **[docs/quadsdk_notes.md](docs/quadsdk_notes.md)**.

One-time setup:
```bash
./scripts/setup_quadsdk_apt_deps.sh          # 1. system packages, needs sudo — run yourself
./scripts/build_quadsdk_local_libs.sh        # 2. RBDL + IPOPT, no sudo
cd ros2 && colcon build --symlink-install && source install/setup.bash && cd ..   # 3. build workspace
```

Easiest way to try it:
```bash
./scripts/walk_quadsdk_go2.sh                          # flat ground, goal (5, 0)
./scripts/walk_quadsdk_go2.sh 8.0 0.0 gui               # custom goal, Gazebo GUI visible
./scripts/walk_quadsdk_go2.sh 5.0 0.0 gui step_20cm.sdf # over a terrain world
```

Or manually:
```bash
./scripts/launch_quadsdk_go2.sh step_20cm.sdf    # Terminal 1 — Gazebo + Go2
source ros2/install/setup.bash && source ros2/quad_sdk_external/setup_env.sh
ros2 launch quad_utils quad_plan.py               # Terminal 2 — planner + NMPC
```

---

## RL Policy Training

Three backends via one helper script: `./scripts/train_policy.sh [backend] [options]`

### MuJoCo backend (default)

Domain randomization, curriculum learning, foot-contact obs, multi-term reward, VecNormalize, TensorBoard logging.

The MuJoCo scenes and the Quad-SDK config (`go2.yaml`) limit the leg motors to 23.7 / 23.7 / 45.43 Nm (hip, thigh, calf), the effort limits in Unitree's URDF. The Gazebo NMPC numbers and walker checkpoints in this repo were produced before this change (NMPC at 33.5 / 33.5 / 50 Nm, MuJoCo with no limit) and the NMPC runs have not been repeated. Nothing in this repo has been validated on a real robot.

```bash
pip install -r requirements.txt
./scripts/train_policy.sh mujoco                                              # default 2M steps, 8 envs
./scripts/train_policy.sh mujoco --timesteps 5000000 --n_envs 16 --cmd 1.0 0.0 0.0
./scripts/train_policy.sh mujoco --resume training/logs/mujoco/checkpoints/go2_mujoco_500000_steps.zip
```
Use the matching `vecnorm_<steps>_steps.pkl` when resuming — stale normalization stats can make a good checkpoint look broken. Output: `training/logs/mujoco/`. View curves: `tensorboard --logdir training/logs/mujoco`.

### Walking policies

#### Baseline walker: PPO + clocked trot prior (forward only)

A residual policy on top of a gait-clock trot (`GO2_TROT_PRIOR=1`), trained on flat ground with a progress reward and a centred gait-contact reward. It walks forward without falling and reaches the commanded 0.30 m/s.

| Side view | Follow view |
|---|---|
| ![Go2 walking, side camera](docs/images/go2_walk_demo.gif) | ![Go2 walking, follow camera](docs/images/go2_walk_follow.gif) |

![Walking speed vs training steps, and speed-command tracking](docs/images/walk_progress.png)

Right panel also shows the latest walker (`go2_walk_lat2`): in `docs/data/walk_tracking_lat2.csv` it barely moves at 0.1 m/s and runs faster than commanded from 0.2 to 0.5 m/s, with 0% falls on flat ground (a 2026-11-28 rerun with only `GO2_TROT_PRIOR=1` set measured 0.32 m/s at the 0.1 command, so the low-speed figure is not reproduced; cause unknown) (`docs/data/walk_tracking_lat2.csv`).

Fixed-difficulty evaluation of the trot-prior walker (`best_walk_trotprior`, not `go2_walk_lat2`; clean env, 20 s episodes, 0% falls at every command tried; `docs/data/walk_tracking.csv`):

| Command vx (m/s) | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |
|---|---|---|---|---|---|
| Achieved vx (m/s) | 0.19 | 0.26 | 0.30 | 0.33 | 0.35 |

```bash
# train (resume with --init-from <checkpoint.zip>)
GO2_TROT_PRIOR=1 python3 training/train_curriculum.py --stages flat --timesteps 2000000 --n_envs 8 --asymmetric --obs-history 5 --gait
# evaluate checkpoints at fixed difficulty, then record
GO2_TROT_PRIOR=1 python3 training/eval_checkpoints.py --models <checkpoint.zip> --scenes flat --cmds 0.2 0.3 0.45
GO2_TROT_PRIOR=1 python3 scripts/render_rollout.py --model <checkpoint.zip> --cmd 0.3 --seconds 10 --cam side --out docs/images/go2_walk_demo
python3 scripts/plot_walk_progress.py   # regenerates the graph above from docs/data/*.csv
```

Superseded by [`go2_walk_lat2`](#latest-walker-go2_walk_lat2-training-and-progress) below for turning and Gazebo. Limits of this baseline: forward walking on flat ground only. The curriculum stayed at level 0.02, so the policy has never been trained on turning, sideways or stopping commands, and it follows the speed command loosely (slow commands are overshot, fast ones undershot). Any evaluation or playback needs `GO2_TROT_PRIOR=1`, otherwise the observations don't match.

Older per-task reward curves (different reward functions, so the panels aren't comparable with each other or with the walker above) are in [docs/images/eval_comparison.png](docs/images/eval_comparison.png), regenerated by `python3 scripts/plot_eval_comparison.py`. Notable: `flat walk (gated reward)` climbs to ~2300 by 3.6M steps then collapses — a reach-reward exploit, see [CHANGELOG](docs/CHANGELOG.md).

#### Latest walker (`go2_walk_lat2`): training and progress

Same PPO + trot-prior recipe, retrained with domain randomisation so one policy runs in both MuJoCo and Gazebo: joint-gain scaling (`GO2_RAND_GAINS`), roll/pitch gyro gain (`GO2_RAND_GYRO`) and 0–2 step actuation latency plus joint noise (`GO2_RAND_LAT`). Wide velocity commands (`GO2_WIDE_CMD=1`). Weights: `training/pretrained/go2_walk_lat2/`.

| MuJoCo, forward | MuJoCo, turn in place |
|---|---|
| ![forward](docs/images/go2_walk_v2_forward.gif) | ![turn](docs/images/go2_walk_v2_turn.gif) |

| Progress | Result |
|---|---|
| MuJoCo-only walker | Fell in Gazebo: gyro roll/pitch ~2x larger, different timing |
| + gain/gyro randomisation | Better, still unstable |
| + latency randomisation (`lat2`) | Walks ~0.35 m/s in Gazebo with no gyro scaling |

**Limits:** turns reliably only in place (walking while turning can still fall, and turning gets worse with longer training), and heading drifts in Gazebo without the heading-hold controller.

### Step climbing (in progress)

`training/run_step_curriculum.sh` trains on four solid steps (`training/envs/make_step_scene.py`), raising the riser height stage by stage, with a climb reward, a top bonus and a stall penalty.

| Variant | Status |
|---|---|
| Blind, 0.03 m | ~3 of 4 steps on average; ~2 of 10 attempts clear all four (README figure, unmeasured here, no committed eval) |
| Blind, 0.05 m | Collapsed into stalling before the steps (README figure, unmeasured here, no committed eval) |
| Height-scan (18 points, `GO2_STAIRS_VISION=1`), 0.03 m | Measured: 10 of 10 episodes reach the top, 0 falls, 0 stalls, all four steps cleared (seeds 0-9, `docs/data/climber_eval.csv`) |
| Height-scan, 0.05 m | Measured, `go2_stairs_h05.zip` with `vecnorm_final.pkl`: 8 of 10 episodes reach the top (seeds 0-9, 1 fall, 1 stall) and 26 of 30 (seeds 100-129, 1 fall, 3 stalls), `docs/data/climber_eval.csv`, `docs/data/climber_eval_5cm_30ep.csv`. The older "18 of 30 (60%)" figure has no committed eval and is superseded. With `vecnorm_h05.pkl` the same checkpoint reaches the top in only 3 of 10 (counted from `max_x`; that file has no reached-top column; `docs/data/climber_eval_first_run_5cm_vecnorm_h05.csv`), so the observation normalisation file matters. Training needed `GO2_NO_STAND_SUBSIDY=1` plus a larger stall penalty, otherwise it parks in front of the first step |
| Height-scan, 0.10 m+ | Not started |

Weights: `training/pretrained/go2_climb_scan/`. The 5 cm clip is at the top of this README.

**Training options for the climber** (env vars, all off by default; the first two follow published ideas, the last two are our own):

| Option | What it does |
|---|---|
| `GO2_STABILITY_W` | penalises base roll/pitch rate, a dynamic-stability term in the spirit of [arXiv 2604.02744](https://arxiv.org/abs/2604.02744) |
| `GO2_FOOTHOLD_W` | charges for each planted foot on a step edge, like StairMaster's stair-edge penalty ([arXiv 2606.25765](https://arxiv.org/abs/2606.25765)); ours finds the edge by probing terrain height 4 cm ahead of and behind the foot, so it needs no gap map |
| `GO2_MOE=<k>` | actor trunk becomes a gated mixture of `k` expert MLPs reading the height scan (`training/policies/moe_mlp.py`); needs training from scratch because the network shape changes |
| `GO2_NO_STAND_SUBSIDY` | our own: drops alive/tracking credit while the robot is parked, so standing in front of a step never beats trying it |

For Gazebo, which has no depth sensor here, `scripts/rl_cmd_vel_go2_gz.py --scan-steps X0 H TREAD N WIDTH` computes the same 18-point height scan from the known flight of steps and the robot pose on `/odom`.

**Gazebo:** the blind 3 cm climber gets onto the flight (`training/envs/make_outdoor_steps_world.py`) but steps off the side; it does not cross the whole flight. Partial result.

### Rough terrain + vision: blind vs. sighted

`training/train_vision_compare.py` trains blind (49-dim proprio) and sighted (67-dim, +18-point height-scan) policies on the same procedurally randomized terrain/obstacle curriculum:
```bash
python3 training/train_vision_compare.py --timesteps 1000000 --n_envs 8 --cmd 0.4 0.0 0.0
```
Output: `training/logs/vision_compare/{blind,sighted}/` + a comparison plot. Env is smoke-tested, not yet a full trained-and-evaluated comparison.

### Fall recovery (FR-Net-style)

Separate get-up policy trained from random fallen poses (ported from [FR-Net](https://github.com/lu-yidan/FR-Net)):
```bash
python3 training/train_recovery.py --timesteps 1000000 --n_envs 8
python3 training/play_recovery.py --model training/logs/recovery/best_model.zip
```
Compose with the walk policy: `python3 training/play_composed.py --walk training/logs/mujoco/best_model.zip --recovery training/logs/recovery/best_model.zip`.

### Asymmetric critic + staged curriculum

```bash
python3 training/train_mujoco.py --asymmetric --obs-history 5
python3 training/train_curriculum.py --asymmetric --obs-history 5 --gait   # flat -> rough -> stairs
python3 training/train_hl_nav.py --walk-model training/logs/mujoco/best_model.zip --timesteps 200000
```

### New Gazebo courses

```bash
ros2 launch launch/arena_go2.launch.py
ros2 launch launch/warehouse_go2.launch.py
ros2 launch launch/moving_obstacle_go2.launch.py
```
Fuel downloads: `python3 scripts/download_worlds.py` — see [training/envs/worlds/README.md](training/envs/worlds/README.md).

### Gazebo backend

Real Gazebo Harmonic physics via ROS2 topics (`JointPositionController` + `ros_gz_bridge`).
```bash
./scripts/train_policy.sh gazebo                      # auto-launches Gazebo headlessly
ros2 launch training/launch/gazebo_rl.launch.py headless:=true    # or launch standalone
```
> Forward walking via `/cmd_vel` had a reward bug (fixed, retrain needed) — see [CHANGELOG](docs/CHANGELOG.md#gazebo-rl-cmd_vel-reward-bug-native-gazebo-backend).

Multi-terrain world (ramps/stairs/rough patch/obstacles): `ros2 launch training/launch/gazebo_rl.launch.py world:="$(pwd)/training/envs/go2_multi_terrain.sdf"`.

### Stairs & ledge worlds

```bash
ros2 launch launch/stairs_ledges_go2.launch.py course:=stairs   # easy 6cm -> mid 8cm -> hard 12cm + descent
ros2 launch launch/stairs_ledges_go2.launch.py course:=ledges   # platforms, gaps, hollow stairs, curb
./scripts/train_stairs.sh                # sighted height-scan
./scripts/train_stairs.sh --blind        # proprioception only
```
Details: [training/terrain/README.md](training/terrain/README.md). Regenerate worlds with `python3 scripts/generate_stairs_ledges.py`.

### Isaac Gym backend (requires NVIDIA Isaac Gym)

```bash
pip install -e training/
./scripts/train_policy.sh isaac go2 --headless
```
Registered tasks: `go2`, `h1`, `h1_2`, `g1`.

---

### Domain-randomisation presets

`training/domain_rand_presets.py` names the `GO2_*` randomisation settings (gain scale, gyro gain, actuation latency, friction, base mass, pushes): `none`, `mild`, `harsh`, and `default` (empty, so the environment keeps its own defaults). The environment reads the variables when it is imported, so set them first:

```bash
eval "$(python3 training/domain_rand_presets.py mild)"
```

Already-set variables are kept when `apply()` is used from Python. These are simulation settings, not measurements of a real robot.

### Simulator parity check

`scripts/sim_parity_check.py` compares a MuJoCo result (`eval_tracking.py` CSV) with a Gazebo result (`benchmark_gazebo.py` CSV) for the same command ladder, plus a small JSON of gains, friction, gait clock and per-joint torque limits for each side. It flags gain and torque-limit mismatches, speed and fall gaps per command, and MuJoCo torque peaks above the Gazebo limit. Missing data is reported as `unknown`, never as agreement. It runs nothing and covers simulation only.

## Model Policies

| Kind | Location | Use |
|------|----------|-----|
| SB3 MuJoCo walk | `training/logs/mujoco/*.zip` + `vecnorm_*.pkl` | `training/play_policy.py`, resume with `train_mujoco.py --resume` |
| SB3 blind stairs | `training/logs/stairs/*.zip` | `./scripts/train_stairs.sh --blind --init-from-flat` |
| Isaac locomotion `.pt` | `training/pretrained/go2_locomotion/` | Use with Go2_Isaac_ros2 |
| Parkour `.pt` | `training/pretrained/go2_parkour/` | Use with parkour-drl stack |
| Classical stairs/ledges | CHAMP / Quad-SDK | `launch/stairs_ledges_go2.launch.py`, `walk_quadsdk_go2.sh` |

```bash
python3 scripts/download_pretrained.py          # fetch/refresh .pt files (gitignored)
python3 training/play_policy.py --model training/logs/mujoco/best_model.zip --cmd 0.5 0 0
```

Full table and known-issue notes (including the arm's `reach` reward never having trained — fixed, not yet retrained): [docs/PRETRAINED.md](docs/PRETRAINED.md), [CHANGELOG](docs/CHANGELOG.md#reach-reward-never-trained-the-arm-mujoco-walkarm-reach).

**Play a checkpoint (OpenCV viewer):**
```bash
python3 training/play_policy.py --model best_model.zip --record policy_demo.mp4
```
| Key | Action |
|-----|--------|
| R | Reset episode |
| ESC | Quit |

**Keyboard teleop with a trained policy:** `python3 training/teleop_mujoco.py --model <checkpoint.zip>` (W/S forward-back, A/D strafe, Q/E yaw, Space zero, R reset). It probes the checkpoint's obs layout and applies its VecNormalize stats, so it works for the current walker too: add `--trot-prior`, e.g. `python3 training/teleop_mujoco.py --model training/logs/mujoco_curriculum/best_walk_trotprior/go2_flat_walk.zip --trot-prior`. The walker only follows forward commands (vx 0.2–0.5).

**Headless IK controller (no RL)** — pure IK trot/walk/bound, gait auto-switches with speed:
```bash
python3 training/headless_control.py
```

**Deploy in MuJoCo:** `deploy_mujoco.py` only supports H1/H1_2/G1 legged_gym-style JIT `.pt` policies, not Go2's SB3 checkpoints — use `play_policy.py` for Go2 instead.

---

## SLAM & Autonomy

| 2D SLAM Toolbox: map + LiDAR scan | 3D LiDAR point cloud (RTAB-Map setup) |
|---|---|
| ![SLAM Toolbox map + LiDAR scan of a room in RViz](docs/images/go2_slam_2d_room.png) | ![Go2 3D LiDAR point cloud in RViz](docs/images/go2_slam3d_pointcloud.png) |

### 2D SLAM (SLAM Toolbox)

```bash
python3 scripts/gz_pose_to_odom.py     # bridges Gazebo pose -> /odom + TF
ros2 launch launch/slam_go2.launch.py  # subscribes /scan, publishes /map
```

### 3D LiDAR SLAM + mapping (RTAB-Map)

```bash
ros2 launch launch/slam3d_go2.launch.py headless:=true explore:=true
```

![Go2 3D LiDAR SLAM with RTAB-Map in RViz: point cloud, map graph, 2D map and robot camera](docs/images/go2_slam3d_rtabmap.gif)

| Option | Effect |
|---|---|
| `explore:=true` | `scripts/frontier_explorer_go2.py` grows a real occupancy grid and walks the robot toward frontier cells |
| `track_obstacles:=true` | adds Kalman-tracked obstacle clustering |
| `locomotion:=nmpc` | swaps CHAMP for the Quad-SDK backend with the same lidar/RTAB-Map setup (demonstrated in a clip, unmeasured; no committed check of /map, /odom and TF) |

RTAB-Map's frame is `base_footprint` (fixed below `base`, at ground level) rather than `base` itself, so the map/grid doesn't render floating above the feet. An RGB camera bridges into RViz as a picture-in-picture inset alongside the point cloud. The full indoor demo is `ros2 launch launch/indoor_autonomy_go2.launch.py`; checklist in [docs/DEMOS.md](docs/DEMOS.md), troubleshooting in [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md).

### Nav2

Against the CHAMP map/config: `ros2 launch launch/nav2_go2.launch.py`.

---

## Available Robots

| Robot | Status |
|-------|--------|
| Unitree Go2 | **Working** — real URDF/meshes, NMPC + RL both drive it |
| Go2-W / B2W + Z1 arm (wheel-legged) | **Model only** — MuJoCo physics and open-loop driving in `training/wheeled/`, no controller or RL |
| Unitree H1 / H1_2 / G1 | legged_gym task only, no URDF vendored here |
| Spot / Mini Cheetah / ANYmal B / ANYmal C / Mini Pupper / Go1 | Stub — CHAMP config only, references an unvendored ROS1 `*_description` package |

Only Go2 actually spawns and walks; don't expect the stub rows to work as-is.

---

## Manipulator Arm

Go2 can carry a 5-DOF arm with a 2-finger parallel gripper mounted on the body — CHAMP's stock demo arm, reworked into a reusable xacro macro and mounted on Go2's `base` link.

```bash
ros2 launch training/launch/gazebo_rl.launch.py headless:=false
```

![Go2 with manipulator arm](docs/images/go2_manipulator_arm.png)

Driven via `ros2_control` (`arm_position_controller`). Wired into the MuJoCo RL env (`training/envs/go2_mujoco_env.py`) with a reach reward. Trained together with walking, that reward never left the floor — see [CHANGELOG](docs/CHANGELOG.md#reach-reward-never-trained-the-arm-mujoco-walkarm-reach). A separate reach-only stage with the legs held (`GO2_HOLD_LEGS=1`, delta shaping) does train (28 of 30 targets within 0.10 m on fixed seeds, `training/eval_reach_fixed.py`). **Not yet done:** not wired into NMPC or CHAMP's gait engine.

---

## Intelligence Modules

Higher-level autonomy stack on top of the base sim + RL policy:

```
intelligence/
├── locomotion_manager.py       # fuses all modules into one running ROS2 node
├── gait/gait_scheduler.py      # auto-select gait by speed
├── perception/terrain_estimator.py   # classify terrain from IMU + foot forces
├── navigation/waypoint_navigator.py  # pure-pursuit waypoint following
├── terrain/adaptive_controller.py    # terrain + gait -> safe velocity command
└── llm_commander/llm_commander.py    # natural language -> robot commands via Claude API
```

Run the full stack:
```bash
python3 intelligence/locomotion_manager.py            # Terminal 1
python3 intelligence/navigation/waypoint_navigator.py --ros-args \
    -p waypoints:="[2.0,0.0, 2.0,2.0, 0.0,0.0]" -r /cmd_vel:=/cmd_vel_raw   # Terminal 2
```
`LocomotionManager` publishes safe adapted `/cmd_vel` + JSON `/locomotion_status`. LLM control: `export ANTHROPIC_API_KEY=...` then `python3 intelligence/llm_commander/llm_commander.py`, then publish to `/natural_language_cmd`.

---

## Roadmap

1. **`global_body_planner_node` crashes on hard terrain:** a recursion crash on `gap_80cm` has a fix (commit `a4960cb`); not yet verified with the Gazebo benchmark, and the other crashing worlds are not re-checked.
2. ~~Retrain MuJoCo RL policy against reward-hack fix.~~ **Done for forward walking** — the trot-prior PPO policy walks at the commanded 0.30 m/s with 0% falls (see [Current walker](#baseline-walker-ppo--clocked-trot-prior-forward-only)); turning and stopping are untrained.
3. **`/cmd_vel` walking on the native Gazebo backend:** headless `training/launch/gazebo_rl.launch.py` responds to forward and turn commands, but an earlier short check measured only about 25% of a 0.25 m/s command (no results file was kept, so treat it as an observation); likely needs gait tuning.
4. ~~Evaluate multi-terrain RL pipeline.~~ **Evaluated — no meaningful blind/sighted gap found.**
5. **Wire the manipulator arm into something that does work** — currently decorative only.
6. ~~Fall-recovery env + arm-in-MuJoCo-RL + Gazebo reward fix.~~ **Done, need more training/verification.**

Full postmortems: [docs/CHANGELOG.md](docs/CHANGELOG.md).

---

## Additional Docs

| Doc | Contents |
|-----|----------|
| [DEMOS.md](docs/DEMOS.md) | Indoor autonomy, stairs/ledges, stack checker, rosbag, Gazebo RL eval |
| [PRETRAINED.md](docs/PRETRAINED.md) | Model names, local paths, usage notes |
| [papers/README.md](docs/papers/README.md) | 14 local PDFs — stairs, parkour, recovery, adaptation |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | RL / autonomy / backend comparison tables |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | SLAM, obstacle tracking, Gazebo RL, RViz checks |
| [PROJECT_GROWTH_PLAN.md](docs/PROJECT_GROWTH_PLAN.md) | Feature and structure checklist |
| [quadsdk_notes.md](docs/quadsdk_notes.md) | Quad-SDK porting history + terrain test results |
| [CHANGELOG.md](docs/CHANGELOG.md) | Full bug postmortems / root-cause writeups |
| [training/terrain/README.md](training/terrain/README.md) | Stair/ledge generators + Unitree terrain_tool |

---

## References

- [CHAMP Framework](https://github.com/chvmp/champ) — ROS2 locomotion controller
- [Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym) — PPO policy training
- [legged_gym (ETH Zurich)](https://github.com/leggedrobotics/legged_gym) — original RL gym
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) — modern GPU training framework
- [docs/papers](docs/papers/README.md) — StairMaster, blind stairs, parkour, LEEPS, SoloParkour, RMA, FR-Net, DreamRiser
- [IsaacLab-Quadruped-Tasks](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks) — Go2 stairs RL tasks
- [Robot Parkour Learning](https://github.com/ZiwenZhuang/parkour) — gaps / climb / crawl
- [Extreme Parkour](https://github.com/chengxuxin/extreme-parkour) — fast parkour training
- [HF Go2 parkour checkpoints](https://huggingface.co/real-jiashu-yu/parkour-drl-checkpoints) — RPL / visual distill weights
