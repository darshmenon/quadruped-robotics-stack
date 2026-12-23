# Reference

Moved out of the README to keep it short: how the stack fits together, the repository layout, RL policy training, model policies, the robot list, intelligence modules, the roadmap and the doc index. Text is unchanged; only link targets were adjusted.

Back to the [README](../README.md).

## How It Fits Together

<img src="../docs/images/architecture_stack.svg" alt="How the Go2 stack fits together: goal point to Quad-SDK, cmd_vel to CHAMP and the RL policy, all driving Go2 in Gazebo, which feeds SLAM" width="100%">

---

<details>
<summary><strong>Table of Contents</strong></summary>

- [Status](../README.md#status)
- [Results](../README.md#results)
- [Known Limitations](../README.md#known-limitations)
- [Credits](../README.md#credits)
- [How It Fits Together](#how-it-fits-together)
- [Repository Structure](#repository-structure)
- [Setup](../README.md#setup)
- [Quick Start](../README.md#quick-start)
- [Locomotion Backends](../README.md#locomotion-backends)
- [RL Policy Training](#rl-policy-training)
  - [Walking policies](#walking-policies)
  - [Step climbing](#step-climbing-in-progress)
  - [Other RL pipelines](../docs/TRAINING_NOTES.md)
- [Model Policies](#model-policies)
- [SLAM & Autonomy](../README.md#slam--autonomy)
  - [2D SLAM](../README.md#2d-slam-slam-toolbox)
  - [3D LiDAR SLAM (RTAB-Map)](../README.md#3d-lidar-slam--mapping-rtab-map)
  - [Nav2](../README.md#nav2)
- [Available Robots](#available-robots)
- [Manipulator Arm](../README.md#manipulator-arm)
- [Intelligence Modules](#intelligence-modules)
- [Roadmap](#roadmap)
- [Additional Docs](#additional-docs)
- [References](../README.md#references)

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
| ![Go2 walking, side camera](../docs/images/go2_walk_demo.gif) | ![Go2 walking, follow camera](../docs/images/go2_walk_follow.gif) |

![Walking speed vs training steps, and speed-command tracking](../docs/images/walk_progress.png)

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

Older per-task reward curves (different reward functions, so the panels aren't comparable with each other or with the walker above) are in [docs/images/eval_comparison.png](../docs/images/eval_comparison.png), regenerated by `python3 scripts/plot_eval_comparison.py`. Notable: `flat walk (gated reward)` climbs to ~2300 by 3.6M steps then collapses — a reach-reward exploit, see [CHANGELOG](../docs/CHANGELOG.md).

#### Latest walker (`go2_walk_lat2`): training and progress

Same PPO + trot-prior recipe, retrained with domain randomisation so one policy runs in both MuJoCo and Gazebo: joint-gain scaling (`GO2_RAND_GAINS`), roll/pitch gyro gain (`GO2_RAND_GYRO`) and 0–2 step actuation latency plus joint noise (`GO2_RAND_LAT`). Wide velocity commands (`GO2_WIDE_CMD=1`). Weights: `training/pretrained/go2_walk_lat2/`.

The forward and turn-in-place clips are in [Results](../README.md#results).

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

### Gazebo backend

Real Gazebo Harmonic physics via ROS2 topics (`JointPositionController` + `ros_gz_bridge`).
```bash
./scripts/train_policy.sh gazebo                      # auto-launches Gazebo headlessly
ros2 launch training/launch/gazebo_rl.launch.py headless:=true    # or launch standalone
```
> Forward walking via `/cmd_vel` had a reward bug (fixed, retrain needed) — see [CHANGELOG](../docs/CHANGELOG.md#gazebo-rl-cmd_vel-reward-bug-native-gazebo-backend).

Multi-terrain world (ramps/stairs/rough patch/obstacles): `ros2 launch training/launch/gazebo_rl.launch.py world:="$(pwd)/training/envs/go2_multi_terrain.sdf"`.

### More training notes

Rough terrain with vision, fall recovery, asymmetric critic and curriculum, extra Gazebo courses, stairs and ledge worlds, the Isaac Gym backend and domain-randomisation presets are in [docs/TRAINING_NOTES.md](../docs/TRAINING_NOTES.md).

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

Full table and known-issue notes (including the arm's `reach` reward never having trained — fixed, not yet retrained): [docs/PRETRAINED.md](../docs/PRETRAINED.md), [CHANGELOG](../docs/CHANGELOG.md#reach-reward-never-trained-the-arm-mujoco-walkarm-reach).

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

## Available Robots

| Robot | Status |
|-------|--------|
| Unitree Go2 | **Working** — real URDF/meshes, NMPC + RL both drive it |
| Go2-W / B2W + Z1 arm (wheel-legged) | **Model only** — MuJoCo physics and open-loop driving in `training/wheeled/`, no controller or RL |
| Unitree H1 / H1_2 / G1 | legged_gym task only, no URDF vendored here |
| Spot / Mini Cheetah / ANYmal B / ANYmal C / Mini Pupper / Go1 | Stub — CHAMP config only, references an unvendored ROS1 `*_description` package |

Only Go2 actually spawns and walks; don't expect the stub rows to work as-is.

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

Full postmortems: [docs/CHANGELOG.md](../docs/CHANGELOG.md).

---

## Additional Docs

| Doc | Contents |
|-----|----------|
| [DEMOS.md](../docs/DEMOS.md) | Indoor autonomy, stairs/ledges, stack checker, rosbag, Gazebo RL eval |
| [PRETRAINED.md](../docs/PRETRAINED.md) | Model names, local paths, usage notes |
| [papers/README.md](../docs/papers/README.md) | 14 local PDFs — stairs, parkour, recovery, adaptation |
| [BENCHMARKS.md](../docs/BENCHMARKS.md) | RL / autonomy / backend comparison tables |
| [TROUBLESHOOTING.md](../docs/TROUBLESHOOTING.md) | SLAM, obstacle tracking, Gazebo RL, RViz checks |
| [PROJECT_GROWTH_PLAN.md](../docs/PROJECT_GROWTH_PLAN.md) | Feature and structure checklist |
| [quadsdk_notes.md](../docs/quadsdk_notes.md) | Quad-SDK porting history + terrain test results |
| [CHANGELOG.md](../docs/CHANGELOG.md) | Full bug postmortems / root-cause writeups |
| [training/terrain/README.md](../training/terrain/README.md) | Stair/ledge generators + Unitree terrain_tool |

---

