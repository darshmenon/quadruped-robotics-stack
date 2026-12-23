<div align="center">

# quadruped-robotics-stack

### Simulated Unitree Go2: an RL walker we trained, two other gait backends, SLAM and Nav2

![ROS2](https://img.shields.io/badge/ROS2-Humble-blue.svg)
![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-orange.svg)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.1-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

</div>

---

**One workspace where a Go2 walks, climbs steps, reaches with an arm and maps a room, with every result checked and every failure written down.** Pick the parts:

- **Walker:** our PPO policy (`go2_walk_lat2`), the Quad-SDK NMPC planner, or the CHAMP gait engine
- **Simulator:** MuJoCo for training, Gazebo Harmonic for ROS 2, Isaac Lab for terrain checks
- **On top:** SLAM Toolbox, RTAB-Map, frontier exploration and Nav2
- **Other robots:** Go2-W and B2W + Z1 wheeled models

| Our walker (MuJoCo, `go2_walk_lat2`) | Pretrained Isaac Lab policy on rocks |
|:---:|:---:|
| <img src="docs/images/go2_mujoco_plain_walk.gif" alt="Go2 walking in MuJoCo" width="420"> | <img src="assets/gifs/quadruped/go2_isaac_rocks.gif" alt="Go2 walking among rocks in Isaac Lab" width="420"> |

**New here?** Start with [Quick Start](#quick-start), then [Status](#status).

**Quickstart (three commands, needs ROS 2 Humble and Gazebo Harmonic, see [Setup](#setup)):**

```bash
git clone https://github.com/darshmenon/quadruped-robotics-stack.git && cd quadruped-robotics-stack/ros2 && source /opt/ros/humble/setup.bash && colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF && source install/setup.bash && cd ..
ros2 launch launch/gazebo_go2.launch.py
ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.3}}" --rate 10
```

More demos: `launch/slam3d_go2.launch.py explore:=true` (map a room), `./scripts/walk_quadsdk_go2.sh` (NMPC walk, extra setup below), `launch/stairs_ledges_go2.launch.py course:=stairs`. Full list in [docs/DEMOS.md](docs/DEMOS.md).

| Feature | State (details in [Status](#status) and [Results](#results)) |
|---|---|
| PPO walker in MuJoCo | Works: 0 falls in the friction, speed and push sweeps |
| PPO walker in Gazebo | Walks but falls within about a minute on a 16 m square (18 of 22 runs fell) |
| CHAMP gait engine | Default backend for SLAM on Go2; gait not tuned to Go2 physics |
| Quad-SDK NMPC | 10 of 10 reached a 5 m flat goal; terrain worlds partial |
| Stairs and ledges | CHAMP launch files for stairs and ledges; RL 3 cm steps 10 of 10 in MuJoCo |
| LiDAR SLAM | 2D (SLAM Toolbox) and 3D (RTAB-Map) mapping with frontier exploration on CHAMP |
| Terrains | Pretrained Isaac Lab policy (not ours) stayed up on 240 of 240 rough-terrain robots |
| Arm reaching | 28 of 30 fixed-seed targets with the legs held; walk plus reach not learned (one try failed its rule, see [Known Limitations](#known-limitations)) |

**What sets it apart:** the same walker was run in three simulators, and the results disagree. It walks in MuJoCo, falls within about a minute in Gazebo (single runs, even on flat ground), and a pretrained Isaac Lab policy stays up on 240 of 240 terrain robots. Closing that gap is the open problem, and the numbers are in [Results](#results). Everything is simulation and nothing has been validated on a real robot. Sources and failures: [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/CHANGELOG.md](docs/CHANGELOG.md).

**What is ours:** the RL walker and its robustness tests, step climbing, arm reaching, the wheeled-robot environments, and the ROS 2 / Gazebo integration. **What is not:** Quad-SDK, CHAMP and the Isaac rough-terrain policy (see [Credits](#credits)).

<details>
<summary><b>Contents</b></summary>

**Overview:** [Status](#status) · [Results](#results) · [Known Limitations](#known-limitations) · [Credits](#credits)

**Get started:** [Setup](#setup) · [Quick Start](#quick-start) · [How It Fits Together](docs/REFERENCE.md#how-it-fits-together)

**Walking and training:** [Locomotion Backends](#locomotion-backends) · [RL Policy Training](docs/REFERENCE.md#rl-policy-training) · [Walking policies](docs/REFERENCE.md#walking-policies) · [Step climbing](docs/REFERENCE.md#step-climbing-in-progress) · [Model Policies](docs/REFERENCE.md#model-policies)

**Arm and other robots:** [Manipulator Arm](#manipulator-arm) · [Available Robots](docs/REFERENCE.md#available-robots)

**Navigation:** [SLAM & Autonomy](#slam--autonomy)

**Reference:** [docs/REFERENCE.md](docs/REFERENCE.md) holds how the stack fits together, the repository layout, RL policy training, model policies, the robot list, intelligence modules, the roadmap and the doc index.

**Project:** [Roadmap](docs/REFERENCE.md#roadmap) · [Additional Docs](docs/REFERENCE.md#additional-docs) · [References](#references)

</details>

---

## Status

| Part | State |
|---|---|
| RL walking (`go2_walk_lat2`) | Works in MuJoCo. In Gazebo it walks but falls within about a minute. Reliable turning only in place. [Details](docs/REFERENCE.md#walking-policies) |
| Push recovery | `lat2` is the default. Retrains `robust3` and `robust4` were worse and were rejected. [Details](docs/BENCHMARKS.md) |
| RL step climbing | 3 cm steps 10 of 10 in MuJoCo, 5 cm measured but unstable, partial in Gazebo. [Details](docs/REFERENCE.md#step-climbing-in-progress) |
| Arm reaching | 28 of 30 fixed-seed targets with the legs held. Combined walk plus reach has not been learned end to end; the Dec 2026 attempt failed its pass rule ([Known Limitations](#known-limitations)). [Details](#manipulator-arm) |
| Wheeled robots (Go2-W, B2W + Z1) | Learned goal driving for Go2-W, open-loop only for B2W + Z1. MuJoCo only. |
| Quad-SDK NMPC | Walks a 5 m flat goal at about 0.63 m/s. Terrain worlds are partial. [Details](#quad-sdk-nmpc-locomotion--go2-walks) |
| CHAMP | Default backend for SLAM on Go2. Gait is not tuned to Go2 physics. |
| SLAM and Nav2 | 2D and 3D mapping with frontier exploration on CHAMP. The NMPC option is unmeasured. [Details](#slam--autonomy) |
| Other robots | Go2 is the only robot set up end to end. The other `urdf/*_config/` folders are stubs. |

---

## Results

**Same walker, three simulators**

| Simulator | Walker | Test | Result |
|---|---|---|---|
| MuJoCo | `go2_walk_lat2` | friction sweep, speed tracking, pushes up to 0.6 m/s | 0 falls in every cell (plots below) |
| Gazebo | `go2_walk_lat2` | walk a 5 m goal, 3 trials, gentle command | 3 of 3 reached, 0 falls (Nov 2026) |
| Gazebo | `lat2`, `gentle`, `robust6` | 16 m square on flat ground, 22 valid runs (Dec 2026) | 18 of 22 fell, mostly within 60 s; 2 finished the square, both `gentle` (9 runs, 7 fell). `lat2` fell 8 of 10, `robust6` 3 of 3. 4 more `gentle` runs lacked `--scale-prior` and stood still, so they are not counted |
| Gazebo | Quad-SDK NMPC | walk a 5 m goal, 10 trials | 10 of 10 reached, 0 falls (idle machine) |
| Isaac Lab | pretrained policy, not our walker | 240 robots on rough sub-terrains | 240 of 240 stayed up at 0.5 m/s |

<sub>Gazebo numbers are from [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The square-walk runs are in [docs/data/gazebo_square_walks.txt](docs/data/gazebo_square_walks.txt), a small sample and not a benchmark.</sub>

**Walking (MuJoCo, `go2_walk_lat2`)**

| Walking | Rotating in place |
|:---:|:---:|
| ![Go2 walking in MuJoCo](docs/images/go2_mujoco_plain_walk.gif) | ![Go2 rotating in place in MuJoCo](docs/images/go2_mujoco_plain_spin.gif) |

<sub>`robust4` was an attempt to make the walker more robust. In the 30-seed retrain check (0.6 m/s pushes, [docs/BENCHMARKS.md](docs/BENCHMARKS.md)) it fell 28 times against 1 for `lat2`, so `lat2` stays. The plots use a different test, 96 single pushes, where `lat2` fell 0 times. Plots from `docs/data/*.csv` are in [assets/plots/](assets/plots/), regenerated by `scripts/make_asset_plots.py`.</sub>

**NMPC walking (Gazebo, Quad-SDK)**

<p align="center"><img src="assets/gifs/quadruped/go2_nmpc_walking.gif" alt="Go2 walking under Quad-SDK NMPC control in Gazebo" width="600"></p>

<sub>Flat ground only: 10 of 10 runs reached a 5 m goal at about 0.63 m/s ([docs/BENCHMARKS.md](docs/BENCHMARKS.md)). Terrain worlds are partial. Setup and commands: [Quad-SDK](#quad-sdk-nmpc-locomotion--go2-walks).</sub>

**Robustness (MuJoCo, lat2 vs the retrains)**

| Speed by floor friction | Falls by push strength |
|:---:|:---:|
| ![Speed by floor friction](assets/plots/friction_speed.png) | ![Falls by push strength](assets/plots/push_strength.png) |

<sub>`lat2` had 0 falls in every cell. `robust3` and `robust4` fall more under 0.6 m/s pushes, which is why `lat2` stays. Data in `docs/data/`, regenerated by `scripts/make_asset_plots.py`.</sub>

**Step climbing (MuJoCo, RL + height scan)**

![Go2 climbing four 3 cm steps in MuJoCo](docs/images/go2_mujoco_climb_h03.gif)

<sub>The 3 cm climber reached the top in 10 of 10 evaluation episodes. Numbers for 5 cm steps are in [Step climbing](docs/REFERENCE.md#step-climbing-in-progress). Demo: `python3 training/office_demo.py --steps --cam side --record out.mp4`.</sub>

**Wheel-legged robots (MuJoCo)**

| Go2-W drives to a goal (seed 3) | Go2-W drives to a goal (seed 4, includes a fall) |
|:---:|:---:|
| ![Go2-W goal driving, seed 3](assets/gifs/wheeled/go2w_goal_d.gif) | ![Go2-W goal driving, seed 4](assets/gifs/wheeled/go2w_goal_e.gif) |

| What | Result |
|---|---|
| Learned goal driving (Go2-W, PPO, 600k steps) | 29 of 30 goals (seed 3), 25 of 30 (seed 4) |
| Test | 30 random goals 1 to 2.5 m away, reached = within 0.25 m, flat floor, legs fixed, no pushes |
| Not learned | Go2-W and B2W + Z1 arm driving at a constant wheel speed, no controller (clips below) |

| Go2-W open-loop | B2W + Z1 arm open-loop, arm sweeping |
|:---:|:---:|
| ![Go2-W open-loop driving](assets/gifs/wheeled/go2w_drive_physics.gif) | ![B2W with Z1 arm open-loop driving](assets/gifs/wheeled/b2w_z1_drive_arm_physics.gif) |

<sub>Models come from `legged-robots-manipulation`, converted in `training/wheeled/`. Clips are recoloured by `colorize_go2w.py` because the source model is all white. Two earlier training attempts failed (8 and 1 of 30) until the step and action penalties were removed.</sub>

**Uneven terrain (Isaac Lab, pretrained policy)**

| Course: rough ground, stairs, blocks, slope | Rocks and trees (rosnav world) |
|:---:|:---:|
| ![Go2 on an uneven terrain course in Isaac Lab](assets/gifs/quadruped/go2_isaac_uneven_course.gif) | ![Go2 walking among rocks in Isaac Lab](assets/gifs/quadruped/go2_isaac_rocks.gif) |

| Test | Result |
|---|---|
| 43 m course: rough ground, 10 cm steps, uneven blocks, 12 degree slope | 1 robot, finished upright (single run) |
| 119 m route over the rosnav heightmap world, no obstacle avoidance | 8 of 8 robots finished |
| Isaac's six rough sub-terrains, 240 robots | 240 of 240 stayed up at 0.5 m/s, 238 of 240 at 1.2 m/s with a turn |

<sub>The policy is the pretrained Isaac Lab one from Go2_Isaac_ros2. Scripts and details in [training/isaac/](training/isaac/). Our own Gazebo walker still falls within about a minute, so this is the target to match.</sub>

**Other robot in Isaac Lab: ANYmal-D flat walk**

![ANYmal-D flat walk in Isaac Lab](assets/gifs/quadruped/anymal_d_isaac_flat_walk.gif)

<sub>Trained 250 to 300 iterations with Isaac Lab's flat velocity task and rsl_rl PPO, about 5 minutes on an RTX 3500 Ada.</sub>

**Mapping (3D lidar SLAM, CHAMP)**

<p align="center"><img src="docs/images/go2_slam3d_rtabmap.gif" alt="Go2 3D LiDAR SLAM with RTAB-Map in RViz" width="600"></p>

---

## Known Limitations

- No real-robot validation of anything.
- The Gazebo RL walker drifts in heading and falls within about a minute.
- Walking and arm reaching were never learned together; reaching only trains with the legs held. Dec 2026: an arm trained with frozen `lat2` legs free (`walk_reach12`, one seed) failed its pass rule (12 of 30 episodes stood still against a limit of 7, mean reach 0.134 m against 0.10 m). Standing still is not the arm: `lat2` alone with the arm held also stood still in 11 of 30. Untested hypothesis: the eval draws a random gait command at every reset. `training/compose_walk_reach.py --force-trot` (default unchanged) is there to test it; not yet run. Rule and notes: [docs/data/walk_reach_pass_rule.md](docs/data/walk_reach_pass_rule.md).
- The 5 cm step climber was measured at one checkpoint and later fell in re-evaluation.
- NMPC terrain worlds are partial, with planner crashes on several.
- The generic-robot CHAMP setup does not run end to end on Gazebo Harmonic.
- Wheeled results are MuJoCo only, one training recipe, two seeds.

## Credits

- [Quad-SDK](https://github.com/robomechanics/quad-sdk) (NMPC planner), vendored in `ros2/quad_sdk/`.
- CHAMP (gait engine) and the Unitree Go2 model and meshes.
- Go2_Isaac_ros2 (pretrained Isaac Lab rough-terrain policy).
- `legged-robots-manipulation` (Go2-W and B2W + Z1 models).
- Isaac Lab and rsl_rl for the ANYmal-D clip.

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
See [RL Policy Training](docs/REFERENCE.md#rl-policy-training) for details.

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
ros2 launch launch/slam3d_go2.launch.py explore:=true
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

## Manipulator Arm

Go2 can carry a 5-DOF arm with a 2-finger parallel gripper mounted on the body — CHAMP's stock demo arm, reworked into a reusable xacro macro and mounted on Go2's `base` link.

```bash
ros2 launch training/launch/gazebo_rl.launch.py
```

![Go2 with manipulator arm](docs/images/go2_manipulator_arm.png)

Driven via `ros2_control` (`arm_position_controller`). Wired into the MuJoCo RL env (`training/envs/go2_mujoco_env.py`) with a reach reward. Trained together with walking, that reward never left the floor — see [CHANGELOG](docs/CHANGELOG.md#reach-reward-never-trained-the-arm-mujoco-walkarm-reach). A separate reach-only stage with the legs held (`GO2_HOLD_LEGS=1`, delta shaping) does train (28 of 30 targets within 0.10 m on fixed seeds, `training/eval_reach_fixed.py`). Walk plus reach with frozen `lat2` legs (`training/reach_walk_train.py`, `compose_walk_reach.py` eval) failed its pass rule in Dec 2026; the standing-still seems to come from the eval's random gait draw, not the arm (hypothesis, not yet tested). **Not yet done:** not wired into NMPC or CHAMP's gait engine.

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
