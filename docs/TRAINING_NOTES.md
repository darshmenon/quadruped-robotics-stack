# Training notes

Moved out of the README. Same text, same commands.

## Rough terrain + vision: blind vs. sighted

`training/train_vision_compare.py` trains blind (49-dim proprio) and sighted (67-dim, +18-point height-scan) policies on the same procedurally randomized terrain/obstacle curriculum:
```bash
python3 training/train_vision_compare.py --timesteps 1000000 --n_envs 8 --cmd 0.4 0.0 0.0
```
Output: `training/logs/vision_compare/{blind,sighted}/` + a comparison plot. Env is smoke-tested, not yet a full trained-and-evaluated comparison.

## Fall recovery (FR-Net-style)

Separate get-up policy trained from random fallen poses (ported from [FR-Net](https://github.com/lu-yidan/FR-Net)):
```bash
python3 training/train_recovery.py --timesteps 1000000 --n_envs 8
python3 training/play_recovery.py --model training/logs/recovery/best_model.zip
```
Compose with the walk policy: `python3 training/play_composed.py --walk training/logs/mujoco/best_model.zip --recovery training/logs/recovery/best_model.zip`.

## Asymmetric critic + staged curriculum

```bash
python3 training/train_mujoco.py --asymmetric --obs-history 5
python3 training/train_curriculum.py --asymmetric --obs-history 5 --gait   # flat -> rough -> stairs
python3 training/train_hl_nav.py --walk-model training/logs/mujoco/best_model.zip --timesteps 200000
```

## New Gazebo courses

```bash
ros2 launch launch/arena_go2.launch.py
ros2 launch launch/warehouse_go2.launch.py
ros2 launch launch/moving_obstacle_go2.launch.py
```
Fuel downloads: `python3 scripts/download_worlds.py` — see [training/envs/worlds/README.md](../training/envs/worlds/README.md).

## Stairs & ledge worlds

```bash
ros2 launch launch/stairs_ledges_go2.launch.py course:=stairs   # easy 6cm -> mid 8cm -> hard 12cm + descent
ros2 launch launch/stairs_ledges_go2.launch.py course:=ledges   # platforms, gaps, hollow stairs, curb
./scripts/train_stairs.sh                # sighted height-scan
./scripts/train_stairs.sh --blind        # proprioception only
```
Details: [training/terrain/README.md](../training/terrain/README.md). Regenerate worlds with `python3 scripts/generate_stairs_ledges.py`.

## Isaac Gym backend (requires NVIDIA Isaac Gym)

```bash
pip install -e training/
./scripts/train_policy.sh isaac go2 --headless
```
Registered tasks: `go2`, `h1`, `h1_2`, `g1`.

---

## Domain-randomisation presets

`training/domain_rand_presets.py` names the `GO2_*` randomisation settings (gain scale, gyro gain, actuation latency, friction, base mass, pushes): `none`, `mild`, `harsh`, and `default` (empty, so the environment keeps its own defaults). The environment reads the variables when it is imported, so set them first:

```bash
eval "$(python3 training/domain_rand_presets.py mild)"
```

Already-set variables are kept when `apply()` is used from Python. These are simulation settings, not measurements of a real robot.

