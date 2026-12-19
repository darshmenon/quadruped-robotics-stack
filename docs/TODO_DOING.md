# Doing and TODO (2026-12-10)

Nothing is running or paused. Simulation only.

## Update 2026-12-18 (walk+reach)
- walk_reach12 FAILED its pass rule (stood still 12/30 > 7, reach 0.134 m > 0.10); lat2 alone with the arm held stands still 11/30, so the arm is not the cause. Data and notes: `docs/data/walk_reach_pass_rule.md`, logs `training/logs/walk_reach/`.
- Next: 1. stand-still fix (force trotting gait after reset, check `gait_cmd` per episode) [heavy]; 2. new pass rule; 3. arm retraining [heavy]. Nothing committed.


## Done 2026-12-10
- Push map (900 trials), push timing (768), friction sweep: `docs/data/push_map.csv`, `push_timing.csv`, `friction_sweep.csv`. Roadmap row for slippery ground updated.
- Speed rescale verified in MuJoCo: targets 0.1/0.2/0.3/0.4 gave 0.09/0.23/0.31/0.41 m/s, 0 falls, 8 episodes each (`docs/data/walk_tracking_lat2_widecmd.csv`, `speed_rescale_check.csv`). Not yet tried in Gazebo.
- `wide_trot_offset` shared by the MuJoCo env and the Gazebo bridge; bridge options (all off by default) `--scale-prior`, turn in place with it, `--speed-table`; benchmark flag `--rl-scale-prior`. Committed.
- Push map `--scene` option (committed). First rough-ground check (level 0.5, lat2, 6 episodes per cell): 3/6 falls pushed toward 270 deg, 0/6 elsewhere and in the control.
- `scripts/render_rollout.py` got `--push` and `--seed`; clips of lat2 surviving and robust4 flipping after the same push.
- `assets/` filled: `assets/plots/*.png` (six plots plus two frame strips), `assets/gifs/push_right_*.gif`; `scripts/make_asset_plots.py` regenerates the plots from `docs/data`.
- Blog session wrote a MuJoCo-only post from our CSVs and plots (uncommitted in their repo). 
- 3D map: first CHAMP run in the outdoor world gave a noisy 60 m disc, robot fell 55+ times; exports in /tmp/go2_rtabmap/export, not in the repo.

## Results to keep in mind
- Push timing (0.6 m/s, 96 pushes per cell): lat2 0 falls in every window; robust4 5, 7, 9, 13 for pushes at about 1.5, 2, 3, 6 s. robust4 falls MORE the later the push, so "weak while settling" is wrong; cause unknown. robust4 is also weak to pushes toward 270 deg (6/12).
- Friction: no falls for any walker at 0.2-1.5x; speed loss only. lat2 keeps 59% at 0.2x; robust4 nearly stalls at 0.5x and below.

## TODO, uncommitted work to commit (user decides when)
1. `assets/`, `scripts/make_asset_plots.py`, `scripts/render_rollout.py`, `docs/data/speed_rescale_check.csv`.
2. This file stays uncommitted by the user's choice.

## TODO, quick (MuJoCo, no Gazebo)
3. Rough-ground push map: full run (all directions, 12 seeds) and save to `docs/data`.
4. Push-recovery clip set: a few seeds per walker, lat2 pushed from each direction.
5. More clips with the follow camera: walking, turning in place, stairs.
6. Push curve by gait phase (exactly when in the stride a push does the most harm).
7. Speed overshoot check: all walkers run well above the commanded 0.3 m/s; does slowing them reduce falls?
8. Compare the blog post's tables with our CSVs.
9. Watch the README GIFs frame by frame and write down what each shows; check whether `go2_mujoco_plain_*` duplicate `go2_walk_v2_*` (same file sizes).
10. Check the licence of the MuJoCo scene model (`training/envs/go2_scene.xml`) before any clip is published.

## TODO, medium (Gazebo; needs a quiet machine: load under 8, memory free)
11. Test `--scale-prior`, turn in place and `--speed-table` in Gazebo (headless, fresh ROS_DOMAIN_ID/GZ_PARTITION in [50,232], check `ps aux` first).
12. MuJoCo vs Gazebo stand comparison (base height over time); then match gains (300/30 vs 20/0.5).
13. Walk the MuJoCo policy in Gazebo.
14. Follow up the one flagged run in the 20-run NMPC replication.
15. Better 3D map: smaller room world so walls are in range, find why CHAMP keeps falling (55+ resets), re-run, re-export, render.

## TODO, large
16. Push weakness: diagnose why robust4 falls more on later and rightward pushes (per-term reward, stall penalty, curriculum 0.85) before any retrain; write the pass rule first. lat2 stays default.
17. NMPC failures on steps and gaps (read the NMPC_SLACK logs from a failing run).
18. 10 cm stairs.
19. Arm reach reward: fix the reward before training again.
20. CHAMP as a third baseline.

## Notes
- Memory is tight (about 3 GB free, 11 GB swap): run one job at a time. GPU is idle.
- Another Claude session runs a Gazebo world (`rosnav_bot`), load average about 10; Gazebo benchmarks wait for it.
- The shell's default python is another project's venv; use `/usr/bin/python3`.
