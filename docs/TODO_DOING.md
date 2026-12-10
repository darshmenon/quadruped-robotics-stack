# Doing and TODO (2026-12-10)

Everything is paused. Simulation only.

## Done 2026-12-10 (second half)
- Friction sweep finished: `docs/data/friction_sweep.csv`; push timing: `docs/data/push_timing.csv`.
- Speed rescale verified in MuJoCo: targets 0.1/0.2/0.3/0.4 gave 0.09/0.23/0.31/0.41 m/s, 0 falls (table `docs/data/walk_tracking_lat2_widecmd.csv`). Not yet tried in Gazebo.
- Push map `--scene` option.
- 3D map: first CHAMP run in the outdoor world gave a noisy 60 m disc, robot fell 55+ times; exports in /tmp/go2_rtabmap/export, not in the repo.

## Paused (resume, do not restart)
(The friction sweep is done; nothing is paused now.)
- Friction sweep: `eval_robustness.py`, three walkers (lat2, robust3, robust4), friction 0.2 0.3 0.4 0.5 0.7 1.5x, 30 episodes, seed 7000, output `docs/data/friction_sweep.csv`. Processes 247639 (shell) and 278757 (python) are stopped with SIGSTOP; resume with `kill -CONT 247639 278757`. If the machine rebooted, rerun it.

## Done today, not yet committed
- `wide_trot_offset` shared by the MuJoCo env and the Gazebo bridge (same output as the old code on 2000 random inputs).
- Bridge options, all off by default: `--scale-prior` (prior scaled by vx and wz, as lat2 was trained), turning in place when `--scale-prior` is on, `--speed-table` (speed command rescale). Benchmark flag `--rl-scale-prior`.
- Tests: 110 passed before the turning fix; the 16 related tests pass after it.
- Committed and pushed earlier: NMPC slack logging, eval tools, push map, speed calibration, pytest config.

## Result: push timing test (0.6 m/s push, 8 directions x 12 seeds = 96 per cell)
| Push at | lat2 | robust4 |
|---|---|---|
| 1.5-2 s (warmup 75) | 0/96 | 5/96 |
| 2-2.5 s (100) | 0/96 | 7/96 |
| 3-3.5 s (150) | 0/96 | 9/96 |
| 6-6.5 s (300) | 0/96 | 13/96 |

robust4 falls MORE the later the push, so the "weak while settling after the start" guess is wrong. Cause still unknown. Earlier finding: robust4 is weak to pushes toward 270 deg (6/12). Data is in the scratchpad (`timing_*.csv`), not yet in `docs/data`.

## TODO, quick
1. Verify the speed rescale: fresh lat2 speed table with the bridge's gait setting, then check real speed at 0.1-0.4 m/s.
2. Finish and record the friction sweep.
3. Copy the timing CSVs into `docs/data` and commit with the bridge changes.
4. Push map `--scene` option (rough, stairs).
5. Script that checks every README number against `docs/data`.

## TODO, medium (Gazebo)
6. Test `--scale-prior`, turn in place and `--speed-table` in Gazebo (headless, fresh ROS_DOMAIN_ID/GZ_PARTITION in [50,232], check `ps aux` first).
7. MuJoCo vs Gazebo stand comparison (base height over time); then match gains (300/30 vs 20/0.5).
8. Walk the MuJoCo policy in Gazebo.
9. Follow up the one flagged run in the 20-run NMPC replication.

## TODO, large
10. Push weakness: diagnose why robust4 falls more on later and rightward pushes (per-term reward, stall penalty, curriculum 0.85) before any retrain; write the pass rule first. lat2 stays default.
11. NMPC failures on steps and gaps (read the new NMPC_SLACK logs from a failing run).
12. 10 cm stairs.
13. Arm reach reward: fix the reward before training again.
14. CHAMP as a third baseline.

## Ideas
- Push timing curve by gait phase.
- Speed overshoot check: all walkers run well above the commanded 0.3 m/s; does slowing them reduce falls?

## Notes
- Memory is tight (about 3 GB free, 11 GB swap): run one job at a time. GPU is idle.
- The shell's default python is another project's venv; use `/usr/bin/python3`.
