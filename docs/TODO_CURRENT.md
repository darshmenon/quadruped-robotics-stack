# Current TODO (2026-12-13). Single list; older files (TODO_DOING, TODO_v2, TODO_10H, PLAN) are history.

Rules: check `uptime`, `free -g`, `nvidia-smi`, `ps aux` first; one heavy job at a time; Gazebo comparisons only at load under 8, alternating models;
headless, fresh ROS_DOMAIN_ID/GZ_PARTITION in [50,232]; `/usr/bin/python3`; write the pass rule before a run; lat2 is the default walker.

## Now
1. armclear1 to 3 all rejected (2026-12-13; armclear2 falls 27/30 under repeated pushes). Folded arm with unchanged lat2 is the open option (3/30 vs 1/30 repeated pushes); check in Gazebo. Future pass rules need the repeated push cell and episode mean speed.

## Next
2. Room world frontier exploration rerun (abandon backoff and completion guard are untested in Gazebo).
3. Gazebo rerun of lat2, robust6, cross track on a quiet machine (last runs were mostly load >= 8).
4. Arm reach: proximity reward zero beyond 0.12 to 0.18 m instead of the flat dense term (idea from the UR3 repo); staged shoulder baseline for the 22% stuck targets; reach only stage with legs held.
5. Outdoor world: why CHAMP falls, smaller room first, re-export the 3D map into the repo (it exists only in /tmp).
6. Map metrics against the world file geometry; static map navigation launch.

## Later
7. NMPC failures on gaps and steps; torque split logging on step_25cm; ASan planner rerun.
8. CHAMP as third baseline on one fixed benchmark protocol file.
9. Go2 torque limits 23.7/23.7/45.43 Nm and motor delay in MuJoCo, behind a flag.
10. 10 cm stairs.
11. Blog tables against CSVs; README GIF review; literature notes (push curricula, actuator limits).

## User decisions
- Cleanup of `training/logs` (9.7 GB), `docs/overnight_logs` (558 MB), `training/tools_tmp` (85 MB); untracked older files (assets/, plot and claims scripts, CSVs).
- Whether to make robust6 or an arm clear walker the default.

## Reach stage with legs held (2026-12-13)
- New flag `GO2_HOLD_LEGS=1`: leg action forced to 0, no trot prior, leg kp 40 (kp 20 sagged to belly height in 2 of 3 random-arm episodes).
- Sampled targets, level 0.5, delta shaping, 150k steps: last-20 final distance 0.077 m (baseline 0.169), far share 5%, 0 falls. Data: docs/data/reach_hold_kp40.csv.
- Caveat: training is noisy (far share swung 7% to 47% between blocks), one seed only. Next: second seed, then free the legs and check walking keeps working.

## Free legs check (2026-12-13)
- `training/compose_walk_reach.py`: lat2 legs (legs-only 45-D obs plus 9 gait dims, 5-frame history, asymmetric, trot prior, wide cmd) plus the hold_kp40 reach policy on the arm. The earlier 'does not walk' result was a harness bug (missing gait inputs). Fixed: 0/5 falls, speed 0.49-0.62 in 4 of 5 episodes (1 stood still, target 0.53 m away), reach final 0.07-0.12 m in the walking ones. lat2 alone walks 0.48 m/s with the arm stowed in the full env. Next: 30 episodes, pushes, second seed.
- From the UR3 repo (ur_gazebo_single_arm_env.py:270-289): proximity 4.5/(1+10d) plus asymmetric delta (progress x360, regress x90), a one-shot bonus on reaching 8 cm, reset prev_dist on episode reset.
- From rosnav (rosnav_bot/scripts): terrain_traversability.py (slope/step classification), gen_terrain_speed_mask.py and camera_terrain_speed_mask.py (Nav2 SpeedFilter masks), friction 0.25 to 1.2 worlds.
- Rosnav reusable pieces (/home/asimov/rosnav/src/rosnav_bot, not run for our robots): `scripts/mpc_core.py` + `pid_controller.py` (plain Python, liftable into the MuJoCo Go2-W loop); `nav_goal_bench.py` / `nav_waypoints.py` goal sequences; `benchmark.py` + `benchmark_nav_matrix.sh`; `stall_hunter.py`, `drive_pattern.py`, `replay_ab.py`; `ply_to_traversability.py`, `maps/terrain_outdoor.ply`, `maps/map_outdoor_rocks_3d.ply` (uncommitted there); `config/nav2_params_{mppi,rpp}.yaml`. Also ~/nav2_fault_inject, ~/nav2_doctor, ~/nav_explore_eval. Nav2 would need a cmd_vel/odom/scan bridge from MuJoCo.

## Reach seed 12 (2026-12-13, legs held, kp 40, delta shaping, curriculum level 0.5, 600k steps)
- Training: 604 episodes, 5 falls, last-100 mean final distance 0.086 m (last 20: 0.115), far (>0.3 m) share 9% (kp40 run: 24%).
- Fixed-seed eval `training/eval_reach_fixed.py`, seeds 500-529, 30 episodes, 400 steps, deterministic, no pushes: success (final < 0.10 m) hold_seed12 28/30, hold_kp40 24/30; mean final 0.062 vs 0.143 m; median 0.027 vs 0.062 m; 0 falls both.
- GIF: assets/gifs/reach_hold_seed12_hd.gif (4 episodes, seeds 500-503, final 0.037 / 0.045 / 0.018 / 0.017 m).
- Next: Go2-W goal driving training running (training/wheeled/go2w_goal_a.log); free legs reach+walk eval on 30 episodes with pushes.
- Overnight 2026-12-14: Go2-W goal PPO run c (1.5M steps) reached 1/30 (policy outputs near-zero actions), run b 8/30; scripted controller 20/20. Next: reward with velocity-toward-goal term, no action/step penalty, less smoothing, ent_coef 0.01.
- Walk+reach, 30 episodes, lat2 + hold_seed12, vx 0.4, no pushes: 2 falls (both in the first 50 steps), about half the episodes (14/30) stood still (speed under 0.06 m/s), the rest walked at 0.24-0.63 m/s; reach final distance mean 0.126 m. Weaker than the 5-episode result; look at why the walker stalls when the arm moves.
- Go2-W goal PPO run d (600k steps, velocity-toward-goal reward, no step/action penalty, smoothing 0.5, ent_coef 0.01): 29/30 goals, 1 fall (training/wheeled, assets/gifs/go2w_goal_d.gif). Next: second seed, pushes and friction, then B2W+Z1 with the arm reaching while driving; lat2 stall when the arm moves.
- Go2-W goal PPO run e (training seed 4, same recipe): 25/30 goals, 4 falls, so run d's 29/30 was partly luck. Falls look like hard turns tipping the body; try a lower turn scale or a tilt penalty.
