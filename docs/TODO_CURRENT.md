# Current TODO (2026-12-13). Single list; older files (TODO_DOING, TODO_v2, TODO_10H, PLAN) are history.

Rules: check `uptime`, `free -g`, `nvidia-smi`, `ps aux` first; one heavy job at a time; Gazebo comparisons only at load under 8, alternating models;
headless, fresh ROS_DOMAIN_ID/GZ_PARTITION in [50,232]; `/usr/bin/python3`; write the pass rule before a run; lat2 is the default walker.

## Queue 2026-12-17 (one heavy job at a time, nothing committed until the user says)
1. DONE (uncommitted): indoor clip re-recorded with a follow camera, `assets/gifs/quadruped/indoor_autonomy_nmpc_follow.gif` (25 moving frames, goal 3.5 m, offset -2.2 -2.2 2.6). Needed a rebuild of the Pinocchio-linked Quad-SDK packages (quad_utils, nmpc_controller, global_body_planner, local_planner, robot_driver, gazebo_plugins, gazebo_scripts) after apt moved Pinocchio 4.0 to 4.1; build output is git-ignored. NMPC 5 m flat check reached the goal again. Goal x=5 is on the room wall: do not use.
2. Gazebo walker retrain: resume `lat2` with Gazebo-like settings. Write the pass rule first. Evidence: 18 of 22 square-walk runs fell (`docs/data/gazebo_square_walks.txt`); falls 5 to 8 s into the first straight leg are unexplained.
   DONE 2026-12-18: robust7 FAILS its rule and the alternating Gazebo check (5 runs each) shows no benefit: lat2 3 of 5 fell, robust7 4 of 5. Verdict and data in `docs/data/robust3_pass_rule.md`, `docs/data/gazebo_square_walks.txt`. MuJoCo retrains with these knobs are ruled out; go to item 5.
3. Spot flat task: resume from `model_299.pt` (`~/isaac/IsaacLab/logs/rsl_rl/spot_flat/2026-12-17_00-33-50/`) for more iterations, then film. Spot stays out of the README.
   DONE 2026-12-18: resumed 300 more iterations (`~/isaac/IsaacLab/logs/rsl_rl/spot_flat/2026-12-18_02-12-13/model_598.pt`; mean reward 227, mean episode length 869 of 1000; one run, one seed). Film `~/isaac/go2_eval/spot_film_long.mp4` (40 s, 8 sampled frames all upright and walking). Log `training/logs/spot_more/`. Not in the README (user said Spot stays out).
4. Walk plus reach trained together (reach has only trained with the legs held).
5. Diagnose the early Gazebo falls (first 5 to 8 s). Seen so far: body height 0.20 to 0.24 m (squat) just before falls vs 0.27 to 0.30 m when walking well. Gains differ by setup: the recorder launches Gazebo with p_gain 20, d_gain 1.0, mu 1.0 (MuJoCo-matched), the launch default is 300/30/2.5; `GO2_RAND_GAINS=1` randomises kp 1 to 15x. Check whether lat2 was trained with it before choosing a retrain recipe.
   Test 1 (2026-12-18, rule written before the runs): is the Gazebo roll/pitch gyro too large for lat2? `rl_cmd_vel_go2_gz.py --gyro-scale` was measured at ~2 to 2.4x MuJoCo but every trial used 1.0. Run lat2, flat 4 m square, `--scale-prior`, alternating gyro-scale 1.0 and 0.45, 4 runs each, `training/logs/gz_gyro/`. Rule: if 0.45 falls <= 1 of 4 and 1.0 falls >= 3 of 4, run a larger check (10 each); otherwise gyro scale is not the cause (4 runs cannot show a small effect).
   Test 1 RESULT: gyro-scale is NOT the cause. 1.0: 2 of 4 fell; 0.45: 4 of 4 fell (falls at 11.9, 51.5, 103.7, 20.3 s), so the rule (0.45 <= 1 fall) is not met and the smaller scale looks worse (4 runs, weak). Rows in `docs/data/gazebo_square_walks.txt`.
   Test 2 RESULT (2026-12-18, one 40 s lat2 trial with `--debug`, `training/logs/gz_dbg/`, policy log `training/logs/run_logs/record_gz_policy.log`): observation timing is NOT the cause. Joint states and IMU each arrive 169 to 199 times per 50 ticks (1 s sim), equal counts, ~3.7 fresh messages per control tick; no starvation. What it does show: the body wobbles hard while walking straight (gravity-vector tilt up to 0.3, angular rate 1 to 2.9 rad/s) and the robot orbits the first waypoint (yaw cmd pinned at 0.4 rad/s, heading change -137 deg, 7.3 m walked in 41 s, fell nowhere in 40 s).
   Ruled out so far for the Gazebo falls: launch gains vs training range (lat2 saw kp up to 15x), latency range (robust7), gyro scale (0.45 worse), message timing. Still open: contact/friction model and torque limits (`scripts/sim_parity_check.py` needs a command-ladder CSV from each simulator), and the roll/pitch wobble amplitude itself. Next cheap step: command-ladder run in Gazebo (0.1 to 0.5 m/s straight, no turning) to see where the wobble starts, and compare with `training/eval_tracking.py` MuJoCo rows.
   DESIGN 2026-12-18 (not run): command ladder. Gazebo: `scripts/benchmark_gazebo.py --controller rl --rl-scale-prior --rl-vx V --trials 3 --goal 5` for V in 0.1 0.2 0.3 0.4 0.5, straight, alternate speeds, one CSV with a `cmd` column, run only at load under 8. MuJoCo: `training/eval_tracking.py` rows for the same commands (lat2, GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1). Configs: gz kp 20, kd 1.0, mu 1.0 (recorder launch); MuJoCo values from `training/envs/go2_mujoco_env.py`. Then `scripts/sim_parity_check.py --mujoco mj.csv --gazebo gz.csv --mj-config mj.json --gz-config gz.json`. Pass rule: the speed gap at each command is within 15% of the command and the fall gap within 0.2 (the script's own tolerances); the lowest command with a fall in Gazebo is where to look. About 15 trials, 1 hour on a quiet machine.
6. Mesh planner: a harder test where straight lines fail (dense rocks or a lower speed limit); both routes finished 8 of 8 so far.
   DESIGN 2026-12-18 (not run; heavy jobs paused while RAM is tight and Go2 training has priority): the planner only matters if the straight line fails. Both routes finished 8 of 8 with the scan-equipped Isaac rough policy, so that policy cannot show a benefit. Plan: (a) use the BLIND flat Isaac policy (`flat_model_6800.pt`, 48 obs, no height scan) on the rosnav rocks world, goal (30,10) whose straight line crosses 2 rocks and a tree; 8 robots straight vs mesh; (b) stricter planner via the new `mesh_route.py --steep 0.15` (default 0.43 rad) so the route avoids the slopes the blind policy dislikes. Pass rule (write before running): mesh finishes at least 2 more of 8 than straight, or straight finishes fewer than 6 of 8. If straight finishes 8 of 8 again the test is uninformative. Needs `training/isaac/go2_rocks_world.py` to accept the flat task and checkpoint (check its obs size first).
7. README (half done 2026-12-18, uncommitted): cut from 615 to 344 lines by moving five reference blocks, text unchanged, into `docs/REFERENCE.md` (277 lines); anchors rewritten and checked (0 broken links); `scripts/check_readme_numbers.py` now also reads REFERENCE.md (`read_claims`), 138 tests pass. Not done: shrink the largest GIFs (lower size or fps), cut further toward 200 only if wanted. Original kept at the scratchpad `quad_README_before.md` (lost on reboot; `git show HEAD:README.md` has the pushed one).
8. Third-party licence list (user deferred).

## Waiting on the user
- Commit and push of anything new (the user said not to commit now). Unpushed or uncommitted: `scripts/record_go2_rl_gz.py` turn-first option is already in the pushed rocks-world commit; uncommitted are `docs/TODO_DOING.md`, `scripts/render_rollout.py`, `training/envs/go2_mujoco_env.py` and this file.
- Cleanup of untracked bulk: `docs/overnight_logs` (563 MB), `training/tools_tmp` (85 MB), weak clips (`push_right_*`, `*_hd`, strip plots).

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
