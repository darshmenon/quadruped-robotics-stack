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
