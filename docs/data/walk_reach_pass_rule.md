# Walk+reach pass rule (written 2026-12-18, before any walk+reach run)

Setup: lat2 (frozen, `training/pretrained/go2_walk_lat2`) drives the 12 leg actions. The arm policy (19-D action head, only the 7 arm dims used)
is resumed from `hold_seed12` and trained with legs free, trot prior and wide cmd on, vx 0.4, reach delta shaping, curriculum level 0.5,
no pushes, 600k steps, seed 12, one run. Script `training/reach_walk_train.py`, tag `walk_reach12`.

Eval: `training/compose_walk_reach.py`, 30 episodes (seeds 700-729), vx 0.4, no pushes, 1000 steps, deterministic.
Baseline (hold_seed12, same eval, 2026-12-13): 2 falls, 14/30 stood still (speed < 0.06 m/s), reach final mean 0.126 m.

walk_reach12 PASSES only if all hold:
1. falls <= 2 of 30;
2. stood still (speed < 0.06 m/s) <= 7 of 30;
3. mean final reach distance <= 0.10 m (over all 30 episodes);
4. mean speed of the walking episodes >= 0.24 m/s.
Otherwise FAIL; no retune on the same eval seeds. One seed only: a pass is a single-run result.

## Verdict (2026-12-18): walk_reach12 FAILS
Eval: `compose_walk_reach.py --tag walk_reach12 --vx 0.4 --episodes 30` (seeds 700-729, no pushes), one run, one seed. Log `training/logs/walk_reach/eval.log`.
| condition | rule | result | |
|---|---|---|---|
| falls | <= 2 | 2 | pass |
| stood still (< 0.06 m/s) | <= 7 | 12 | FAIL |
| mean final reach | <= 0.10 m | 0.134 m | FAIL |
| walking-episode speed | >= 0.24 m/s | 0.43 m/s | pass |
Baseline hold_seed12: 2 falls, 14 stood still, 0.126 m. So the arm trained with legs free left standing-still about the same (12 vs 14) and reach slightly worse (0.134 vs 0.126). No retune on these seeds.

## Diagnosis note (2026-12-18): NOT a pass/fail run
Question: does lat2 alone stand still as often as the 12-14 of 30 seen with the arm policy? `compose_walk_reach.py --arm-zero --vx 0.4 --episodes 30`
(arm action held at 0, no reach policy; seeds 700-729, wide cmd, trot prior, no pushes, 1000 steps, deterministic). Log `training/logs/walk_reach/diag_lat2_armzero.log`.
Result: falls 2/30, stood still (< 0.06 m/s) 11/30, mean speed of walking episodes 0.43 m/s. (Reach distance is meaningless here, the arm never reaches.)
Reading: lat2 with the arm held stands still 11/30, about the same as hold_seed12 (14) and walk_reach12 (12), and walks at the same speed (0.43). So the standing-still is not caused by the arm policy; it comes from lat2 in this eval setup (same seeds). One run, deterministic.

## Hypothesis note (2026-12-18): why lat2 stands still in 11-14 of 30 eval episodes. HYPOTHESIS, not tested (code and CSVs read only, no sim run)
Evidence:
- `walk_tracking_lat2_widecmd.csv` / `walk_tracking_lat2.csv` (`eval_tracking.py`, fixed trotting gait, `use_curriculum=False`): lat2 at cmd 0.3 to 0.5 walks 0.41 to 0.59 m/s, no stall except cmd 0.1 (0.03 m/s, expected: 0.1 is below the prior and the stall rule). So the policy itself does not stall at vx 0.4 on this harness.
- `compose_walk_reach.py` builds the env with `use_curriculum=True, initial_curriculum_level=0.5, gait_conditioned=True`. Each `env.reset()` then calls `_sample_gait_cmd()` (`go2_mujoco_env.py:525`): at curriculum level >= 0.35 the gait is drawn from trot/the other presets with weights 0.55 / 0.2 / 0.15 / 0.1, plus random frequency (1.5-3.5 Hz) and foot-swing cue. So about 45% of episodes get a non-trot gait command, which is 13-14 of 30; the observed stand-stills are 11-14 of 30. The harness overrides `env.cmd` to (0.4, 0, 0) after the reset but never resets the gait command.
- Episode speeds in the arm-zero diagnosis are bimodal (about 0.0-0.03 vs 0.53-0.63, a few 0.1-0.2), which fits a per-episode switch like the gait draw rather than a random fall or a command threshold.
- Ruled out by reading: the command is not 0 or below the 0.15 sampler floor (cmd fixed at 0.4 after reset); `is_stalling` (go2_mujoco_env.py:686) only affects reward, not control.
Proposed fix (not applied): in the eval harness set the gait to the trotting default after reset (`env.gait_cmd = env._default_gait_cmd("trotting")`, then `o = env._get_obs()`), or build the env with `use_curriculum=False` like `eval_tracking.py`, and re-run the same 30 seeds for lat2 arm-zero. Check first by logging `env.gait_cmd` per episode and comparing it with the stand-still episodes. If stand-stills drop to about 0-2 of 30, the earlier walk_reach12 and hold_seed12 numbers were confounded by the gait draw. The pass rule stays as written; any re-eval under the fix would be a new rule, written before the run. Note the arm policies were also trained with random gait draws, so a fixed-trot eval is a different condition from their training.

## Diagnosis result (2026-12-20): hypothesis CONFIRMED (not pass/fail)
lat2 arm-zero, seeds 700-729, vx 0.4, GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1, one run each, logs `training/logs/walk_reach/diag_gait_logged.log` and `diag_force_trot.log`.
| condition | falls | stood still (<0.06 m/s) | mean speed of walking eps |
|---|---|---|---|
| gait as drawn at reset | 2 | 11 | 0.43 |
| `--force-trot` | 3 | 0 | 0.37 |
Only 5 of 30 draws had bound 0.5, so the stall is not only the bound gait: the drawn frequency/phase/offset also matter. Conclusion: the 11-14 stand-stills in the earlier evals came from the random gait draw in the eval harness, not from lat2 or the arm policy.

## New rule v2 (written 2026-12-20 BEFORE the runs below). Eval condition: `compose_walk_reach.py --force-trot`, seeds 700-729, vx 0.4, no pushes, 1000 steps, deterministic
Runs: (1) hold_seed12 and (2) walk_reach12 under `--force-trot`. These are evals of existing policies, no training.
A policy PASSES v2 only if: falls <= 3 of 30; stood still <= 2 of 30; mean final reach distance <= 0.10 m over all 30; walking-episode speed >= 0.24 m/s.
Decision: if walk_reach12 passes, it is the walk+reach policy under trot (one seed, one condition, say so). If neither passes, retrain the arm with trot forced in training, under a new rule.

## v2 verdict on existing policies (2026-12-20), `--force-trot`, seeds 700-729, logs `training/logs/walk_reach/v2_*.log`
| policy | falls (<=3) | still (<=2) | final reach (<=0.10) | speed |
|---|---|---|---|---|
| hold_seed12 | 3 | 1 | 0.145 | 0.38 |
| walk_reach12 | 2 | 1 | 0.138 | 0.36 |
Both FAIL on reach only. Stand-stills are gone, so the remaining gap is the arm reaching while the body walks.

## Retrain rule v3 (written 2026-12-20 BEFORE the run)
Run: `reach_walk_train.py --force-trot --init hold_seed12 --seed 13 --steps 600000 --tag walk_reach_trot13` (same recipe as walk_reach12 except trot forced after every reset, new seed 13, one run).
Eval: `compose_walk_reach.py --tag walk_reach_trot13 --force-trot --vx 0.4 --episodes 30` (seeds 700-729, no pushes). Same four conditions as v2 (falls <=3, still <=2, final reach <=0.10 m, walking speed >=0.24).
The eval seeds were used to score the older policies but never to tune; this policy sees them only at eval. PASS = single-seed, single-condition result. FAIL = no retune on these seeds; record and stop.

## Go2-W third seed (rule written 2026-12-20 BEFORE the run)
Run f: same recipe as runs d and e (`training/wheeled/run_tag.sh f 600000 5`: 600k steps, training seed 5), then the trainer's own 30-goal eval (seeds 1000-1029, goal within 0.25 m). One run, flat floor, legs fixed, no pushes.
Not a pass/fail on the policy: it measures spread. Report d 29/30, e 25/30, f ?/30 and the median. Typical result = the median of the three. No retune on these seeds.

## Retrain v3 verdict (2026-12-21), walk_reach_trot13, `--force-trot`, seeds 700-729, 30 episodes, one run, one seed
| condition | rule | result | |
|---|---|---|---|
| falls | <=3 | 0 | pass |
| stood still | <=2 | 0 | pass |
| mean final reach | <=0.10 m | 0.099 m | pass |
| walking speed | >=0.24 | 0.47 | pass |
Verdict: **PASS**. Log `training/logs/walk_reach/v3_walk_reach_trot13.log`. No retune on these seeds.

## Second seed of the forced-trot retrain (rule written 2026-12-22 BEFORE the run)
Why: walk_reach_trot13 passed v3 with a reach margin of 0.001 m (0.099 vs 0.10), one seed. Run: identical recipe, `--seed 14 --tag walk_reach_trot14`, `--force-trot --init hold_seed12`, 600k steps. Eval: identical (`--force-trot`, seeds 700-729, vx 0.4, no pushes, 30 episodes).
Same four conditions as v3 (falls <=3, still <=2, final reach <=0.10 m, walking speed >=0.24 m/s). No retune on these seeds.
Reading: trot14 passes -> "reproduces on 2 of 2 seeds". trot14 fails -> report the spread (trot13 pass, trot14 fail), and call the trot13 pass not reproducible. Either way both numbers are quoted.

## Retrain v3 second-seed verdict (2026-12-21), walk_reach_trot14, `--force-trot`, seeds 700-729, 30 episodes, one run, one seed
| condition | rule | result | |
|---|---|---|---|
| falls | <=3 | 3 | pass |
| stood still | <=2 | 0 | pass |
| mean final reach | <=0.10 m | 0.120 m | FAIL |
| walking speed | >=0.24 | 0.47 | pass |
Verdict: **FAIL**. Log `training/logs/walk_reach/v3_walk_reach_trot14.log`. No retune on these seeds.

## Two-seed conclusion (2026-12-22): the trot13 pass does NOT reproduce
| run | seed | falls | still | mean final reach | speed | verdict |
|---|---|---|---|---|---|---|
| walk_reach_trot13 | 13 | 0 | 0 | 0.099 m | 0.47 | PASS (margin 0.001 m) |
| walk_reach_trot14 | 14 | 3 | 0 | 0.120 m | 0.47 | FAIL (reach) |
Same recipe, same eval (`--force-trot`, seeds 700-729, no pushes), one run per seed, simulation only. By the rule written before the run: report the spread and do not claim walk+reach works. Honest reading: with forced trot the arm reaches about 0.10 to 0.12 m while walking, right at the rule's edge; stand-stills are gone (0 of 30 in both) and walking speed is 0.47 m/s in both. Baselines under the same eval: hold_seed12 0.145 m, walk_reach12 0.138 m, so training with forced trot improved reach by about 0.02 to 0.05 m, but not reliably below 0.10 m. No retune on these seeds.

## Gazebo fall hazard with the flight recorder (rule written 2026-12-22 BEFORE the run)
Run: `benchmark_gazebo.py --controller rl --rl-scale-prior --rl-vx 0.4 --trials 10 --goal 8 --timeout 60 --flight-recorder`, lat2, launch gains 20/1.0, mu 1.0, flat open world, headless, own ROS_DOMAIN_ID per trial, only at load < 8. CSV `docs/data/gazebo_hazard_vx04.csv`, recorder files `training/logs/flight/`.
Question: do falls have a visible precursor? Pass/fail is on the data, not the policy. Report fall count of 10 and fall times. If >= 3 falls AND >= 3 non-falls exist: compare, for the 3 s before each fall (and a matched 3 s window mid-walk for non-falls), mean base height, max |roll/pitch|, max joint-velocity; a signal counts as a precursor only if every fall exceeds the max over the non-falls. If < 3 falls or < 3 non-falls: report "not enough contrast", no conclusions. 10 trials cannot show small effects.

### Gazebo hazard run, partial result (2026-12-23): stopped at trial 6 of 10 by a machine reboot
Trials 1-5, lat2 at 0.4 m/s, goal 8 m, `docs/data/gazebo_hazard_vx04.csv`: 4 fell (after 3.5, 6.5, 7.7 and 12.1 s, at 1.3 to 5.1 m), 1 reached the goal (15.7 s). Under the rule (needs >= 3 falls AND >= 3 non-falls) this is NOT enough contrast: 1 non-fall, so no precursor comparison. The flight recorder wrote no new file (`training/logs/flight/` has only the 2026-12-06 files; check `training/logs/run_logs/bench_flight_*.log`). Honest claim: 4 of 5 Gazebo trials at 0.4 m/s fell within 12 s, one run, one policy; the rate matches the earlier pooled picture of early falls. Trials 6-10 not run.

### Gazebo hazard run, rerun with a pose trace (rule amended 2026-12-23 BEFORE the run)
The flight recorder only subscribes to NMPC topics, so it cannot record the RL stack. New `scripts/benchmark_gazebo.py --trace` writes each trial's base pose (sim s, x, y, z, yaw relative to start) to `training/logs/gz_trace/trace_<domain>.csv`. Rerun: all 10 trials, same settings as before, `--trace` instead of `--flight-recorder`, CSV `docs/data/gazebo_hazard_vx04_b.csv`.
Contrast rule unchanged (>= 3 falls and >= 3 non-falls, else "not enough contrast"). Signals compared over the 3 s before each fall, against matched 3 s windows from the non-falls (mid-walk, 5-8 s): mean base height z, std of z, heading drift |yaw| change, forward speed. A precursor counts only if every fall is beyond the range of all non-falls. The joint and IMU signals are NOT recorded, so this can only rule in a body-height or heading precursor.

### Gazebo hazard rerun result (2026-12-23): NOT ENOUGH CONTRAST, no precursor claim
10 trials, lat2, vx 0.4, goal 8 m, flat open world, load under 8, `docs/data/gazebo_hazard_vx04_b.csv`, traces `training/logs/gz_trace/` (one run, one policy). 8 fell (at 4.3, 5.5, 9.6, 11.9, 14.7, 16.0, 16.3 and 31.2 s walking time, 1.5 to 7.3 m travelled), 2 reached the goal (14.3 and 15.5 s). Rule needs >= 3 non-falls, so no precursor comparison is claimed.
Descriptive only (3.5 s to 0.5 s before the fall, so the collapse itself is excluded; non-falls: 5 to 8 s): mean base height 0.20 to 0.26 m before falls vs 0.257 and 0.266 m in the 2 non-falls; height wobble (std of z) 0.008 to 0.032 vs 0.013 and 0.016; forward speed 0.03 to 0.48 vs 0.44 and 0.62 m/s. The ranges overlap (one fall at 17.7 s had 0.256 m height, one at 34 s had 0.008 wobble and 0.03 m/s speed, i.e. nearly stalled), so there is no clean precursor in body height, wobble or speed. A weak tendency to a lower, wobblier body before a fall is not established with 2 non-falls.
Claim for the site: in Gazebo, lat2 fell in 8 of 10 straight 8 m walks at 0.4 m/s (median about 14 s). Cause still open; joint and IMU data were not recorded.

## Mesh planner with a BLIND policy on the rocks world (rule written 2026-12-23 BEFORE the run)
Setup: `training/isaac/go2_rocks_world.py` with the flat Isaac Go2 policy (`~/isaac/go2_pretrained/flat_model_6800.pt`, 48 obs, no height scan; the script now builds a terrain generator when the task is flat), 8 robots, goal (30,10), vx 0.5, 300 s limit. Route A: straight line to the goal. Route B: `mesh_route.py --goal=30,10 --steep 0.15` waypoints. Same seed (the sim default). One run each, so 8 robots per route (8 robots are 8 starts of the same world copy, not 8 independent worlds).
Pass (planner helps): route B finishes at least 2 more of 8 than route A, or route A finishes fewer than 6 of 8. Uninformative: A finishes 8 of 8 (no failure for the planner to fix). A "finish" = robot reaches the goal without falling.

## Third attempt: 1.2M training steps, two seeds (rule written 2026-12-23 BEFORE the runs)
Change vs trot13/trot14: only the step count, 1,200,000 instead of 600,000 (`--force-trot --init hold_seed12`). Seeds 15 and 16, tags `walk_reach_trot15_1m` and `walk_reach_trot16_1m`, one run each. Eval identical to v3 (`compose_walk_reach.py --force-trot`, seeds 700-729, vx 0.4, no pushes, 30 episodes). Each run is judged on the same four v3 conditions (falls <=3, still <=2, mean final reach <=0.10 m, walking speed >=0.24 m/s).
Reading: both pass -> "longer training reproduces a pass on 2 of 2 seeds" (4 runs overall: 3 of 4 with only the 1.2M ones guaranteed under the rule). One passes -> spread again, no claim. Neither -> longer training does not help. No retune on seeds 700-729. The step count was chosen after seeing trot13 (pass) and trot14 (fail), so this is a follow-up and not a blind test.

### Third-attempt verdict (2026-12-23): walk_reach_trot15_1m, `--force-trot`, 1.2M steps, seeds 700-729, 30 episodes, one run
falls 0 (<=3 pass); stood still 1 (<=2 pass); mean final reach 0.045 m (<=0.10 pass); walking speed 0.38 (>=0.24 pass). **PASS**. Log `training/logs/walk_reach/v4_walk_reach_trot15_1m.log`.

### Mesh planner blind-policy test (2026-12-23): NOT RUN, no result
All 6 Isaac attempts (3 per route) failed at startup, within 10 to 20 s, with `[omni.physx.tensors.plugin] CUDA error: unknown error`, with 5.7 to 9.6 GB RAM free and the GPU idle. This is an Isaac/GPU environment problem, not a result for the planner: nothing here says whether the mesh route helps. Logs `training/logs/rocks_blind/`. Next: check the driver (`nvidia-smi`, a reboot) and rerun with the same rule.

### Third-attempt verdict (2026-12-23): walk_reach_trot16_1m, `--force-trot`, 1.2M steps, seeds 700-729, 30 episodes, one run
falls 0 (<=3 pass); stood still 1 (<=2 pass); mean final reach 0.240 m (<=0.10 FAIL); walking speed 0.46 (>=0.24 pass). **FAIL**. Log `training/logs/walk_reach/v4_walk_reach_trot16_1m.log`.

## Why the mean final reach differs between seeds (offline read of the four eval logs, 2026-12-23; no new run)
Source: per-episode lines in `training/logs/walk_reach/v3_walk_reach_trot13/14.log` and `v4_..._trot15_1m/16_1m.log` (same seeds 700-729, forced trot). Descriptive only, one run per policy.
- The final reach error is two-valued, not a smooth spread. In every run the episodes that reached have a final error of 0.03 to 0.06 m on average (worst 0.065 to 0.088 m); the others end at 0.56 to 0.60 m on average. Count of such misses (> 0.3 m): trot13 4, trot14 5, trot15_1m 1, trot16_1m 10 of 30.
- So the mean of 0.045 to 0.240 m between seeds is almost only the miss count (the miss size is about the same). Most misses are not falls (only 3 of the 20 misses in trot14 were falls).
- The misses are not the same episodes across seeds: correlation of final error by episode between runs is -0.12 to 0.42 (trot13 vs trot14 0.42, others near 0), so it is not a few hard target seeds that all policies fail. Within a run, final error does not track walking speed consistently (corr -0.67 in trot14, -0.01 to -0.23 elsewhere).
- Not verified: what makes a given episode a miss (target position, arm posture or a gait phase at the end), because the logs do not store the target or the arm pose per episode. Needs a re-run that logs those; not done (no sim allowed now). Four policies, one run each, so no claim about training seed vs step count.

## Go2-W turn-limited retrain (rule written 2026-12-23 BEFORE any run)
Hypothesis (from runs d/e/f, not yet tested): falls come from hard turns tipping the body. Baselines from the trainer's own eval (seeds 1000-1029, 30 goals, goal within 0.25 m, `docs/overnight_logs/go2w_{d,e}.log`, `training/logs/overnight_20261221/go2w_f.log`): d 29/30 reached, 1 fall; e 25/30, 4 falls; f 28/30, 2 falls. Median 28/30; pooled 82/90 reached, 7/90 falls (7.8%). Current turn scale is 0.35 (`go2w_goal_env.py`, `w = 0.35 * a[1]`); no tilt term in the reward (fall = up < 0.6 or z < 0.15).

Change (one at a time, choose A first; B only if A fails and a new rule is written): A = turn scale 0.35 -> 0.20, nothing else. B = tilt penalty `-2.0 * max(0, 0.9 - up)` per step, turn scale unchanged. Same recipe otherwise (`run_tag.sh TAG 600000 SEED`, 600k steps, ent_coef 0.01, smoothing 0.5). Training seeds 3, 4, 5 (same as d, e, f), one run each, tags g, h, i. Eval: the trainer's 30-goal eval, seeds 1000-1029, goal within 0.25 m, flat floor, legs fixed, no pushes. Eval seeds are never used to tune.

Pass (all must hold):
1. Median reached over the 3 seeds >= 28/30 (not worse than the baseline median).
2. No seed below 26/30 (baseline worst is e's 25/30, so the worst case must improve).
3. Total falls over the 3 seeds <= 3 of 90 (baseline 7 of 90, i.e. at least a 55% cut) and no seed with more than 2 falls.
Fail: any condition missed. Also fail if the median reached drops below 28 even with fewer falls (the policy bought safety by not arriving). A lower turn scale that makes goals slower than 600 steps counts as "not reached"; report timeouts (30 - reached - falls) per seed so this is visible. Baseline timeouts: d 0, e 1, f 0. Fail means record and stop, no retune on seeds 1000-1029, no extra seeds to rescue a fail.

Original touch, fall by turn rate: at every eval fall, log the turn command magnitude |0.35 * a[1]| (smoothed action, scaled), the body yaw rate `qvel[5]` and `up` over the last 10 control steps before the fall, and goal bearing at episode start. Bin each fall as "hard turn" if mean |yaw rate| over those 10 steps exceeds 1.0 rad/s, else "straight". The baselines did not log this, so the baseline split is obtained by re-evaluating the saved models `go2w_goal_{d,e,f}.zip` with the same logging (eval only, no training). Reading: if >= 5 of the 7 baseline falls are "hard turn", the turn hypothesis is supported; if < 4 of 7, it is not, and the retrain is then judged only on conditions 1-3 with no claim about the cause. In the retrain, report how many falls are "hard turn" and how many episodes started with |bearing| > 2.0 rad (turn-in-place starts), because a lower turn scale should hurt exactly those.

### What the misses of walk_reach_trot16_1m have in common (2026-12-23, one rerun with per-episode logging, descriptive)
Rerun of the same eval with `compose_walk_reach.py --log-csv` (env vars GO2_TROT_PRIOR/WIDE_CMD/REACH_DELTA set): reproduces the verdict exactly (0 falls, speed 0.45, final 0.240), so the logging changed nothing. Data `training/logs/miss_diag/trot16_1m.csv`. A first launch without the env vars walked at 0.02 m/s and was discarded (kept as `INVALID_noenv_*`).
10 misses (final > 0.3 m) of 30. Targets of 9 of the 10 misses lie at |y| > 0.23 m and x < 0.34 m, i.e. close to the side of the body (9 of the 13 targets in that region missed; 16 of the other 17 reached). All 10 misses ended with the lower-arm joint at 0.49 to 1.36 rad, near the stow pose (1.4 rad); in the 20 reaches it spans -1.18 to 1.56 rad and only 5 of 20 are above 0.4. Base pitch, roll and walking speed do not separate them (pitch 0.07 to 0.22 rad, speed 0.40 vs 0.47 m/s).
Reading: the misses are mostly "arm stays near stow for a side target close to the body". That fits a reach policy gap for near-lateral targets, not a walking problem. One policy, one run, 30 episodes, no test of a fix; the same check was not run on trot13/14/15.

## Fix test for the near-lateral reach misses (rule written 2026-12-23 BEFORE any training or eval for it)
Background: in the trot16_1m eval 9 of 10 misses were close side targets (|y| > 0.23 m, x < 0.34 m, reach-target frame) with the arm left near stow; that region was about 43% of the 30 targets (13 of 30), so it is not rare. The region was found on seeds 700-729, so those seeds cannot judge a fix.
Change (one thing): reach training samples the target from that region on 70% of resets (env switch to be added, default off, so existing results do not change); everything else as the trot15_1m recipe (`--force-trot --init hold_seed12`, 1,200,000 steps). Training seeds 17, 18, 19, one run each, tags `walk_reach_lat17_1m` .. `lat19_1m`.
Held-out eval: `compose_walk_reach.py --force-trot`, seeds 900-929 (not used so far), vx 0.4, no pushes, 30 episodes, 1000 steps, with `--log-csv`. Baseline on the same seeds: trot15_1m and trot16_1m re-evaluated (the old 1.2M runs), to see how much of a miss rate is just the new seeds.
Pass (fix works): at least 2 of the 3 new seeds pass the four v3 conditions (falls <= 3, stood still <= 2, mean final reach <= 0.10 m, speed >= 0.24 m/s) AND the mean number of misses (> 0.3 m) over the 3 new runs is lower than the mean over the 2 baseline runs by at least 3 episodes AND in-region reach rate (final <= 0.10 m for targets with |y| > 0.23, x < 0.34) is at least 80% in the pooled 3 runs.
Not a pass: 1 of 3 seeds passing, or a miss drop under 3 episodes -> no claim. Falls above 3 in any run are reported, and that run counts as a fail.
No retune on seeds 900-929. If the fix passes, the claim is limited to "near-lateral reach misses fall with targeted sampling on held-out seeds 900-929, 3 seeds", not that reach while walking is solved. Needs sim and training: wait for memory above 2.5 GB, one job at a time.
Switch added 2026-12-23 (before any fix training): `GO2_REACH_LATERAL_FRAC` in `training/envs/go2_mujoco_env.py`, default 0 (sampling unchanged). Check over 60 resets, no policy: 14 of 60 targets in the region with it off (23%; the 13 of 30 in the trot16_1m eval was a small-sample high), 47 of 60 (78%) with 0.7, 0 fallbacks in both. The rule above stands as written; the baseline region share is 23 to 43%, not fixed.

### Isaac CUDA failure diagnosed (2026-12-24)
Not an Isaac problem: plain PyTorch also fails (`torch.cuda.is_available()` False, "CUDA unknown error") although `nvidia-smi` works and `/dev/nvidia*` and the nvidia/nvidia_uvm modules are present. This pattern usually follows suspend/resume or a driver state change; the usual fix is a reboot or reloading `nvidia_uvm` as root. I did not try root commands. The blind-policy mesh test stays NOT RUN until CUDA works; the rule above is unchanged. GPU-dependent jobs (Isaac) are blocked; the MuJoCo and Gazebo jobs (CPU) are not affected.

## Backup if the lateral fix fails (written 2026-12-24, before any lat17-19 eval)
Body pitch / base height reward term: DROPPED. `LegsFromWalker` overwrites all 12 leg actions with the frozen walker, so the reach policy controls only the arm and has no real way to change body pitch or height. In the trot16_1m eval, pitch did not separate misses from reaches either.

Instead, a diagnostic first (eval only, no training): `compose_walk_reach.py --tag walk_reach_trot16_1m --force-trot --vx 0.4 --episodes 30 --seed-base 700 --arm-zero --log-csv` (arm residual 0, so the arm follows the IK baseline alone), same env vars as the miss rerun. Seeds 700-729 only; 900-929 stay reserved for the fix test. First check that the targets equal those in `training/logs/miss_diag/trot16_1m.csv`; if not, the comparison is invalid.
Reading, over the 10 episodes trot16_1m missed: >= 7 also miss (> 0.3 m) with zero residual -> the IK pose or the path to it is the likely cause, next candidate is `GO2_REACH_PATH_CHECK` / a different IK pose (new rule). <= 3 also miss -> the learned residual is pulling the arm away, stay with training-side fixes. 4 to 6 -> no conclusion.
