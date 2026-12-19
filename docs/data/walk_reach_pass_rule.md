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
