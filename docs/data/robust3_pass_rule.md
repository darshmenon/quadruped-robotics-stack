# robust3 pass rule (written 2026-12-08, before any robust3 evaluation)

Models: lat2 (current default, reference), robust1, robust3. `training/eval_robustness.py`, flat ground, cmd 0.3 m/s,
30 episodes per cell, seeds 4000-4029 (not used before). Cells: none; gyro 2.5x; latency 1, 2 steps; floor friction
0.3x, 0.5x, 1.5x; base mass 0.85x, 1.15x, 1.3x; push 0.3, 0.6 m/s every 2 s.

Primary mode: GO2_WIDE_CMD=1 (the gait prior all three were trained with). Secondary: GO2_WIDE_CMD=0 (what the earlier
sweeps used); reported, not part of the verdict. GO2_TROT_PRIOR=1 in both.

robust3 PASSES only if all hold in the primary mode:
1. every cell: falls <= lat2 falls + 2;
2. all cells together: falls <= lat2 total + 5;
3. every cell: mean speed >= 75% of robust3's own unperturbed speed;
4. unperturbed speed within 0.195 to 0.405 m/s (35% of the 0.3 command).

Note: robust3 was trained with --no-push, so its push cells test a disturbance it never saw.

## Verdict (2026-12-08): robust3 FAILS
Falls out of 30 / speed vs own unperturbed. GO2_WIDE_CMD 0 and 1 gave identical results: at cmd 0.3 = PRIOR_FULL_SPEED
the two gait priors coincide, so the earlier sweeps at cmd 0.3 are not affected by that setting.

| | lat2 | robust1 | robust3 |
|---|---|---|---|
| unperturbed speed (m/s) | 0.41 | 0.43 | 0.49 |
| latency 2 steps | 38% | 86% | 87% |
| friction 0.3x | 89% | 97% | 74% |
| mass 1.3x | 72% | 65% | 74% |
| falls at push 0.6 m/s | 1 | 5 | 4 |

All other cells: 0 falls for all three. Rule 1 fails (push 0.6: 4 > 1 + 2), rule 2 holds (4 <= 6), rule 3 fails
(friction 0.3x and mass 1.3x), rule 4 fails (0.49 m/s). lat2 would not pass rule 3 either.

## robust4 (rule written 2026-12-08, before training)
robust3 resumed 1.5M steps with pushes ON (same randomisation, curriculum 0.85). Same four rules and cells as above,
fresh seeds 5000-5029, lat2 as reference.

## Verdict (2026-12-08): robust4 FAILS all four rules
Seeds 5000-5029, speed vs own unperturbed in brackets, falls out of 30.

| | lat2 | robust4 |
|---|---|---|
| unperturbed speed (m/s) | 0.40 | 0.53 |
| latency 2 steps | 0.15 (38%) | 0.33 (62%) |
| friction 0.3x / 0.5x | 94% / 120% | 11% / 24% |
| mass 1.3x | 75% | 6% |
| falls at push 0.6 m/s | 0 | 28 |

robust4 is clearly worse than robust3 despite training with pushes on. Weights are finite and normal. Both runs that
trained with strong pushes near curriculum 0.85 (robust2, robust4) ended with negative training reward and more falls;
the cause is not established. lat2 stays the default walker.

## Push-direction pass rule (written 2026-12-10, before any retrain)

From `docs/data/push_timing.csv` (0.6 m/s, one push, 8 directions, seeds 6000-6011, warmups 75, 100, 150, 300).
Not a reason to retrain yet. lat2 stays the default.

What the file shows:
- Speed at the push does not explain it. robust4's forward speed just before the push is about 0.50 m/s for falls and for survivals, and it does not rise at the later warmups. lat2 stays near 0.43 m/s and does not fall (0/384).
- Gait phase does not explain it. Fall rate by phase quarter is about 6-12%.
- Direction does. 270 deg (to the robot's right) is 20/48 across the four warmups, about 4-6 of 12 at every warmup. 45 through 225 deg are 0/48. Survivors of a 270 deg push still lose the gait: mean progress reward 0.65 and stall -0.18, against 0.92 and about 0 for a 90 deg (left) push.
- The rise from 5/96 at warmup 75 to 13/96 at warmup 300 is not more rightward falls. It is extra falls at 0 deg (1, then 5) and 315 deg (0, then 3).

A later candidate PASSES only if all hold on this same protocol (flat, cmd 0.3, `GO2_TROT_PRIOR=1`, `GO2_WIDE_CMD=1`):
1. 270 deg: at most 2 falls in each warmup's 12 seeds (lat2 has 0; 2 is the same margin as rule 1 above);
2. 0 deg and 315 deg: the warmup-300 cell has no more falls than the warmup-75 cell;
3. every other direction and warmup: falls <= lat2's falls in that cell + 2.

## Diagnosis from per-term rewards (2026-12-11, from push_timing.csv, no new runs)

Mean per-step terms, pushed episodes, 270 deg vs all other directions:
- robust4: r_lin 0.47 vs 0.69, r_orient -0.109 vs -0.036, r_stall -0.105 vs -0.040, r_gait_contact 0.31 vs 0.57, r_gait_symmetry 0.08 vs 0.11.
- lat2: every term within noise between 270 deg and the rest (r_lin 0.93 vs 0.90, r_gait_contact 0.62 vs 0.64).
- Reading: after a rightward push robust4 loses the gait pattern (contact reward halves) and rolls (orientation penalty triples) before it falls. The failing term is gait contact/roll, not speed or stall.
- Training pushes are uniform in a world-frame square (`_maybe_push`, `go2_mujoco_env.py`), so the training data has no rightward bias. The left/right gap (0/12 at 90 deg vs 6/12 at 270 deg) is therefore learned asymmetry in the policy, not a data gap.
- The training cap at curriculum 0.85 is 0.55*(0.35+0.65*0.85) = 0.50 m/s per axis; the eval push is 0.6 m/s, above the cap. lat2 survives it anyway.
- Candidate fix to try only after the pass rule above: left-right mirror augmentation or a mirror-consistency loss on pushed states (literature: data augmentation works best, naive augmentation can destabilise on-policy updates; arXiv 2403.04359, 2403.17320). Not run.

## robust5 verdict (2026-12-12): FAILS rule 3 (rule written 2026-12-10, before the run)
robust5 = lat2 resumed 600k steps, 4 envs, seed 8, pushes 0.9 m/s cap in the ROBOT frame (`GO2_PUSH_MODE=robot`), 35% of pushes aimed at 270 deg (+-22.5 deg), curriculum 0.85, robust4's other randomization. Same protocol as `push_timing.csv`: flat, cmd 0.3, `GO2_TROT_PRIOR=1`, `GO2_WIDE_CMD=1`, 0.6 m/s single push, seeds 6000-6011, push jitter 50 steps. Data: `docs/overnight_logs/robust5_20261212/push_w*.csv`. (A first pass with `--jitter 1` gave 12 near identical episodes per cell and was discarded.) Falls out of 12:

| direction | w75 | w100 | w150 | w300 |
|---|---|---|---|---|
| 0 | 4 | 6 | 1 | 0 |
| 45 | 2 | 4 | 4 | 2 |
| 90 | 0 | 0 | 1 | 10 |
| 135 | 0 | 0 | 0 | 3 |
| 180 to 315 | 0 | 0 | 0 | 0 |

- Rule 1 (270 deg at most 2 per warmup): PASS, 0 falls in every warmup (robust4: 4 to 6).
- Rule 2 (0 and 315 deg: w300 no more than w75): PASS (0 vs 4, 0 vs 0).
- Rule 3 (every other direction and warmup at most lat2 + 2 = 2): FAIL. 0 deg 4 and 6, 45 deg 4 and 4, 90 deg 10 at w300, 135 deg 3.
- Total 37 falls of 384 (lat2: 0 of 384, robust4: 34 of 384 on the same grid).
- Reading: aiming 35% of pushes at 270 deg fixed 270 deg and moved the weakness to the left and front (90 deg at the late warmup falls 10 of 12). The directional weakness follows the training push distribution, so a focus fraction is a trade, not a fix. Training reward stayed negative (-125 to -660), as in robust2 and robust4.
- Next untried: uniform robot-frame pushes with no focus (`GO2_PUSH_FOCUS_FRAC=0`) and a 0.7 m/s cap; rough ground and friction checks only if the flat rule passes. lat2 stays the default.

## robust6 verdict (2026-12-12): narrow FAIL on the written rules, much better than lat2 on several cells
robust6 = lat2 resumed 600k steps, 4 envs, seed 9, uniform robot-frame pushes (`GO2_PUSH_MODE=robot`, focus 0), cap 0.7 m/s, curriculum 0.85, robust4's other randomization.
Data: `docs/data/robust6_push_timing.csv` (push protocol), `docs/data/robust6_robustness.csv` (30 episodes per cell, seeds 4000-4029, `GO2_WIDE_CMD=1`, lat2 in the same run).

Push direction rule: 1 fall in 384 (robust5: 37, robust4: 34, lat2: 0). Rule 1 PASS (0 falls at 270 deg), rule 3 PASS, rule 2 FAILS by one fall (0 deg has 0 at warmup 75 and 1 at warmup 300).

robust3 rule cells: falls equal lat2 in every cell (both 1 in total, at push 0.6), so rules 1 and 2 PASS. Rule 3 FAILS in one cell (friction 1.5x: 73% of its own unperturbed speed, lat2 76%). Rule 4 FAILS: unperturbed speed 0.46 m/s, above the 0.405 limit (lat2 0.41, also just above).

Speed kept, robust6 vs lat2 (own unperturbed = 100%): latency 2 steps 89% vs 38%, mass 1.3x 84% vs 72%, friction 0.3x 101% vs 89%.

Not promoted: the rules were written before the run and it misses two of them by small margins. lat2 stays default. Promoting it is a user decision (the latency gain is large). It has not been tried on rough ground or in Gazebo.

## armclear1 verdict (2026-12-13): FAILS, far worse; the folded arm alone is harmless
armclear1 = robust6's settings (seed 9, lat2 resumed 600k) plus `GO2_ARM_CLEAR=1` (folded upper arm, finger to finger contacts not penalised).
Push protocol as above: 86 falls in 384 (0 deg 9 to 12 of 12, 45 deg 7 to 10, 315 deg up to 4, 0 elsewhere); speed before the push 0.57 m/s for a 0.3 command.
Control: `lat2` unchanged with `GO2_ARM_CLEAR=1` (only the arm pose changes what it does): 0 falls in 384, 0.49 m/s before the push.
Reading: the folded arm does not hurt lat2; the weakness came from retraining with the changed reward and pose. Likely (not proven, one seed): without the large collision penalty the walker learned to go faster and falls under forward pushes. Retrain only with a speed term checked first. lat2 stays default.

## armclear2 and armclear3 pass rule (written 2026-12-13, before either run)
Both resume lat2 for 600k steps with robust6's settings and the folded arm (`GO2_ARM_CLEAR=1`). armclear2 keeps the old finger penalty (`GO2_ARM_KEEP_FINGER_PENALTY=1`, seed 9): pose changes, reward does not. armclear3 is armclear1's exact setup with seed 10: does the failure repeat?
A run PASSES only if, on the push protocol (flat, cmd 0.3, 0.6 m/s, seeds 6000-6011, warmups 75/100/150/300, jitter 50): at most 2 falls in every direction and warmup cell (lat2 with the folded arm has 0), and mean speed before the push is at most 0.50 m/s (lat2 folded arm 0.49).

## armclear2 and armclear3 verdicts (2026-12-13)
- armclear2 (folded arm, old finger penalty, seed 9): passes its single push rule (0 of 384, 0.39 m/s before the push). armclear3 (no finger penalty, seed 10): 7 of 384, FAIL (45 deg); armclear1 (same setup, seed 9) had 86.
- Wider checks on armclear2, lat2 run alongside with the same folded arm (`docs/data/armclear2_robustness.csv`, 30 episodes per cell): repeated 0.6 m/s pushes every 2 s, armclear2 falls 27 of 30, lat2 3 of 30. All other cells 0 falls for both. Unperturbed speed 0.52 m/s for a 0.3 command (lat2 0.44). Rough single push (level 0.5): armclear2 8 of 96, lat2 5 of 96.
- Verdict: armclear2 is NOT usable. The single push rule was too narrow: it did not test repeated pushes, and its speed measure (at the push) read 0.39 while the episode mean is 0.52. Any later rule must include the repeated push cell and the episode mean speed.
- lat2 stays default. lat2 with the folded arm: 3 of 30 under repeated pushes (1 of 30 with the old arm pose).

## robust7 pass rule (written 2026-12-17, before training)
Aim: fewer Gazebo falls. Evidence so far: lat2 fell 8 of 10 and robust6 3 of 3 on the 4 m square in Gazebo (`docs/data/gazebo_square_walks.txt`) although both do well in MuJoCo, and gain randomisation (kp up to 15x) is already in lat2. So the MuJoCo knobs tried before did not move the Gazebo result. One new lever: Gazebo timing is loose under load, so latency goes up to 4 steps and is redrawn every episode (`GO2_LAT_MAX=4 GO2_LAT_RESAMPLE=1`; lat2 and robust6 saw 0 to 2 steps).
robust7 = robust6's recipe (lat2 resumed 600k steps, 4 envs, seed 9, uniform robot-frame pushes, cap 0.7 m/s, curriculum 0.85) plus that one change.
It PASSES only if both parts hold:
A. MuJoCo, no regression: the robust3 rule cells (seeds 7000-7029, `GO2_WIDE_CMD=1`, lat2 as reference): falls per cell <= lat2 + 2, total <= lat2 + 5; and the push protocol (seeds 6000-6011, 4 warmups): at most 2 falls in every cell.
B. Gazebo: 6 runs on the flat 4 m square (`--scale-prior`, waypoints "4,0 4,4 0,4 0,0", launch gains as the recorder): at most 2 fall, and at least 3 reach the first waypoint. The baseline to beat is lat2: 8 of 10 fell, robust6: 3 of 3.
Part A is not enough on its own: robust6 passed most of A and still fell in Gazebo. If B fails, retraining in MuJoCo with these knobs is ruled out and the next step is a Gazebo-side diagnosis (command ladder + `scripts/sim_parity_check.py`).

## robust7 verdict (2026-12-18): FAILS part A and part B on the written rules, but Gazebo moved
robust7 = lat2 resumed 600k steps, 4 envs, seed 9, robust6's settings plus `GO2_LAT_MAX=4 GO2_LAT_RESAMPLE=1`. Launcher `training/logs/run_logs/run_r7.sh`; eval script `eval_r7.sh`; outputs `robust7_eval.txt`, `robust7_push_w*.csv`, `training/logs/gz_r7/`.
Part A, MuJoCo (30 episodes per cell, seeds 7000-7029, flat, cmd 0.3, `GO2_WIDE_CMD=1`, lat2 run alongside):
- Cells: 0 falls in every cell for both models, except push 0.6 m/s every 2 s: robust7 3 of 30, lat2 0. Rule 1 FAILS (3 > 0 + 2); rule 2 holds (3 <= 0 + 5).
- Rule 3 FAILS in two cells: latency 2 steps keeps 64% of its own speed (lat2 39%), friction 1.5x 78% passes, mass 1.3x 86% passes, friction 0.3x 85% passes; so only latency 2 fails, and lat2 fails it worse.
- Rule 4 FAILS: unperturbed speed 0.44 m/s (limit 0.405; lat2 0.41).
- Push protocol (single 0.6 m/s push, 8 directions, seeds 6000-6011, 4 warmups): 0 falls of 384, same as lat2 (all three rules pass).
Part B, Gazebo (flat 4 m square, `--scale-prior`, waypoints "4,0 4,4 0,4 0,0", launch gains 20/1.0, mu 1.0, 6 runs, start load under 8, load 4 to 10 at the end of runs): 4 of 6 fell, so the rule (at most 2) FAILS. Falls at 56 s, 82 s, 8 s and 92 s; the other two reached all four waypoints (49.7 s and 82.8 s). All 6 reached waypoint 1 (8.6 to 13.7 s). Earlier lat2 runs: 8 of 10 fell, mostly within 8 to 45 s.
Reading: three of the four falls came 56 to 92 s in, after 2 or 3 waypoints, where lat2 usually fell within 8 s, and 2 of 6 finished the square (the earlier 22 valid runs had 2 finishes). But this is 6 runs, not alternated with lat2 on the same load, so it is a hint, not a result. lat2 stays default. Next: alternate lat2 and robust7 in Gazebo on a quiet machine (5 each) before any claim.

### robust7 follow-up (2026-12-18): alternating Gazebo comparison, no benefit shown
10 runs, lat2 and robust7 in turns, same settings, 5 each (raw rows appended to `docs/data/gazebo_square_walks.txt`). Load at start was 7 to 20 (mostly 10 to 16), well above the planned limit of 8, because Gazebo itself and other sessions' jobs add load.
- lat2: 3 of 5 fell (28.7, 68.2, 98.3 s), 2 finished all four waypoints.
- robust7: 4 of 5 fell (26.0, 30.6, 48.5, 43.3 s), 1 finished.
Reading: no difference at this sample size; the earlier "falls come later" hint from the first 6 robust7 runs does not hold up against lat2 run alongside. Also lat2 did better here (2 of 5 finished) than in the earlier 10 runs (8 fell), so Gazebo results move with load and run order; the 18 of 22 figure should be read as a rough rate. Latency randomisation to 4 steps is not the missing lever. MuJoCo retrains with these knobs are ruled out; next is the Gazebo-side diagnosis.
