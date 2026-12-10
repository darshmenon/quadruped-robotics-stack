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
