# Roadmap

Simulation only. Every row says what is measured and what is not. Numbers live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and `docs/data/`.

## Where things stand

| Area | Status | Evidence |
|---|---|---|
| Quad-SDK NMPC, flat ground, Gazebo | 13/13 reached, 0 falls under the ground-relative rule | Small sample; the 20-run replication has one flagged, unconfirmed run (BENCHMARKS.md) |
| MuJoCo walker (PPO, trot prior) | Walks forward, 0% falls on flat ground; also walks 5 m in Gazebo with sideways drift | BENCHMARKS.md; few trials. The stowed gripper drags on the floor (`GO2_ARM_CLEAR=1` lifts it, not trained with yet) |
| Stair climbing, MuJoCo | 26/30 at 5 cm with a height scan | `docs/data/climber_eval_5cm_30ep.csv`; 10 cm unproven |
| Terrain worlds, Gazebo (steps, gaps, rough) | Mostly does not reach the goal | NMPC solve failures (Ipopt -13), cause unknown |
| Slippery ground, MuJoCo | `lat2`: 0 falls in 30 episodes at every friction 0.2-1.5x; speed 59% of normal at 0.2x, 88% at 0.3x. robust4 nearly stalls at 0.5x and below | `docs/data/friction_sweep.csv`; MuJoCo only, flat ground, cmd 0.3 m/s |
| Arm and gripper | Reach reward has never trained | CHANGELOG |
| Push recovery, MuJoCo | `lat2` 0 falls in 384 single pushes on flat ground; 4/12 to the right on rough. `robust6` 1/384 and keeps more speed with 2 steps of latency, but misses two written rules | `docs/data/robust3_pass_rule.md`; `lat2` stays default |
| Hardware | None | Everything here is simulation |

## Biggest gaps

1. MuJoCo to Gazebo gap. The walker trains in MuJoCo, the stack runs in Gazebo, and gains differ (300/30 vs 20/0.5). The Gazebo stand is unstable.
2. NMPC on terrain. Flat ground works; terrain gives hundreds of solve failures per trial and the driver follows a stale plan.
3. Evidence discipline. Load, fall rules and friction scaling each changed a published number once. Every README figure should point to a file.

## Phases

1. **Trust what exists.** NMPC slack logging run (does `NMPC_SLACK` show a difference between ok and failed solves), flight recorder on a real fall (at least 9.5 s of pre-fall data), recovery eval (50 seeds), `gap_80cm` planner check at load below 8, a script that checks README numbers against `docs/data`. Done when each README number has a file.
2. **Find the NMPC terrain failure.** Use slack and flight-recorder data to see whether failures follow NaN, large slack or a stale plan. Then retune the slack weights or fix the foothold planner. Done when a trial crosses `step_10cm` or `gap_40cm`.
3. **Close the sim-to-sim gap.** Command the same stand in MuJoCo and Gazebo and measure base-height RMS (or time to collapse). Then match gains or retrain with Gazebo-matched dynamics. Done when the MuJoCo walker holds a stand and walks at 0.3 m/s in Gazebo.
4. **Robustness.** Friction-randomised and mixed-terrain training. Done when the walker stays upright across friction 0.3-1.5 on flat, rough and stairs, with the pass rule written before the run.
5. **New capability.** 10 cm stairs, the arm reach reward (fix the reward before training again), CHAMP as a third baseline (needs a ground-truth pose source and a `/cmd_vel` drive).

## Rules

- Write the pass rule before the run.
- Trials at load 8 or more are not controller evidence.
- Report the number, trial count, method, load tag and file.
