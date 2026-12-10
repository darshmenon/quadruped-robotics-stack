"""Push-survival map: which push direction, strength and gait phase knock a Go2 walker over?

eval_robustness.py pushes every 2 s in random directions, which gives one fall count and no cause. Here each episode gets
exactly one push, at a set direction relative to the robot's heading (0 = forward, 90 = left), after a warm-up of random
length so the pushes land across the gait cycle. Strength 0 is the control.

    GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 python3 training/push_map.py \
        --models training/pretrained/go2_walk_lat2/go2_flat_walk.zip --csv /tmp/push_map.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_checkpoints as ec  # noqa: E402  (imports play_policy first: import order segfaults mujoco)
from stable_baselines3 import PPO  # noqa: E402

WARMUP_STEPS = 150   # 3 s at 50 Hz, plus 0..49 more
AFTER_STEPS = 150    # a fall within 3 s of the push counts against it


def load(path, cmd, scene="flat"):
    vecnorm = ec._find_vecnorm(path)
    for layout in ec.LAYOUTS:
        try:
            env, core = ec._build(scene, cmd, layout, vecnorm)
            return env, core, PPO.load(path, env=env)
        except (AssertionError, ValueError):
            pass
    raise SystemExit(f"{path}: no matching obs layout")


def trial(env, model, core, seed, speed, direction_deg, warmup=WARMUP_STEPS, jitter=50):
    env.seed(seed)
    obs = env.reset()
    push_at = warmup + int(np.random.default_rng(seed).integers(jitter))
    row = dict(pushed=0, phase="", pre_vx="", fell=0, fall_after_s="", fall_height="")
    terms = {}
    for n in range(1, push_at + AFTER_STEPS + 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, done, infos = env.step(action)
        if n > push_at:
            for k, v in infos[0]["reward_components"].items():
                terms[k] = terms.get(k, 0.0) + float(v)
        if done[0]:
            row.update(fell=int(not infos[0].get("TimeLimit.truncated", False)),
                       fall_after_s=round((n - push_at) * 0.02, 2),
                       fall_height=round(infos[0]["privileged"]["base_height"], 3))
            break
        if n == push_at:
            yaw = ec._yaw(core)
            heading = yaw + np.radians(direction_deg)
            vx, vy = core.data.qvel[0], core.data.qvel[1]
            row.update(pushed=1, phase=round(float(core._gait_index), 3),
                       pre_vx=round(float(vx * np.cos(yaw) + vy * np.sin(yaw)), 3))
            core.data.qvel[0] += speed * np.cos(heading)
            core.data.qvel[1] += speed * np.sin(heading)
    steps = max(1, min(n - push_at, AFTER_STEPS))
    row.update({f"r_{k}": round(v / steps, 4) for k, v in terms.items()})
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--scene", default="flat", choices=["flat", "stairs", "rough"], help="rough needs GO2_EVAL_TERRAIN_LEVEL (0-1)")
    ap.add_argument("--cmd", type=float, default=0.3)
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.3, 0.45, 0.6])
    ap.add_argument("--directions", type=float, nargs="+", default=[0, 45, 90, 135, 180, 225, 270, 315])
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=WARMUP_STEPS, help="earliest push, in 20 ms steps")
    ap.add_argument("--jitter", type=int, default=50, help="push lands up to this many steps after --warmup")
    ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--csv", required=True)
    a = ap.parse_args()

    rows = []
    for path in a.models:
        env, core, model = load(path, a.cmd, a.scene)
        name = os.path.basename(os.path.dirname(path))
        for speed in a.speeds:
            for direction in a.directions if speed else [0]:
                res = [trial(env, model, core, a.seed + k, speed, direction, a.warmup, a.jitter) for k in range(a.reps)]
                rows += [dict(model=name, speed=speed, direction=direction, seed=a.seed + k, **r) for k, r in enumerate(res)]
                print(f"{name:<16}push {speed:.2f} m/s at {direction:>3.0f} deg: {sum(r['fell'] for r in res):>2}/{a.reps} fell", flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
