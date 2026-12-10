#!/usr/bin/env python3
"""Fall-recovery success over N random fallen poses, headless, for a trained policy and a zero-action baseline.

    python3 scripts/eval_recovery_success.py --model training/logs/recovery/best_model.zip --episodes 50

Per episode: success = the env's is_success (upright for 50 consecutive control steps, about 1 s), seen_upright = upright at
any step, steps to the first upright step. Seeds 0..N-1 give the same fallen poses to the policy and the baseline. One
row per episode is written to --csv with the 1-minute load average at start and end (a run at load >= 8 is tagged).
"""
import argparse
import csv
import os
import sys

sys.modules.setdefault("triton", None)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
import numpy as np  # noqa: E402

from envs.go2_mujoco_recovery_env import Go2MujocoRecoveryEnv  # noqa: E402
from envs.obs_history import ObsHistoryWrapper  # noqa: E402


def run(env, act, seed, max_steps):
    obs, _ = env.reset(seed=seed)
    first = None
    ok = seen = False
    for k in range(max_steps):
        obs, _, term, trunc, info = env.step(act(obs))
        if info.get("upright", False):
            seen = True
            first = k if first is None else first
        ok = ok or bool(info.get("is_success", False))
        if term or trunc:
            break
    return ok, seen, first, k + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vecnorm")
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--obs-history", type=int, default=1)
    ap.add_argument("--csv", default=os.path.join(ROOT, "docs/data/recovery_eval.csv"))
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    def mk():
        e = Go2MujocoRecoveryEnv(randomize_domain=False, test_mode=True)
        return ObsHistoryWrapper(e, history_len=a.obs_history) if a.obs_history > 1 else e

    env = mk()
    vn_path = a.vecnorm or os.path.join(os.path.dirname(a.model), "vecnorm_final.pkl")
    if os.path.exists(vn_path):
        vn = VecNormalize.load(vn_path, DummyVecEnv([mk]))
        vn.training = False
        vn.norm_reward = False
        norm = lambda o: vn.normalize_obs(o.reshape(1, -1))[0]  # noqa: E731
    else:
        print(f"no vecnorm at {vn_path}: using raw observations", file=sys.stderr)
        norm = lambda o: o  # noqa: E731
    model = PPO.load(a.model, device="cpu")
    zero = np.zeros(env.action_space.shape, dtype=np.float32)
    arms = {"policy": lambda o: model.predict(norm(o), deterministic=True)[0], "zero_action": lambda o: zero}
    load0 = os.getloadavg()[0]
    rows = []
    for name, act in arms.items():
        for s in range(a.episodes):
            ok, seen, first, n = run(env, act, s, a.max_steps)
            rows.append(dict(arm=name, seed=s, success=int(ok), seen_upright=int(seen),
                             steps_to_upright="" if first is None else first, steps=n))
    load1 = os.getloadavg()[0]
    tag = "[LOAD>8]" if max(load0, load1) >= 8 else ""
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ["load_start", "load_end", "tag", "model"])
        w.writeheader()
        for r in rows:
            w.writerow(dict(r, load_start=round(load0, 2), load_end=round(load1, 2), tag=tag, model=os.path.basename(a.model)))
    for name in arms:
        r = [x for x in rows if x["arm"] == name]
        print(f"{name}: sustained-upright success {sum(x['success'] for x in r)}/{len(r)}, "
              f"ever upright {sum(x['seen_upright'] for x in r)}/{len(r)}  (load {load0:.1f}->{load1:.1f} {tag})")


if __name__ == "__main__":
    main()
