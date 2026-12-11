"""Mirror gap: how far a legs-only walker is from left/right symmetric, measured offline.

Rolls the policy on flat ground, and at every step compares pi(obs) with
mirror_action(pi(mirror_obs(obs))). Gap = mean |difference| over the 12 joint
actions, also relative to the mean |action|. Mirroring is done in RAW observation
space (VecNormalize stats are not mirror symmetric): unnormalize, mirror, renormalize.
Project-specific: this is the number the push map's 270 vs 90 deg fall gap should
follow, so it can rank candidate retrains before spending push-map time on them.

  GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 /usr/bin/python3 training/mirror_gap.py --models M [M ...]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO  # noqa: E402
import eval_checkpoints as ec  # noqa: E402
import mirror_symmetry as ms  # noqa: E402

HIP, THIGH, CALF = slice(0, 4), slice(4, 8), slice(8, 12)   # actuator order


def mirror_vec_obs(obs, frame_dim):
    if isinstance(obs, dict):
        out = dict(obs)
        out["policy"] = ms.mirror_stacked_obs(obs["policy"], frame_dim)
        if "critic" in obs:
            n = obs["policy"].shape[-1]
            c = obs["critic"].copy()
            c[..., :n] = out["policy"]
            c[..., n:] = ms.mirror_privileged_lin_vel(c[..., n:])
            out["critic"] = c
        return out
    return ms.mirror_stacked_obs(obs, frame_dim)


def policy_dim(env):
    sp = env.observation_space
    return sp.spaces["policy"].shape[0] if hasattr(sp, "spaces") else sp.shape[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--cmd", type=float, default=0.3)
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=9000)
    a = ap.parse_args()
    for mp in a.models:
        vn = ec._find_vecnorm(mp)
        env = model = layout = None
        for lay in ec.LAYOUTS:
            if not lay[2]:
                continue                     # arm observation is not covered by the mirror map
            try:
                env, _core = ec._build("flat", a.cmd, lay, vn)
                model = PPO.load(mp, env=env)
                layout = lay
                break
            except (AssertionError, ValueError):
                env = None
        label = os.path.relpath(mp)
        if env is None:
            print(f"{label}: no legs-only layout matches")
            continue
        hist = layout[1]
        frame = policy_dim(env) // hist
        diffs, acts, ctrl = [], [], []
        rng = np.random.default_rng(0)
        for ep in range(a.episodes):
            env.seed(a.seed + ep)
            obs = env.reset()
            for _ in range(a.max_steps):
                act, _ = model.predict(obs, deterministic=True)
                raw = env.unnormalize_obs(obs) if hasattr(env, "unnormalize_obs") else obs
                mobs = mirror_vec_obs(raw, frame)
                mobs = env.normalize_obs(mobs) if hasattr(env, "normalize_obs") else mobs
                mact, _ = model.predict(mobs, deterministic=True)
                diffs.append(np.abs(act[0] - ms.mirror_action(mact[0])))
                acts.append(np.abs(act[0]))
                # control: same policy on the obs plus small noise (0.05 sigma in normalized units),
                # so the mirror gap can be read against how sensitive the policy is to a tiny change
                nobs = ({k: v + rng.normal(0, 0.05, v.shape).astype(v.dtype) for k, v in obs.items()}
                        if isinstance(obs, dict) else obs + rng.normal(0, 0.05, obs.shape).astype(obs.dtype))
                nact, _ = model.predict(nobs, deterministic=True)
                ctrl.append(np.abs(act[0] - nact[0]))
                obs, _, done, _ = env.step(act)
                if done[0]:
                    break
        d, m = np.mean(diffs, axis=0), np.mean(acts, axis=0)
        print(f"{label} layout={layout} frame={frame} steps={len(diffs)}")
        print(f"  control (obs + 0.05 sigma noise) {np.mean(ctrl):.4f}")
        print(f"  mirror gap {d.mean():.4f}  relative {d.mean() / max(m.mean(), 1e-9):.3f}"
              f"  | hip {d[HIP].mean():.4f} thigh {d[THIGH].mean():.4f} calf {d[CALF].mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
