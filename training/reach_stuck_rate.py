"""How often does the arm fail to reach the IK baseline pose with ZERO policy action?

Resets N times (different leg start noise per seed), steps 150 control steps (3 s) with action 0
and cmd 0, and reports the final fingertip-to-target distance. Stuck = final distance > 0.3 m.
  /usr/bin/python3 training/reach_stuck_rate.py --resets 100 [--curriculum]
"""
import argparse
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.modules.setdefault("triton", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envs.go2_mujoco_env as g  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resets", type=int, default=100)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--curriculum", action="store_true")
    ap.add_argument("--level", type=float, default=0.5)
    a = ap.parse_args()
    env = g.Go2MujocoEnv(cmd=(0, 0, 0), randomize_domain=False, use_curriculum=a.curriculum, push_robots=False)
    act = np.zeros(env.action_space.shape[0], dtype=np.float32)
    final, fell, feats = [], 0, []
    for i in range(a.resets):
        env.curriculum_level = a.level
        env.reset(seed=i)
        ok = True
        for _ in range(a.steps):
            _, _, term, trunc, info = env.step(act)
            if term or trunc:
                ok = False
                break
        final.append(info["reach_dist"])
        off = env.reach_target - g.ARM_MOUNT_POS
        feats.append((float(np.linalg.norm(off)), float(np.arctan2(off[1], off[0])),
                      float(np.arcsin(off[2] / max(np.linalg.norm(off), 1e-9)))))
        fell += (not ok)
    final = np.array(final)
    stuck = final > 0.3
    print(f"curriculum={a.curriculum} level={a.level} resets={a.resets} steps={a.steps} fell={fell}")
    print(f"final dist mean {final.mean():.3f} median {np.median(final):.3f} | stuck (>0.3 m) {100 * stuck.mean():.1f}% "
          f"| stuck seeds {list(np.where(stuck)[0][:15])}")
    f = np.array(feats)
    for name, col in (("radius m", 0), ("yaw rad", 1), ("pitch rad", 2)):
        ok, bad = f[~stuck, col], f[stuck, col]
        if len(bad):
            print(f"  {name:10s} reached mean {ok.mean():+.3f} [{ok.min():+.2f},{ok.max():+.2f}]  "
                  f"stuck mean {bad.mean():+.3f} [{bad.min():+.2f},{bad.max():+.2f}]")
    if stuck.any():
        for lo, hi in ((0.28, 0.32), (0.32, 0.37), (0.37, 0.43)):
            m = (f[:, 0] >= lo) & (f[:, 0] < hi)
            if m.any():
                print(f"  radius {lo:.2f}-{hi:.2f}: stuck {100 * stuck[m].mean():.0f}% of {m.sum()}")
        pos = f[:, 1] > 0
        print(f"  yaw>0 stuck {100 * stuck[pos].mean():.0f}% of {pos.sum()} | yaw<=0 stuck {100 * stuck[~pos].mean():.0f}% of {(~pos).sum()}")


if __name__ == "__main__":
    main()
