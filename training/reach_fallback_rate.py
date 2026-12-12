"""How often does the reach target sampler hit its fallback branch, per curriculum level?

  /usr/bin/python3 training/reach_fallback_rate.py --resets 300
Reports the fallback fraction and the start fingertip distance with and without GO2_REACH_FALLBACK_IK.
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
    ap.add_argument("--resets", type=int, default=300)
    ap.add_argument("--levels", type=float, nargs="+", default=[0.0, 0.5, 0.85])
    a = ap.parse_args()
    for curr in (False, True):
        print(f"\nuse_curriculum={curr} ({'sampled targets' if curr else 'fixed 0.28 m target'})")
        run(a, curr)


def run(a, curr):
    env = g.Go2MujocoEnv(cmd=(0, 0, 0), randomize_domain=False, use_curriculum=curr, push_robots=False)
    print(f"{'level':>6}{'ik_fallback':>13}{'fallback%':>11}{'start_dist_mean':>17}{'start_dist_fb':>15}{'start_dist_ok':>15}")
    for ik in ((False, True) if curr else (False,)):
        g.REACH_FALLBACK_IK = ik
        for lvl in a.levels:
            env.curriculum_level = lvl
            fb, dist = [], []
            for i in range(a.resets):
                env.curriculum_level = lvl
                env.reset(seed=i)
                ee = env.data.sensor("ee_pos").data
                dist.append(float(np.linalg.norm(env.reach_target - ee)))
                fb.append(env._reach_fallback)
            fb, dist = np.array(fb), np.array(dist)
            print(f"{lvl:>6.2f}{str(ik):>13}{100 * fb.mean():>10.1f}%{dist.mean():>17.3f}"
                  f"{(dist[fb].mean() if fb.any() else float('nan')):>15.3f}{dist[~fb].mean():>15.3f}", flush=True)


if __name__ == "__main__":
    main()
