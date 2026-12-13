"""Fixed-seed evaluation of legs-held reach policies. Success = final fingertip distance below --thr.
  GO2_HOLD_LEGS=1 GO2_REACH_DELTA=1 /usr/bin/python3 training/eval_reach_fixed.py --tags hold_kp40 hold_seed12"""
import argparse, os, sys
sys.modules.setdefault("triton", None)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from envs.go2_mujoco_env import Go2MujocoEnv
ap = argparse.ArgumentParser(); ap.add_argument("--tags", nargs="+", required=True); ap.add_argument("--episodes", type=int, default=30)
ap.add_argument("--seed", type=int, default=500); ap.add_argument("--steps", type=int, default=400); ap.add_argument("--thr", type=float, default=0.10)
a = ap.parse_args(); D = os.path.join(HERE, "..", "docs", "overnight_logs", "reach_smoke_20261211")
mk = lambda: Go2MujocoEnv(cmd=(0, 0, 0), render_mode=None, randomize_domain=False, use_curriculum=True, initial_curriculum_level=0.5, push_robots=False)
for tag in a.tags:
    v = VecNormalize.load(os.path.join(D, f"reach_{tag}_vecnorm.pkl"), DummyVecEnv([mk])); v.training = False; v.norm_reward = False
    m = PPO.load(os.path.join(D, f"reach_{tag}_final"), device="cpu"); e = v.venv.envs[0]; fin, fall, mn = [], 0, []
    for ep in range(a.episodes):
        e.reset(seed=a.seed + ep); o = v.normalize_obs(e._get_obs()[None]); ds = []
        for t in range(a.steps):
            act, _ = m.predict(o, deterministic=True); ob, r, te, tr, i = e.step(act[0]); o = v.normalize_obs(ob[None]); ds.append(i["reach_dist"])
            if te or tr: break
        fall += int(te and t + 1 < a.steps); fin.append(ds[-1]); mn.append(min(ds))
    fin = np.array(fin)
    print(f"EVAL {tag}: episodes {a.episodes} seeds {a.seed}-{a.seed+a.episodes-1} success(final<{a.thr}) {(fin<a.thr).sum()}/{a.episodes} mean final {fin.mean():.3f} median {np.median(fin):.3f} reached<{a.thr} at any time {(np.array(mn)<a.thr).sum()} falls {fall}", flush=True)
