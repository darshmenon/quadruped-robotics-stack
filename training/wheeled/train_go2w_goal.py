"""PPO for Go2WGoalEnv. python3 training/wheeled/train_go2w_goal.py --steps 200000 --tag a"""
import argparse, os, sys, numpy as np
sys.modules.setdefault("triton", None); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from go2w_goal_env import Go2WGoalEnv
ap = argparse.ArgumentParser(); ap.add_argument("--steps", type=int, default=200000); ap.add_argument("--tag", default="a"); ap.add_argument("--seed", type=int, default=3); a = ap.parse_args()
H = os.path.dirname(os.path.abspath(__file__))
env = VecNormalize(DummyVecEnv([Go2WGoalEnv for _ in range(4)]), norm_obs=True, norm_reward=True)
model = PPO("MlpPolicy", env, n_steps=512, batch_size=256, ent_coef=0.01, seed=a.seed, policy_kwargs=dict(net_arch=[128, 128]), verbose=0)
model.learn(a.steps); model.save(f"{H}/go2w_goal_{a.tag}"); env.save(f"{H}/go2w_goal_{a.tag}_vecnorm.pkl")
env.training = False; env.norm_reward = False
e = Go2WGoalEnv(); ok = falls = 0; N = 30
for ep in range(N):
    o, _ = e.reset(seed=1000 + ep)
    while True:
        act, _ = model.predict(env.normalize_obs(o[None]), deterministic=True); o, r, te, tr, i = e.step(act[0])
        if te or tr: break
    ok += i["reached"]; falls += i["fell"]
print(f"EVAL reached {ok}/{N} fell {falls}/{N}")
