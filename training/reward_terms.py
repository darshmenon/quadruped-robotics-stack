"""Mean per-step reward terms of a legs-only walker under a given training randomization.

Run the same policy with the plain env and with the robust training env vars to see which term
turns the training reward negative. Env vars are read by the env at import, so set them on the
command line. Uses the sampled policy (stochastic), as training does.

  GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 [GO2_... robust vars] /usr/bin/python3 training/reward_terms.py --model M
"""
import argparse
import collections
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.modules.setdefault("triton", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_checkpoints as ec  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--level", type=float, default=0.85)
    a = ap.parse_args()
    env = model = None
    for lay in ec.LAYOUTS:
        try:
            env, core = ec._build("flat", 0.3, lay, ec._find_vecnorm(a.model))
            model = PPO.load(a.model, env=env)
            break
        except (AssertionError, ValueError):
            env = None
    core.randomize_domain, core.push_robots, core.use_curriculum = True, True, True
    core.curriculum_level = a.level
    model.set_random_seed(0)
    env.seed(100)
    obs = env.reset()
    terms, total, falls, eps = collections.defaultdict(float), 0.0, 0, 0
    for _ in range(a.steps):
        act, _ = model.predict(obs, deterministic=False)
        obs, rew, done, infos = env.step(act)
        total += float(rew[0])
        for k, v in infos[0].get("reward_components", {}).items():
            terms[k] += v
        if done[0]:
            eps += 1
            falls += not infos[0].get("TimeLimit.truncated", False)
    print(f"mean reward/step {total / a.steps:+.3f} | episodes {eps} falls {falls} | action std {float(np.exp(model.policy.log_std.detach().cpu().numpy()).mean()):.2f}")
    print(" ".join(f"{k}={v / a.steps:+.3f}" for k, v in sorted(terms.items(), key=lambda kv: kv[1])))


if __name__ == "__main__":
    main()
