"""Reach smoke run: does the delta shaping make the fingertip get closer to the target?

1 env, command (0,0,0) so the legs stand (no stall gate), full arm action space, no pushes,
no domain randomization. Logs mean reach_dist per finished episode (final distance and
episode mean) and the reach_delta reward, to CSV and stdout, every episode.

  GO2_REACH_DELTA=1 nice -n 19 /usr/bin/python3 training/reach_smoke.py --steps 50000 --tag delta
  GO2_REACH_DELTA=0 ...  --tag base      (same run without the shaping, for comparison)
Pass: mean episode reach_dist over the last 20 episodes is at least 20% below the first 20.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
# same guard as train_mujoco.py: a broken triton/CUDA combo segfaults when Adam is built
sys.modules.setdefault("triton", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.callbacks import BaseCallback  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402
from envs.go2_mujoco_env import Go2MujocoEnv  # noqa: E402
import envs.go2_mujoco_env as g  # noqa: E402


class ReachLog(BaseCallback):
    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self.dists, self.delta_sum, self.ep, self.t0 = [], 0.0, 0, time.time()
        self.f = open(csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["episode", "step", "ep_len", "reach_dist_mean", "reach_dist_final", "reach_dist_min",
                         "reach_delta_sum", "fell", "wall_s"])

    def _core(self):
        e = self.training_env.venv.envs[0]
        while hasattr(e, "env"):
            e = e.env
        return e

    def _on_step(self):
        core = self._core()
        info = self.locals["infos"][0]
        done = bool(self.locals["dones"][0])
        # on done the env has already reset, so read the distance from the terminal obs path:
        # use the cached last distance instead
        if not done:
            ee = core.data.sensor("ee_pos").data
            self.dists.append(float(np.linalg.norm(core.reach_target - ee)))
        self.delta_sum += float(info.get("reward_components", {}).get("reach_delta", 0.0))
        if done:
            ep_len = len(self.dists) + 1
            if self.dists:
                fell = not info.get("TimeLimit.truncated", False)
                self.w.writerow([self.ep, self.num_timesteps, ep_len, np.mean(self.dists), self.dists[-1],
                                 np.min(self.dists), self.delta_sum, int(fell), round(time.time() - self.t0, 1)])
                self.f.flush()
                print(f"[reach] ep {self.ep:4d} step {self.num_timesteps:6d} len {ep_len:4d} "
                      f"dist mean {np.mean(self.dists):.3f} final {self.dists[-1]:.3f} min {np.min(self.dists):.3f} "
                      f"delta {self.delta_sum:+.2f} fell {int(fell)}", flush=True)
            self.ep += 1
            self.dists, self.delta_sum = [], 0.0
        return True

    def _on_training_end(self):
        self.f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--tag", default="delta")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--curriculum", action="store_true",
                    help="sample a new reach target each episode (training setup) instead of the fixed 0.28 m one")
    ap.add_argument("--level", type=float, default=0.5, help="starting curriculum level with --curriculum")
    a = ap.parse_args()
    out = os.path.join(os.path.dirname(__file__), "..", "docs", "overnight_logs", "reach_smoke_20261211")
    os.makedirs(out, exist_ok=True)
    print(f"reach smoke tag={a.tag} GO2_REACH_DELTA={g.REACH_DELTA} weight={g.REACH_DELTA_WEIGHT} steps={a.steps}", flush=True)

    def mk():
        return Monitor(Go2MujocoEnv(cmd=(0.0, 0.0, 0.0), render_mode=None, randomize_domain=False,
                                    use_curriculum=a.curriculum, initial_curriculum_level=a.level,
                                    push_robots=False))
    env = VecNormalize(DummyVecEnv([mk]), norm_obs=True, norm_reward=True, clip_obs=10.0, clip_reward=10.0)
    model = PPO("MlpPolicy", env, seed=a.seed, n_steps=1024, batch_size=256, n_epochs=5, gamma=0.99,
                ent_coef=0.003, target_kl=0.03, policy_kwargs=dict(net_arch=[256, 128]), verbose=0)
    cb = ReachLog(os.path.join(out, f"reach_{a.tag}.csv"))
    model.learn(total_timesteps=a.steps, callback=cb)
    model.save(os.path.join(out, f"reach_{a.tag}_final"))
    env.save(os.path.join(out, f"reach_{a.tag}_vecnorm.pkl"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
