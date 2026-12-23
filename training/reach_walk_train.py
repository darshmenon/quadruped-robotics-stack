"""Walk+reach: train the arm with legs free; lat2 (frozen) drives the 12 leg actions.
  GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 GO2_REACH_DELTA=1 nice -n 19 /usr/bin/python3 training/reach_walk_train.py --steps 600000 --tag walk_reach12
Pass rule: docs/data/walk_reach_pass_rule.md. Progress is printed per episode and every 20k steps."""
import argparse, os, sys, time, pickle, csv
from collections import deque
sys.modules.setdefault("triton", None)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from envs.go2_mujoco_env import Go2MujocoEnv

R = os.path.join(HERE, "..", "docs", "overnight_logs", "reach_smoke_20261211")
W = os.path.join(HERE, "pretrained", "go2_walk_lat2")

class LegsFromWalker(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.walk = PPO.load(os.path.join(W, "go2_flat_walk"), device="cpu")
        self.wn = pickle.load(open(os.path.join(W, "vecnorm_final.pkl"), "rb")).obs_rms["policy"]
        self.buf = deque(maxlen=5); self.wo = None
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (76,), np.float32)
    def _wobs(self, o, reset=False):
        f = np.concatenate([o[0:21], o[28:40], o[47:59], o[-9:]]).astype(np.float32)
        if reset: self.buf.clear(); self.buf.extend([f] * 5)
        else: self.buf.append(f)
        x = np.clip((np.concatenate(list(self.buf)) - self.wn.mean) / np.sqrt(self.wn.var + 1e-8), -10, 10).astype(np.float32)
        return {"policy": x[None], "critic": np.zeros((1, 273), np.float32)}
    def reset(self, **kw):
        o, i = self.env.reset(**kw)
        if FORCE_TROT:   # eval harness condition: trot every episode, not the curriculum's random gait draw
            c = self.env.unwrapped; c.gait_cmd = c._default_gait_cmd("trotting"); c._gait_index = 0.0; c._step_gait(); o = c._get_obs()
        self.wo = self._wobs(o, True); return o[:76], i
    def step(self, a):
        aw, _ = self.walk.predict(self.wo, deterministic=True)
        act = np.array(a, np.float32).copy(); act[:12] = aw[0][:12]
        o, r, te, tr, info = self.env.step(act); self.wo = self._wobs(o); return o[:76], r, te, tr, info

class Log(BaseCallback):
    def __init__(self, path, ckpt):
        super().__init__(); self.f = open(path, "w", newline=""); self.w = csv.writer(self.f)
        self.w.writerow(["episode", "step", "len", "reach_final", "reach_mean", "fell", "speed", "wall_s"])
        self.d, self.ep, self.t0, self.x0, self.ckpt, self.nextck = [], 0, time.time(), None, ckpt, 20000; self.lastx = 0.0
    def _core(self):
        e = self.training_env.venv.envs[0]
        while hasattr(e, "env"): e = e.env
        return e
    def _on_step(self):
        c = self._core(); info = self.locals["infos"][0]
        if self.x0 is None: self.x0 = float(c.data.qpos[0])
        if not self.locals["dones"][0]: self.lastx = float(c.data.qpos[0])
        if self.locals["dones"][0]:
            fell = int(not info.get("TimeLimit.truncated", False)); n = len(self.d) + 1
            sp = (self.lastx - self.x0) / (n * 0.02)   # lastx: position before the auto-reset, c.data is already the next episode
            fin = self.d[-1] if self.d else float("nan")
            self.w.writerow([self.ep, self.num_timesteps, n, fin, np.mean(self.d) if self.d else float("nan"), fell, sp, round(time.time() - self.t0)]); self.f.flush()
            print(f"[walk_reach] ep {self.ep} step {self.num_timesteps} len {n} reach final {fin:.3f} fell {fell}", flush=True)
            self.ep += 1; self.d = []; self.x0 = None
        else:
            self.d.append(float(np.linalg.norm(c.reach_target - c.data.sensor("ee_pos").data)))
        if self.num_timesteps >= self.nextck:
            self.model.save(self.ckpt); self.nextck += 20000
            print(f"[walk_reach] step {self.num_timesteps} checkpoint {self.ckpt}.zip", flush=True)
        return True
    def _on_training_end(self): self.f.close()

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=600000); ap.add_argument("--tag", default="walk_reach12")
ap.add_argument("--seed", type=int, default=12); ap.add_argument("--force-trot", action="store_true"); ap.add_argument("--init", default="hold_seed12")
a = ap.parse_args(); FORCE_TROT = a.force_trot
def mk():
    return Monitor(LegsFromWalker(Go2MujocoEnv(cmd=(0.4, 0, 0), render_mode=None, randomize_domain=False, use_curriculum=True,
                                               initial_curriculum_level=0.5, push_robots=False, gait_conditioned=True)))
env = VecNormalize.load(os.path.join(R, f"reach_{a.init}_vecnorm.pkl"), DummyVecEnv([mk])); env.training = True
model = PPO.load(os.path.join(R, f"reach_{a.init}_final"), env=env, device="cpu", seed=a.seed)
ck = os.path.join(R, f"reach_{a.tag}_final")
print(f"walk_reach tag={a.tag} steps={a.steps} init={a.init} ckpt={ck}.zip", flush=True)
model.learn(total_timesteps=a.steps, callback=Log(os.path.join(R, f"reach_{a.tag}.csv"), ck))
model.save(ck); env.save(os.path.join(R, f"reach_{a.tag}_vecnorm.pkl")); print("done", flush=True)
