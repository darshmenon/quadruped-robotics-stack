"""Free-legs check: lat2 walker drives the 12 leg actions, the reach policy drives the 7 arm actions.

Same env (legs free, trot prior on), command vx given, random reach targets. Reports falls, mean speed
and the reach distance, so we see whether walking and reaching coexist without retraining.
Needs the reach policy from scripts/overnight_reach_gif.sh.

  GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 /usr/bin/python3 training/compose_walk_reach.py --tag hold_seed12 --vx 0.4
"""
import argparse, os, sys
sys.modules.setdefault("triton", None)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from envs.go2_mujoco_env import Go2MujocoEnv

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="hold_seed12"); ap.add_argument("--vx", type=float, default=0.4)
ap.add_argument("--force-trot", action="store_true", help="after each reset set the default trotting gait (curriculum gait draw is still made, and logged as drawn)")
ap.add_argument("--arm-zero", action="store_true", help="diagnosis: arm action held at 0, no reach policy")
ap.add_argument("--log-csv", default="", help="optional: write one row per episode (target, final error, base pitch/roll, arm joints at the end) to this CSV")
ap.add_argument("--seed-base", type=int, default=700, help="episode i resets with seed seed-base+i (700 = the original eval seeds)")
ap.add_argument("--episodes", type=int, default=10); ap.add_argument("--steps", type=int, default=1000)
a = ap.parse_args()
R = os.path.join(HERE, "..", "docs", "overnight_logs", "reach_smoke_20261211")
W = os.path.join(HERE, "pretrained", "go2_walk_lat2")

def mk():
    return Go2MujocoEnv(cmd=(a.vx, 0, 0), render_mode=None, randomize_domain=False,
                        use_curriculum=True, initial_curriculum_level=0.5, push_robots=False, gait_conditioned=True)
import pickle
from collections import deque
wn = pickle.load(open(os.path.join(W, "vecnorm_final.pkl"), "rb")).obs_rms["policy"]  # lat2: legs-only 45-D + 9 gait dims, 5-frame history, asymmetric
def walk_obs(o, buf, reset=False):
    f = np.concatenate([o[0:21], o[28:40], o[47:59], o[-9:]]).astype(np.float32)   # same terms as the legs_only observation
    if reset: buf.clear(); buf.extend([f] * 5)
    else: buf.append(f)
    x = np.clip((np.concatenate(list(buf)) - wn.mean) / np.sqrt(wn.var + 1e-8), -10, 10).astype(np.float32)
    return {"policy": x[None], "critic": np.zeros((1, 273), np.float32)}
def mk76():
    return Go2MujocoEnv(cmd=(0, 0, 0), render_mode=None, randomize_domain=False, use_curriculum=True,
                        initial_curriculum_level=0.5, push_robots=False)
rv = None if a.arm_zero else VecNormalize.load(os.path.join(R, f"reach_{a.tag}_vecnorm.pkl"), DummyVecEnv([mk76]))
if rv: rv.training = False
walk = PPO.load(os.path.join(W, "go2_flat_walk"), device="cpu")
reach = None if a.arm_zero else PPO.load(os.path.join(R, f"reach_{a.tag}_final"), device="cpu")
env = mk(); buf = deque(maxlen=5)
falls, speeds, dists, finals = 0, [], [], []
rows = []
for ep in range(a.episodes):
    o, _ = env.reset(seed=a.seed_base + ep); env.cmd = np.array([a.vx, 0, 0], np.float32)
    drawn = np.array(env.gait_cmd, dtype=float)   # [freq Hz, phase, offset, bound, swing m] drawn at reset
    if a.force_trot:
        env.gait_cmd = env._default_gait_cmd("trotting"); env._gait_index = 0.0; env._step_gait()
    tgt = np.array(env.reach_target, dtype=float)
    o = env._get_obs(); x0 = env.data.qpos[0]; d = []; early = {}; wo = walk_obs(o, buf, True)
    for t in range(a.steps):
        aw, _ = walk.predict(wo, deterministic=True)
        act = np.zeros(19, np.float32); act[:12] = aw[0][:12]
        if not a.arm_zero:
            ar, _ = reach.predict(rv.normalize_obs(o[:76][None]), deterministic=True); act[12:] = ar[0][12:]
        o, r, te, tr, info = env.step(act); wo = walk_obs(o, buf); d.append(info.get("reach_dist", np.nan))
        if t + 1 in (50, 100, 200): early[t + 1] = float(env.data.qpos[0] - x0)   # forward distance at 1, 2, 4 s
        if te or tr: break
    fell = te and t + 1 < a.steps; falls += fell
    speeds.append((env.data.qpos[0] - x0) / ((t + 1) * 0.02)); dists.append(np.nanmean(d)); finals.append(d[-1])
    if a.log_csv:
        q = env.data.qpos; w, x, y, z = (float(v) for v in q[3:7])   # base quaternion (w, x, y, z)
        pitch = float(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))); roll = float(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
        rows.append([ep, a.seed_base + ep, *tgt.round(4), round(float(finals[-1]), 4), int(fell), round(speeds[-1], 3), round(pitch, 3), round(roll, 3), *np.asarray(q[19:24]).round(3)])
    print(f"ep {ep}: steps {t+1} fell {int(fell)} speed {speeds[-1]:.2f} reach mean {dists[-1]:.3f} final {finals[-1]:.3f} "
          f"gait_drawn freq {drawn[0]:.2f} phase {drawn[1]:.2f} offset {drawn[2]:.2f} bound {drawn[3]:.2f} swing {drawn[4]:.3f} "
          f"still {int(speeds[-1] < 0.06)} "
          f"x1s {early.get(50, float('nan')):.2f} x2s {early.get(100, float('nan')):.2f} x4s {early.get(200, float('nan')):.2f}", flush=True)
print(f"SUMMARY falls {falls}/{a.episodes} speed {np.mean(speeds):.2f} reach mean {np.mean(dists):.3f} final {np.mean(finals):.3f}")
if a.log_csv:
    import csv
    with open(a.log_csv, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["ep", "seed", "tx", "ty", "tz", "final", "fell", "speed", "pitch", "roll"] + [f"qarm{i}" for i in range(5)]); wr.writerows(rows)
