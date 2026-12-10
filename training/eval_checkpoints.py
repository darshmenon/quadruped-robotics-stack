"""Fixed-difficulty sweep over SB3 checkpoints: fall rate, distance, speed.

ep_rew_mean from training is confounded by the curriculum (harder commands and
pushes as it climbs), so this is the check that says whether a policy walks.
Env is clean (no domain randomization, no pushes, no curriculum) and the
commands should stay inside what the checkpoint was trained on (training samples
vx up to 0.15 + 1.05 * curriculum_level).

    python3 training/eval_checkpoints.py --models a/go2_x_final.zip b/best_model.zip \
        --scenes flat stairs --cmds 0.2 0.35 --episodes 4 --csv /tmp/sweep.csv

The obs layout (asymmetric / history / legs-only) isn't stored in the zip, so
each model is probed against the known layouts and the first that fits is used.
VecNormalize stats are taken from the checkpoint's dir or its parent.
"""
import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import play_policy as pp  # noqa: E402  (must precede stable_baselines3: import order segfaults mujoco)
from stable_baselines3 import PPO  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

# (asymmetric, obs_history, legs_only[, gait_conditioned])
LAYOUTS = [(True, 5, True), (True, 5, True, True), (False, 5, True), (False, 1, True),
           (True, 5, False), (False, 5, False), (False, 1, False)]


def _find_vecnorm(model_path):
    d = os.path.dirname(os.path.abspath(model_path))
    # CheckpointCallback(save_vecnormalize=True): go2_mixed_123_steps.zip <-> go2_mixed_vecnormalize_123_steps.pkl
    stem = os.path.basename(model_path)
    if stem.endswith("_steps.zip"):
        head, _, steps = stem[:-len("_steps.zip")].rpartition("_")
        c = os.path.join(d, f"{head}_vecnormalize_{steps}_steps.pkl")
        if os.path.exists(c):
            return c
    for c in (os.path.join(d, "vecnorm_final.pkl"), os.path.join(d, "..", "vecnorm_final.pkl")):
        if os.path.exists(c):
            return os.path.normpath(c)
    return None


def scene_uses_vision(scene, environ=None):
    """The 18-point height scan is added to the stairs scene with GO2_STAIRS_VISION=1 and to the rough scene with GO2_ROUGH_VISION=1."""
    environ = os.environ if environ is None else environ
    return (scene == "stairs" and environ.get("GO2_STAIRS_VISION", "0") == "1") or \
           (scene == "rough" and environ.get("GO2_ROUGH_VISION", "0") == "1")


def _build(scene, cmd, layout, vecnorm, wz=0.0):
    asym, hist, legs, *rest = layout
    raw = pp._make_env(scene, (cmd, 0.0, wz), use_vision=scene_uses_vision(scene), obs_history=hist,
                       asymmetric=asym, legs_only=legs, gait_conditioned=bool(rest and rest[0]))
    env = DummyVecEnv([lambda: Monitor(raw)])
    if vecnorm:
        env = VecNormalize.load(vecnorm, env)
        env.training, env.norm_reward = False, False
    core = raw
    while hasattr(core, "env"):
        core = core.env
    # The rough scene scales its terrain by curriculum_level, which stays 0 (flat ground) when the env is built without a
    # curriculum. GO2_EVAL_TERRAIN_LEVEL (0-1) sets it, so the evaluated rough scene really is rough.
    lvl = os.environ.get("GO2_EVAL_TERRAIN_LEVEL")
    if scene == "rough" and lvl is not None:
        core.curriculum_level = float(lvl)
    return env, core


def _yaw(core):
    w, x, y, z = core.data.qpos[3:7]
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def _episodes(env, model, core, n, max_steps, seed0=None):
    """Per-episode (steps, dist_m, fell, turned). With seed0, episode k is reset with seed seed0 + k (default: unseeded, as before)."""
    out = []
    for k in range(n):
        if seed0 is not None:
            env.seed(seed0 + k)
        obs = env.reset()
        x0, y0 = pp._base_xy(core)
        x1, y1, fell, steps = x0, y0, False, 0
        yaw0 = prev = _yaw(core)
        turned = 0.0  # unwrapped heading change
        for steps in range(1, max_steps + 1):
            action, _ = model.predict(obs, deterministic=True)
            obs, _, done, infos = env.step(action)
            if done[0]:
                fell = not infos[0].get("TimeLimit.truncated", False)
                break
            x1, y1 = pp._base_xy(core)
            cur = _yaw(core)
            turned += (cur - prev + np.pi) % (2 * np.pi) - np.pi
            prev = cur
        dist = float(np.hypot(x1 - x0, y1 - y0))
        out.append((steps, dist, fell, turned))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--scenes", nargs="+", default=["flat"], choices=["flat", "stairs", "rough"])
    ap.add_argument("--cmds", type=float, nargs="+", default=[0.2, 0.35])
    ap.add_argument("--wz", type=float, nargs="+", default=[0.0], help="yaw-rate commands (rad/s) crossed with --cmds")
    ap.add_argument("--episodes", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--csv", default=None)
    ap.add_argument("--seed", type=int, default=None, help="seed episode k with SEED + k (default: unseeded)")
    ap.add_argument("--episodes-csv", default=None, help="write one row per episode (seed, steps, dist_m, fell, reached_edge)")
    ap.add_argument("--edge-m", type=float, default=5.4, help="distance counted as reaching the rough-scene edge (limit 5.5 m)")
    args = ap.parse_args()

    dt = pp.SIM_DT * pp.CTRL_DECIMATION
    rows = []
    print(f"{'model':<58}{'scene':<7}{'vx':>5}{'wz':>6}{'fall%':>7}{'steps':>7}{'dist_m':>8}{'vx_act':>8}{'wz_act':>8}")
    for mp in args.models:
        vn = _find_vecnorm(mp)
        for scene in args.scenes:
            for cmd, wz in [(c, w) for c in args.cmds for w in args.wz]:
                res = None
                for layout in LAYOUTS:
                    try:
                        env, core = _build(scene, cmd, layout, vn, wz)
                        model = PPO.load(mp, env=env)
                        res = _episodes(env, model, core, args.episodes, args.max_steps, args.seed)
                        break
                    except (AssertionError, ValueError) as e:  # obs layout mismatch
                        last = e
                label = os.path.relpath(mp)[-56:]
                if res is None:
                    print(f"{label:<58}{scene:<7}{cmd:>5.2f}{wz:>6.2f}  no matching obs layout ({last})")
                    continue
                if args.episodes_csv:
                    new = not os.path.exists(args.episodes_csv)
                    with open(args.episodes_csv, "a", newline="") as ef:
                        ew = csv.writer(ef)
                        if new:
                            ew.writerow(["model", "scene", "cmd", "seed", "steps", "dist_m", "fell", "reached_edge"])
                        for k, r in enumerate(res):
                            ew.writerow([mp, scene, cmd, "" if args.seed is None else args.seed + k, r[0], round(r[1], 3), int(r[2]),
                                         int((not r[2]) and r[1] >= args.edge_m)])
                steps = np.mean([r[0] for r in res])
                dist = np.mean([r[1] for r in res])
                fall = 100.0 * np.mean([r[2] for r in res])
                vx = dist / max(steps * dt, 1e-6)
                wz_act = np.mean([r[3] for r in res]) / max(steps * dt, 1e-6)
                print(f"{label:<58}{scene:<7}{cmd:>5.2f}{wz:>6.2f}{fall:>7.0f}{steps:>7.0f}{dist:>8.2f}{vx:>8.2f}{wz_act:>8.2f}", flush=True)
                rows.append(dict(model=mp, scene=scene, cmd=cmd, wz=wz, fall_pct=fall, steps=steps,
                                 dist_m=dist, vx=vx, wz_act=wz_act, layout=layout))
    if args.csv and rows:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
