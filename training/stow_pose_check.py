"""Which stowed arm pose keeps the gripper off the floor for a legs-only walker? Measurement only.

For each candidate stow pose (arm joints: base, lower, upper, wrist1, wrist2) the lat2 walker walks
on flat ground; reports the lowest finger height, finger-floor and finger-finger contacts per step,
falls and mean speed. Nothing in the env is changed: ARM_STOW is patched in this process only.

  GO2_TROT_PRIOR=1 GO2_WIDE_CMD=1 /usr/bin/python3 training/stow_pose_check.py
"""
import os
import sys

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.modules.setdefault("triton", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_checkpoints as ec  # noqa: E402
import envs.go2_mujoco_env as g  # noqa: E402
from stable_baselines3 import PPO  # noqa: E402

MODEL = os.path.join(os.path.dirname(__file__), "pretrained/go2_walk_lat2/go2_flat_walk.zip")
POSES = {"current": [0.0, 1.4, 0.8, 0.3, 0.0], "upper_folded": [0.0, 1.4, 1.4, 0.3, 0.0],
         "wrist_up": [0.0, 1.4, 0.8, -1.2, 0.0], "lower_back": [0.0, 1.0, 1.4, -0.6, 0.0],
         "tucked": [0.0, 1.55, 1.55, -1.5, 0.0], "lifted": [0.0, 0.6, 1.4, -1.0, 0.0]}


def main():
    orig_arm = list(g.ARM_STOW)
    print(f"{'pose':<14}{'min_z_mm':>9}{'floor/step':>11}{'finger-finger':>14}{'falls':>7}{'vx':>7}")
    for name, pose in POSES.items():
        arm = np.array(pose + orig_arm[5:], dtype=np.float32)
        g.ARM_STOW[:] = arm.tolist()
        g.DEFAULT_QPOS[12:] = arm
        for lay in ec.LAYOUTS:
            try:
                env, core = ec._build("flat", 0.3, lay, ec._find_vecnorm(MODEL))
                model = PPO.load(MODEL, env=env)
                break
            except (AssertionError, ValueError):
                continue
        core._act_default[12:12 + 5] = arm[:5]
        m, d = core.model, core.data
        fingers, floor = core._finger_geom_ids, int(core._floor_geom_id)
        zmin, nfl, nff, falls, dist, steps = 9.0, 0, 0, 0, 0.0, 0
        for ep in range(3):
            env.seed(500 + ep)
            obs = env.reset()
            x0 = float(d.qpos[0])
            x = x0
            for _ in range(300):
                act, _ = model.predict(obs, deterministic=True)
                obs, _, done, infos = env.step(act)
                steps += 1
                if done[0]:
                    falls += not infos[0].get("TimeLimit.truncated", False)
                    break
                x = float(d.qpos[0])
                zmin = min(zmin, min(float(d.geom_xpos[i][2]) for i in fingers))
                for k in range(d.ncon):
                    a, b = int(d.contact[k].geom1), int(d.contact[k].geom2)
                    nff += (a in fingers and b in fingers)
                    nfl += ((a == floor and b in fingers) or (b == floor and a in fingers))
            dist += x - x0
        print(f"{name:<14}{1000 * zmin:>9.0f}{nfl / steps:>11.2f}{nff / steps:>14.2f}{falls:>7}{dist / (steps * 0.02):>7.2f}", flush=True)


if __name__ == "__main__":
    main()
