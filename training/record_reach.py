"""Headless recording of a trained reach policy (legs held) to GIF.

The osmesa renderer segfaults once torch is loaded in the same process, so this runs in two
passes: pass 1 rolls the policy out and saves qpos/target per frame, pass 2 (a fresh process
with no torch) renders them. Calling the script with no --render runs both.

  GO2_HOLD_LEGS=1 GO2_REACH_DELTA=1 /usr/bin/python3 training/record_reach.py --tag hold_kp40 --episodes 3
"""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "docs", "overnight_logs", "reach_smoke_20261211")
ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="hold_kp40"); ap.add_argument("--episodes", type=int, default=3)
ap.add_argument("--steps", type=int, default=400); ap.add_argument("--every", type=int, default=4)
ap.add_argument("--seed", type=int, default=500); ap.add_argument("--render", action="store_true")
a = ap.parse_args()
npz = os.path.join(D, f"reach_{a.tag}_frames.npz")
sys.path.insert(0, HERE)

def mk(mode):
    from envs.go2_mujoco_env import Go2MujocoEnv
    return Go2MujocoEnv(cmd=(0, 0, 0), render_mode=mode, randomize_domain=False,
                        use_curriculum=True, initial_curriculum_level=0.5, push_robots=False)

if not a.render:
    sys.modules.setdefault("triton", None)
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    venv = VecNormalize.load(os.path.join(D, f"reach_{a.tag}_vecnorm.pkl"), DummyVecEnv([lambda: mk(None)]))
    venv.training = False; venv.norm_reward = False
    model = PPO.load(os.path.join(D, f"reach_{a.tag}_final"), device="cpu")
    core = venv.venv.envs[0]; Q, T, E = [], [], []
    for ep in range(a.episodes):
        core.reset(seed=a.seed + ep); obs = venv.normalize_obs(core._get_obs()[None])
        for t in range(a.steps):
            act, _ = model.predict(obs, deterministic=True)
            o, r, te, tr, info = core.step(act[0]); obs = venv.normalize_obs(o[None])
            if t % a.every == 0:
                Q.append(core.data.qpos.copy()); T.append(core.reach_target.copy()); E.append(ep)
            if te or tr: break
        print(f"episode {ep}: steps {t+1} final dist {info['reach_dist']:.3f} m", flush=True)
    np.savez(npz, q=np.array(Q), t=np.array(T), ep=np.array(E))
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", CUDA_VISIBLE_DEVICES="")
    sys.exit(subprocess.call([sys.executable, __file__, "--render", "--tag", a.tag], env=env))

os.environ.setdefault("MUJOCO_GL", "osmesa"); os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
import imageio, mujoco, numpy as np
z = np.load(npz); core = mk("rgb_array"); core.reset(seed=0)
core.model.vis.global_.offwidth = 1920; core.model.vis.global_.offheight = 1080
W, H = 1280, 720          # main view; two inset views at 640x360 stacked on the right -> 1920x720
r_main = mujoco.Renderer(core.model, height=H, width=W)
r_in = mujoco.Renderer(core.model, height=H // 2, width=W // 2)

def cam(lookat, dist, az, el):
    c = mujoco.MjvCamera(); c.type = mujoco.mjtCamera.mjCAMERA_FREE
    c.lookat[:] = lookat; c.distance = dist; c.azimuth = az; c.elevation = el
    return c

def marker(rend, pos, rgba):
    """Add the reach target as a translucent sphere to the rendered scene."""
    sc = rend.scene
    if sc.ngeom >= sc.maxgeom: return
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.025, 0, 0]), np.asarray(pos, float),
                        np.eye(3).flatten(), np.array(rgba, np.float32))
    sc.ngeom += 1

def shot(rend, c, tgt):
    rend.update_scene(core.data, camera=c)
    rend.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0   # osmesa shadows are jagged
    marker(rend, tgt, [1, 0.1, 0.1, 0.8]); return rend.render()

def to_world(local):
    """reach_target and the ee_pos sensor are in the base frame; rotate by the base quaternion."""
    R = np.zeros(9); mujoco.mju_quat2Mat(R, core.data.qpos[3:7])
    return core.data.qpos[:3] + R.reshape(3, 3) @ local

frames = []
for q, tgt in zip(z["q"], z["t"]):
    core.data.qpos[:] = q; mujoco.mj_forward(core.model, core.data)
    base = core.data.qpos[:3].copy()
    ee = to_world(core.data.sensor("ee_pos").data.copy()); tgt = to_world(tgt)
    # world-frame target: env stores it in the base frame offset by the mount, so use the same
    # transform the env uses for the reward (target is compared with the ee_pos sensor directly)
    side = shot(r_main, cam(base + [0.1, 0, 0.05], 1.3, 135, -15), tgt)
    front = shot(r_in, cam(base + [0.2, 0, 0.1], 1.0, 20, -10), tgt)
    arm = shot(r_in, cam(ee, 0.45, 60, -20), tgt)
    frames.append(np.concatenate([side, np.concatenate([front, arm], axis=0)], axis=1))
base_out = os.path.join(HERE, "..", "assets", "gifs", f"reach_{a.tag}_hd")
imageio.mimsave(base_out + ".mp4", frames, fps=17, quality=8, macro_block_size=1)
small = [f[::2, ::2] for f in frames]
imageio.mimsave(base_out + ".gif", small, duration=0.06, loop=0)
print("saved", base_out + ".mp4/.gif", len(frames), "frames", frames[0].shape)
