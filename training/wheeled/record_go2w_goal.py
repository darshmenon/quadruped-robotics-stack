"""Record a trained Go2-W goal policy to GIF (two passes, the osmesa renderer segfaults once torch is loaded).
python3 record_go2w_goal.py --tag c --episodes 4"""
import argparse, os, subprocess, sys
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="c"); ap.add_argument("--episodes", type=int, default=4); ap.add_argument("--render", action="store_true")
a = ap.parse_args(); npz = f"{H}/go2w_goal_{a.tag}_frames.npz"
if not a.render:
    sys.modules.setdefault("triton", None)
    import numpy as np
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from go2w_goal_env import Go2WGoalEnv
    v = VecNormalize.load(f"{H}/go2w_goal_{a.tag}_vecnorm.pkl", DummyVecEnv([Go2WGoalEnv])); v.training = False; v.norm_reward = False
    m = PPO.load(f"{H}/go2w_goal_{a.tag}", device="cpu"); e = v.venv.envs[0]; Q, G, E = [], [], []
    for ep in range(a.episodes):
        o, _ = e.reset(seed=2000 + ep)
        for t in range(800):
            act, _ = m.predict(v.normalize_obs(o[None]), deterministic=True); o, r, te, tr, i = e.step(act[0])
            if t % 2 == 0: Q.append(e.d.qpos.copy()); G.append(e.goal.copy()); E.append(ep)
            if te or tr: break
        print(f"episode {ep}: steps {t+1} reached {i['reached']} fell {i['fell']} dist {i['dist']:.2f}", flush=True)
    np.savez(npz, q=np.array(Q), g=np.array(G), ep=np.array(E))
    sys.exit(subprocess.call([sys.executable, __file__, "--render", "--tag", a.tag], env=dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa", CUDA_VISIBLE_DEVICES="")))
os.environ.setdefault("MUJOCO_GL", "osmesa")
import imageio, mujoco, numpy as np
from go2w_goal_env import Go2WGoalEnv
z = np.load(npz); e = Go2WGoalEnv(); r = mujoco.Renderer(e.m, 480, 640); fr = []
for q, g in zip(z["q"], z["g"]):
    e.d.qpos[:] = q; mujoco.mj_forward(e.m, e.d)
    c = mujoco.MjvCamera(); c.lookat[:] = [q[0], q[1], 0.25]; c.distance = 3.2; c.azimuth = 120; c.elevation = -30
    r.update_scene(e.d, camera=c)
    sc = r.scene
    if sc.ngeom < sc.maxgeom:
        gg = sc.geoms[sc.ngeom]; mujoco.mjv_initGeom(gg, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.12, 0, 0]), np.array([g[0], g[1], 0.12]), np.eye(3).flatten(), np.array([1, 0.1, 0.1, 0.8], np.float32)); sc.ngeom += 1
    fr.append(r.render())
out = f"{H}/../../assets/gifs/wheeled/go2w_goal_{a.tag}"
imageio.mimsave(out + ".gif", [f[::2, ::2] for f in fr], duration=0.06, loop=0); print("saved", out + ".gif", len(fr), "frames")
