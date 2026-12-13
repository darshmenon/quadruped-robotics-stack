import os, sys, mujoco, numpy as np, imageio
os.environ.setdefault("MUJOCO_GL", "osmesa")
m = mujoco.MjModel.from_xml_path("go2w_sim.xml"); d = mujoco.MjData(m)
thigh, calf = float(sys.argv[1]), float(sys.argv[2]); vel = float(sys.argv[3]); render = len(sys.argv) > 4
pose = np.array([0, thigh, calf] * 4)
def ctrl(v): return np.concatenate([pose, [v] * 4])
r = mujoco.Renderer(m, 480, 640) if render else None; fr = []
for k in range(2500):
    t = k * m.opt.timestep; v = 0 if t < 1.0 else vel
    d.ctrl[:] = ctrl(v); mujoco.mj_step(m, d)
    if k % 2 == 0 and t % 0.04 < 0.002 and render:
        c = mujoco.MjvCamera(); c.lookat[:] = d.qpos[:3]; c.distance = 2.4; c.azimuth = 130; c.elevation = -15
        r.update_scene(d, camera=c); fr.append(r.render())
print(f"thigh {thigh} calf {calf} z {d.qpos[2]:.3f} x {d.qpos[0]:.2f} up {d.xmat[1][8]:.2f}")
if render: imageio.mimsave(sys.argv[4], fr, duration=0.04, loop=0); print("saved", len(fr))
