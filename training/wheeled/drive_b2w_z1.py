import os, sys, mujoco, numpy as np, imageio
os.environ.setdefault("MUJOCO_GL", "osmesa")
m = mujoco.MjModel.from_xml_path("sim.xml"); d = mujoco.MjData(m)
names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
TH, CA, ARM = 1.0, -1.8, np.array([0, 1.5, -1.5, 0, 0, 0]); VEL = float(sys.argv[1]); out = sys.argv[2]
for n in names:
    if "foot" not in n:
        j = m.actuator_trnid[names.index(n)][0]; d.qpos[m.jnt_qposadr[j]] = TH if "thigh" in n else CA if "calf" in n else (ARM[int(n[-1]) - 1] if n.startswith("arm") else 0)
r = mujoco.Renderer(m, 480, 640); fr = []; dt = m.opt.timestep; minz = 9
for k in range(int(6.0 / dt)):
    t = k * dt
    for i, n in enumerate(names):
        if "foot" in n: d.ctrl[i] = VEL if t > 1.0 else 0
        elif n.startswith("arm"):
            idx = int(n[-1]); s = min(1, max(0, (t - 1.0) / 1.0))  # start sweeping at t=1
            d.ctrl[i] = ARM[idx - 1] + s * 0.6 * np.sin(1.6 * t + idx)
        else: d.ctrl[i] = TH if "thigh" in n else CA if "calf" in n else 0
    mujoco.mj_step(m, d); minz = min(minz, d.xmat[1][8])
    if k % 20 == 0:
        c = mujoco.MjvCamera(); c.lookat[:] = d.qpos[:3]; c.distance = 3.2; c.azimuth = 130; c.elevation = -15
        r.update_scene(d, camera=c); fr.append(r.render())
print(f"end x {d.qpos[0]:.2f} y {d.qpos[1]:.2f} z {d.qpos[2]:.2f} min up {minz:.2f} frames {len(fr)}")
imageio.mimsave(out, fr[::2] if len(fr) > 150 else fr, duration=0.08, loop=0)
