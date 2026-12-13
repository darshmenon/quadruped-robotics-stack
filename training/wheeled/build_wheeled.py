"""Add floating base, floor and actuators to a raw MJCF saved from a wheel-legged URDF.
python3 build_wheeled.py raw.xml out.xml BASE_BODY Z KP_LEG KV_LEG KV_WHEEL"""
import sys, re, mujoco
raw, out, base, z, kp, kv, kw = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])
x = open(raw).read(); m0 = mujoco.MjModel.from_xml_path(raw)
x = x.replace(f'<body name="{base}">', f'<body name="{base}" pos="0 0 {z}"><freejoint name="root"/>', 1)
x = re.sub(r'<compiler [^>]*/>', '<compiler angle="radian" meshdir="meshes/"/><option timestep="0.002" integrator="implicitfast"/><default><joint damping="0.5" armature="0.01"/><geom friction="1.0 0.005 0.0001"/></default>', x, 1)
x = x.replace("<worldbody>", '<visual><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/></visual><asset><texture name="g" type="2d" builtin="checker" rgb1=".3 .35 .4" rgb2=".2 .25 .3" width="300" height="300"/><material name="gm" texture="g" texrepeat="20 20" reflectance="0.1"/></asset><worldbody><geom name="floor" type="plane" size="30 30 0.1" material="gm"/>', 1)
a = ""
for i in range(m0.njnt):
    n = mujoco.mj_id2name(m0, mujoco.mjtObj.mjOBJ_JOINT, i); f = float(m0.jnt_actfrcrange[i][1]) or 50.0
    if n.endswith("foot_joint"): a += f'<velocity name="{n}" joint="{n}" kv="{kw}" forcerange="-{f} {f}"/>'
    elif n.startswith("arm_"): a += f'<position name="{n}" joint="{n}" kp="{kp*0.3}" kv="{kv*0.3}" forcerange="-{f} {f}"/>'
    else: a += f'<position name="{n}" joint="{n}" kp="{kp}" kv="{kv}" forcerange="-{f} {f}"/>'
x = x.replace("</mujoco>", f"<actuator>{a}</actuator></mujoco>")
open(out, "w").write(x); m = mujoco.MjModel.from_xml_path(out); print("nu", m.nu, "mass", m.body_mass.sum().round(1))
