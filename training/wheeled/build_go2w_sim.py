import re, mujoco, numpy as np
x = open("go2w_raw.xml").read()
x = x.replace('<body name="base">', '<body name="base" pos="0 0 0.45"><freejoint name="root"/>', 1)
x = x.replace("<compiler angle=\"radian\" meshdir=\"meshes/\"/>", '<compiler angle="radian" meshdir="meshes/"/><option timestep="0.002" integrator="implicitfast"/><default><joint damping="0.5" armature="0.01"/><geom friction="1.0 0.005 0.0001"/></default>', 1)
x = x.replace("<worldbody>", '<visual><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/></visual><asset><texture name="g" type="2d" builtin="checker" rgb1=".3 .35 .4" rgb2=".2 .25 .3" width="300" height="300"/><material name="gm" texture="g" texrepeat="20 20" reflectance="0.1"/></asset><worldbody><geom name="floor" type="plane" size="30 30 0.1" material="gm"/>', 1)
legs = [f"{p}_{j}_joint" for p in ("FL","FR","RL","RR") for j in ("hip","thigh","calf")]
wh = [f"{p}_foot_joint" for p in ("FL","FR","RL","RR")]
act = "<actuator>" + "".join(f'<position joint="{j}" kp="60" kv="2" ctrlrange="-6 6" forcerange="-23.7 23.7"/>' for j in legs) + \
      "".join(f'<velocity joint="{j}" kv="3" ctrlrange="-30 30" forcerange="-10 10"/>' for j in wh) + "</actuator>"
x = x.replace("</mujoco>", act + "</mujoco>")
open("go2w_sim.xml", "w").write(x)
m = mujoco.MjModel.from_xml_path("go2w_sim.xml"); print("nu", m.nu, "nq", m.nq, "mass", m.body_mass.sum().round(1))
