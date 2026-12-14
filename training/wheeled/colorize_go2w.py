"""Give go2w_sim.xml / b2w_z1_sim.xml Go2-like colours (the source URDF has every mesh pure white, which renders blown-out).
Colours are my choice, not taken from the vendor model: light body, dark grey legs, black wheels.
python3 colorize_go2w.py go2w_sim.xml"""
import sys, re
p = sys.argv[1] if len(sys.argv) > 1 else "go2w_sim.xml"; s = open(p).read()
def pick(mesh):
    m = mesh.lower()
    if "wheel" in m or "foot" in m: return "0.07 0.07 0.08 1"
    if "calf" in m: return "0.18 0.19 0.22 1"
    if "thigh" in m: return "0.30 0.31 0.35 1"
    if "hip" in m: return "0.22 0.23 0.26 1"
    if "gripper" in m: return "0.12 0.12 0.14 1"
    if "z1_link" in m: return "0.42 0.44 0.50 1"
    if "base" in m: return "0.86 0.87 0.90 1"
    return None
n = 0
def f(m):
    global n; g = m.group(0); mesh = re.search(r'mesh="([^"]+)"', g)
    c = pick(mesh.group(1)) if mesh else None
    if c and 'rgba="1 1 1 1"' in g: n += 1; return g.replace('rgba="1 1 1 1"', f'rgba="{c}"')
    return g
s = re.sub(r"<geom [^>]*>", f, s)
s = s.replace('<headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/>', '<headlight ambient="0.35 0.35 0.35" diffuse="0.7 0.7 0.7"/>')
open(p, "w").write(s); print("recoloured", n, "geoms")
