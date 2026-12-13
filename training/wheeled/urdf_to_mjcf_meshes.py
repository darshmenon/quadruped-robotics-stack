import sys, os, re, trimesh, numpy as np
urdf, outdir = sys.argv[1], sys.argv[2]
os.makedirs(outdir + "/meshes", exist_ok=True)
base = os.path.dirname(urdf); txt = open(urdf).read(); done = {}
def fix(m):
    p = m.group(1); name = re.sub(r"\W", "_", os.path.splitext(os.path.basename(p))[0])
    if p not in done:
        cands = [os.path.normpath(os.path.join(base, p.replace("package://", ""))), ] + \
                [os.path.join(dp, os.path.basename(p)) for dp, _, fs in os.walk(os.path.dirname(base)) if os.path.basename(p) in fs]
        src = next((c for c in cands if os.path.exists(c)), None)
        if src is None: print("missing", p); done[p] = None
        else:
            try:
                mesh = trimesh.load(src, force="mesh"); mesh = (mesh.simplify_quadric_decimation(face_count=30000) if len(mesh.faces) > 150000 else mesh); mesh.export(f"{outdir}/meshes/{name}.stl"); done[p] = name
            except Exception as e: print("convfail", p, str(e)[:80]); done[p] = None
    return f'filename="meshes/{done[p]}.stl"' if done[p] else m.group(0)
txt = re.sub(r'filename\s*=\s*"([^"]+\.dae)"', fix, txt)
txt = txt.replace("<robot ", "<robot ", 1)
if "<mujoco>" not in txt:
    txt = re.sub(r"(<robot[^>]*>)", r'\1<mujoco><compiler meshdir="meshes" balanceinertia="true" discardvisual="false" fusestatic="false"/></mujoco>', txt, 1)
open(outdir + "/model.urdf", "w").write(txt); print("converted", sum(v is not None for v in done.values()), "of", len(done))
