"""Every Go2 terrain world must have floor under the robot's spawn point (world x=0, y=0).

step_15cm_local_min and step_10cm_local_min used to spawn the robot inside the pocket of their mesh, where no up-facing
surface exists, so the robot fell through the world at t=0 (min_z about -180 to -280 m in the benchmark).
"""
import pathlib
import re
import struct

import pytest

SIM = pathlib.Path(__file__).parents[1] / "ros2/quad_sdk/quad_simulator/quad_sim_scripts"
SPAWN = (0.0, 0.0)  # quad_gazebo.py default init_pose: -x 0.0 -y 0.0


def _triangles(stl):
    b = stl.read_bytes()
    n = struct.unpack("<I", b[80:84])[0]
    if 84 + 50 * n != len(b):
        return None  # ASCII or malformed: not checked
    out = []
    for i in range(n):
        d = struct.unpack("<12fH", b[84 + 50 * i:134 + 50 * i])
        out.append((d[0:3], [d[3:6], d[6:9], d[9:12]]))
    return out


def _inside(p, v):
    (x1, y1, _), (x2, y2, _), (x3, y3, _) = v
    d = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    if abs(d) < 1e-12:
        return False
    a = ((y2 - y3) * (p[0] - x3) + (x3 - x2) * (p[1] - y3)) / d
    b = ((y3 - y1) * (p[0] - x3) + (x1 - x3) * (p[1] - y3)) / d
    return a >= -1e-9 and b >= -1e-9 and a + b <= 1 + 1e-9


def _worlds():
    out = []
    for w in sorted((SIM / "worlds").glob("*.sdf")):
        m = re.search(r"<uri>model://([^<]+)</uri>\s*<pose>\s*([-\d.\s]+?)\s*</pose>", w.read_text())
        if m and (SIM / "models" / m[1] / "meshes" / f"{m[1]}.stl").exists():
            out.append((w.name, m[1], [float(x) for x in m[2].split()]))
    return out


@pytest.mark.parametrize("world,model,pose", _worlds(), ids=lambda x: x if isinstance(x, str) else "")
def test_floor_under_spawn(world, model, pose):
    tris = _triangles(SIM / "models" / model / "meshes" / f"{model}.stl")
    if tris is None:
        pytest.skip("not a binary STL")
    local = (SPAWN[0] - pose[0], SPAWN[1] - pose[1])
    up = [v for n, v in tris if n[2] > 0.5 and _inside(local, v)]
    assert up, f"{world}: no up-facing surface under the spawn point (mesh-local {local}); the robot falls through at t=0"
