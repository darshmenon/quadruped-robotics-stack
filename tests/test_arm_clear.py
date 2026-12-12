"""GO2_ARM_CLEAR is read at import, so each case runs in its own process."""
import os
import subprocess
import sys

import pytest

pytest.importorskip("mujoco")
ROOT = os.path.join(os.path.dirname(__file__), "..", "training")
CODE = """
import sys; sys.modules['triton'] = None; sys.path.insert(0, %r)
import numpy as np
from envs import go2_mujoco_env as g
env = g.Go2MujocoEnv(cmd=(0,0,0), legs_only=True, randomize_domain=False, use_curriculum=False,
                     push_robots=False, gait_conditioned=True)
env.reset(seed=0)
for _ in range(100):
    env.step(np.zeros(12, dtype=np.float32))
z = min(float(env.data.geom_xpos[i][2]) for i in env._finger_geom_ids)
print(g.ARM_STOW[2], round(z, 3), env._nonfoot_collision_count())
""" % ROOT


def _run(flag):
    out = subprocess.run([sys.executable, "-c", CODE], env=dict(os.environ, GO2_ARM_CLEAR=flag),
                         capture_output=True, text=True, check=True).stdout.split()[-3:]
    return float(out[0]), float(out[1]), int(out[2])


def test_default_unchanged():
    stow, _z, _n = _run("0")
    assert stow == 0.8


def test_clear_stow_lifts_gripper_and_drops_finger_penalty():
    _s0, z0, n0 = _run("0")
    s1, z1, n1 = _run("1")
    assert s1 == 1.4
    assert z1 > z0 + 0.02
    assert n1 < n0
