import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import mirror_symmetry as m  # noqa: E402


@pytest.mark.parametrize("n", [45, 54])
def test_obs_mirror_is_involution(n):
    x = np.random.default_rng(0).normal(size=(7, n))
    np.testing.assert_allclose(m.mirror_obs(m.mirror_obs(x)), x)


def test_action_mirror_is_involution_and_not_identity():
    a = np.random.default_rng(1).normal(size=(5, 12))
    np.testing.assert_allclose(m.mirror_action(m.mirror_action(a)), a)
    assert not np.allclose(m.mirror_action(a), a)


def test_obs_prev_action_slot_matches_action_mirror():
    # the prev_action slice is an action, so it must use the action permutation
    a = np.random.default_rng(2).normal(size=12)
    x = np.zeros(45)
    x[33:45] = a
    np.testing.assert_allclose(m.mirror_obs(x)[33:45], m.mirror_action(a))


def test_known_entries():
    a = np.zeros(12)
    a[0] = 1.0                       # FL hip
    out = m.mirror_action(a)
    assert out[1] == -1.0 and out.sum() == -1.0   # lands on FR hip, sign flipped
    a = np.zeros(12)
    a[4] = 1.0                       # FL thigh
    assert m.mirror_action(a)[5] == 1.0           # FR thigh, no flip


pytest.importorskip("mujoco")
from envs import go2_mujoco_env as g  # noqa: E402


def _env():
    return g.Go2MujocoEnv(render_mode=None, legs_only=True, randomize_domain=False,
                          use_curriculum=False, push_robots=False, gait_conditioned=False)


def test_physical_mirror_of_one_step():
    # Same stand, mirrored action -> mirrored joints and gravity (cmd 0, no prior).
    a = np.random.default_rng(3).uniform(-0.5, 0.5, 12).astype(np.float32)
    ea, eb = _env(), _env()
    ea.reset(seed=0)
    eb.reset(seed=0)
    ea.cmd[:] = 0.0
    eb.cmd[:] = 0.0
    for e in (ea, eb):
        e._trot_prior_offset = lambda: np.zeros(12, dtype=np.float32)
    oa = ob = None
    for _ in range(5):
        oa, *_ = ea.step(a)
        ob, *_ = eb.step(m.mirror_action(a))
    mo = m.mirror_obs(oa)
    np.testing.assert_allclose(mo[3:6], ob[3:6], atol=2e-2)      # gravity
    np.testing.assert_allclose(mo[9:21], ob[9:21], atol=3e-2)    # joint pos


def test_stacked_history_mirror():
    x = np.random.default_rng(4).normal(size=(3, 5 * 54))
    y = m.mirror_stacked_obs(x, 54)
    np.testing.assert_allclose(m.mirror_stacked_obs(y, 54), x)
    np.testing.assert_allclose(y[:, 54:108], m.mirror_obs(x[:, 54:108]))
    np.testing.assert_allclose(m.mirror_privileged_lin_vel(np.array([1.0, 2.0, 3.0])), [1.0, -2.0, 3.0])
