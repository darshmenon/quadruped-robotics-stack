"""Opt-in potential-based reach shaping: pays distance change, not distance level."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
pytest.importorskip("mujoco")
from envs import go2_mujoco_env as g  # noqa: E402


def _env():
    return g.Go2MujocoEnv(render_mode=None, legs_only=False, randomize_domain=False,
                          use_curriculum=False, push_robots=False)


def test_off_by_default():
    env = _env()
    env.reset()
    _, comp = env._compute_reward(np.zeros(env.action_space.shape[0], dtype=np.float32))
    assert "reach_delta" not in comp


def test_delta_pays_change_only(monkeypatch):
    monkeypatch.setattr(g, "REACH_DELTA", True)
    env = _env()
    env.reset()
    act = np.zeros(env.action_space.shape[0], dtype=np.float32)
    _, c0 = env._compute_reward(act)           # first call: no previous distance
    assert c0["reach_delta"] == 0.0
    _, c1 = env._compute_reward(act)           # same pose, same target: level costs nothing
    assert abs(c1["reach_delta"]) < 1e-6
    ee = env.data.sensor("ee_pos").data.astype(np.float32)
    env.reach_target = env.reach_target + (env.reach_target - ee) * 0.0  # same value, new array
    env._prev_reach = (env.reach_target.copy(), float(np.linalg.norm(env.reach_target - ee)) + 0.01)
    _, c2 = env._compute_reward(act)           # distance fell 0.01 m
    assert c2["reach_delta"] == pytest.approx(g.REACH_DELTA_WEIGHT * 0.01, rel=0.05)
    env.reach_target = env.reach_target + 0.1  # target jumps: no payout
    _, c3 = env._compute_reward(act)
    assert c3["reach_delta"] == 0.0


def test_reset_clears_previous_distance(monkeypatch):
    monkeypatch.setattr(g, "REACH_DELTA", True)
    env = _env()
    env.reset()
    env._compute_reward(np.zeros(env.action_space.shape[0], dtype=np.float32))
    assert env._prev_reach is not None
    env.reset()
    assert env._prev_reach is None
