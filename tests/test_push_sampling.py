import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
pytest.importorskip("mujoco")
from envs import go2_mujoco_env as g  # noqa: E402


def _angles(n, **kw):
    rng = np.random.default_rng(0)
    return np.array([g.push_velocity(rng, 0.6, **kw)[2] for _ in range(n)])


def test_world_mode_is_square_and_matches_old_distribution():
    rng = np.random.default_rng(1)
    v = np.array([g.push_velocity(rng, 0.5, 0.0)[:2] for _ in range(2000)])
    assert np.abs(v).max() <= 0.5 and np.abs(v).max() > 0.45


def test_robot_mode_is_a_disc_and_follows_yaw():
    rng = np.random.default_rng(2)
    for yaw in (0.0, 1.0, -2.0):
        out = [g.push_velocity(rng, 0.6, yaw, "robot") for _ in range(500)]
        assert max(np.hypot(dx, dy) for dx, dy, _ in out) <= 0.6 + 1e-9
        # robot frame angle = world angle minus yaw
        for dx, dy, ang in out[:50]:
            back = (np.degrees(np.arctan2(dy, dx)) - np.degrees(yaw)) % 360.0
            assert abs(((back - ang + 180) % 360) - 180) < 1e-6


def test_focus_puts_the_requested_share_near_the_angle():
    a = _angles(4000, yaw=0.7, mode="robot", focus_deg=270.0, focus_frac=0.4)
    near = (np.abs(((a - 270.0 + 180) % 360) - 180) <= 22.5).mean()
    assert 0.40 < near < 0.52    # 0.4 focused plus the uniform share of a 45 deg wedge (0.6 * 1/8)


def test_no_focus_is_uniform_in_angle():
    a = _angles(4000, yaw=0.0, mode="robot", focus_frac=0.0)
    near = (np.abs(((a - 270.0 + 180) % 360) - 180) <= 22.5).mean()
    assert 0.10 < near < 0.15


def test_env_default_still_world_square(monkeypatch):
    assert g.PUSH_MODE == "world"
