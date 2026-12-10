"""The scaled trot prior shared by training and the Gazebo bridge."""
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "training"))
env = pytest.importorskip("envs.go2_mujoco_env")

SWING = np.array([1.0, 0.0, 0.0, 1.0], np.float32)


def full_strength():
    off = np.zeros(12, np.float32)
    off[4:8] = env.TROT_THIGH_SWING * (SWING - 0.5)
    off[8:12] = -env.TROT_CALF_LIFT * SWING
    return off


def test_matches_the_unscaled_prior_at_full_speed_without_yaw():
    np.testing.assert_allclose(env.wide_trot_offset((env.PRIOR_FULL_SPEED, 0.0, 0.0), SWING), full_strength(), rtol=1e-6)


def test_stopped_command_adds_nothing():
    assert not env.wide_trot_offset((0.0, 0.0, 0.0), SWING).any()


def test_turning_strides_the_sides_in_opposite_directions():
    off = env.wide_trot_offset((0.0, 0.0, 0.3), np.ones(4, np.float32))
    assert off[4] == pytest.approx(-off[5]) and off[4] != 0.0


def test_the_bridge_and_the_benchmark_expose_the_option():
    assert "wide_trot_offset(self._policy_cmd()" in (ROOT / "scripts" / "rl_cmd_vel_go2_gz.py").read_text()
    assert '"--rl-scale-prior"' in (ROOT / "scripts" / "benchmark_gazebo.py").read_text()
