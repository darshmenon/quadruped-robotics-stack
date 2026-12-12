import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from benchmark_gazebo import steer_error  # noqa: E402


def test_default_is_heading_hold_only():
    assert steer_error(3.0, 2.0, 0.2, 0.0, 0.0, 0.0) == pytest.approx(-0.2)
    assert steer_error(3.0, 2.0, 0.0, 0.0, 0.0, 0.0) == pytest.approx(0.0)


def test_cross_track_turns_back_to_the_line():
    assert steer_error(2.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.8) < 0     # left of the line: turn right
    assert steer_error(2.0, -0.5, 0.0, 0.0, 0.0, 0.0, 0.8) > 0    # right of the line: turn left


def test_offset_is_measured_in_the_start_frame():
    yaw0 = math.pi / 2                       # facing +y, so -x is left
    assert steer_error(-0.5, 2.0, yaw0, 0.0, 0.0, yaw0, 0.8) < 0
    assert steer_error(0.0, 2.0, yaw0, 0.0, 0.0, yaw0, 0.8) == pytest.approx(0.0)


def test_correction_never_exceeds_quarter_turn():
    assert abs(steer_error(1.0, 100.0, 0.0, 0.0, 0.0, 0.0, 5.0)) < math.pi / 2
