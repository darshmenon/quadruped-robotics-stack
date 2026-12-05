import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from envs.go2_mujoco_vision_env import Go2MujocoVisionEnv  # noqa: E402


@pytest.mark.parametrize("x,expected", [(0.0, False), (5.7, True), (-5.7, True)])
def test_leaving_the_height_field_truncates_instead_of_falling(x, expected):
    env = Go2MujocoVisionEnv(use_vision=False, randomize_domain=False, use_curriculum=False)
    env.reset(seed=0)
    env.data.qpos[0] = x
    env.data.qpos[2] = 0.42
    _, _, terminated, truncated, _ = env.step(np.zeros(env.action_space.shape, np.float32))
    assert (terminated, truncated) == (False, expected)
