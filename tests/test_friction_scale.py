"""The friction scale must reach the foot-floor contact, also below 1.0 (MuJoCo takes the larger of the two geoms)."""
import importlib
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "training"))
mujoco = pytest.importorskip("mujoco")
from envs.go2_mujoco_env import Go2MujocoEnv  # noqa: E402


def _foot_floor_mu(env):
    for _ in range(40):
        mujoco.mj_step(env.model, env.data)
    mus = [env.data.contact[i].friction[0] for i in range(env.data.ncon)
           if env._floor_geom_id in (env.data.contact[i].geom1, env.data.contact[i].geom2)]
    assert mus, "no floor contact"
    return mus


@pytest.mark.parametrize("scale", [0.2, 0.5, 1.0, 1.5])
def test_contact_friction_equals_requested_scale(scale):
    env = Go2MujocoEnv(randomize_domain=False, use_curriculum=False, legs_only=True)
    env.reset(seed=0)
    env.set_friction_scale(scale)
    mus = _foot_floor_mu(env)
    assert mus == pytest.approx([scale] * len(mus), rel=1e-6)


def test_scale_does_not_compound():
    env = Go2MujocoEnv(randomize_domain=False, use_curriculum=False, legs_only=True)
    env.set_friction_scale(0.5)
    env.set_friction_scale(0.5)
    assert env.model.geom_friction[env._floor_geom_id][0] == pytest.approx(0.5)


@pytest.mark.parametrize("module,cls", [("go2_mujoco_agility_env", "Go2MujocoAgilityEnv"),
                                        ("go2_mujoco_recovery_env", "Go2MujocoRecoveryEnv")])
def test_domain_rand_scales_every_geom(module, cls):
    env = getattr(importlib.import_module("envs." + module), cls)(randomize_domain=True)
    env.reset(seed=0)
    ratio = env.model.geom_friction[:, 0] / env._base_geom_friction[:, 0]
    assert ratio == pytest.approx([ratio[0]] * len(ratio))
    assert 0.7 <= ratio[0] <= 1.3
