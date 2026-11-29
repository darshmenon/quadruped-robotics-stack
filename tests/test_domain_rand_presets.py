import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
import domain_rand_presets as dr  # noqa: E402

ENV_SRC = open(os.path.join(os.path.dirname(__file__), "..", "training", "envs", "go2_mujoco_env.py")).read()


def test_every_variable_is_one_the_env_reads():
    read = set(re.findall(r"GO2_[A-Z_0-9]+", ENV_SRC))
    for name, vars_ in dr.PRESETS.items():
        assert set(vars_) <= read, (name, set(vars_) - read)


def test_default_is_empty_and_leaves_environment_alone():
    env = {"A": "1"}
    assert dr.apply("default", env) == {} and env == {"A": "1"}


def test_apply_keeps_existing_unless_forced():
    env = {"GO2_PUSH_VEL": "0.9"}
    dr.apply("mild", env)
    assert env["GO2_PUSH_VEL"] == "0.9" and env["GO2_KP_MAX"] == "3.0"
    dr.apply("mild", env, force=True)
    assert env["GO2_PUSH_VEL"] == "0.3"


def test_ranges_are_ordered_and_harsh_exceeds_mild():
    for name in ("none", "mild", "harsh"):
        for k in ("GO2_FRIC_RANGE", "GO2_MASS_RANGE"):
            lo, hi = map(float, dr.PRESETS[name][k].split(","))
            assert lo <= hi
    m, h = dr.PRESETS["mild"], dr.PRESETS["harsh"]
    assert float(h["GO2_PUSH_VEL"]) > float(m["GO2_PUSH_VEL"]) and float(h["GO2_KP_MAX"]) > float(m["GO2_KP_MAX"])


def test_unknown_preset_and_exports():
    with pytest.raises(KeyError):
        dr.env_for("wild")
    assert "export GO2_RAND_LAT=1" in dr.shell_exports("harsh")
