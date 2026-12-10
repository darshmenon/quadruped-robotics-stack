"""RL swing and gain options of the Gazebo benchmark: defaults must reproduce the recorded runs, overrides must reach the commands."""
import argparse
import ast
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("benchmark_gazebo_gains", ROOT / "scripts" / "benchmark_gazebo.py")
bg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bg)


def args(**kw):
    d = dict(rl_p_gain=20.0, rl_d_gain=1.0, rl_prior_swing=None, model="m.zip")
    d.update(kw)
    return argparse.Namespace(**d)


def test_default_gains_are_what_every_recorded_run_used():
    assert bg.rl_launch_gains(args()) == "p_gain:=20 d_gain:=1"


def test_gain_override_reaches_the_launch_arguments():
    assert bg.rl_launch_gains(args(rl_p_gain=30.0, rl_d_gain=1.5)) == "p_gain:=30 d_gain:=1.5"


def test_default_policy_command_has_no_swing_flag():
    cmd = bg.rl_policy_command(args())
    assert "--prior-swing" not in cmd and cmd.endswith("--model m.zip") and "--gyro-scale 1.0 --yaw-fb 0.0" in cmd


def test_swing_override_reaches_the_policy_command():
    assert "--prior-swing -0.4" in bg.rl_policy_command(args(rl_prior_swing=-0.4))


def test_cli_defaults_match(monkeypatch):
    src = (ROOT / "scripts" / "benchmark_gazebo.py").read_text()
    for flag, default in (("--rl-p-gain", 20.0), ("--rl-d-gain", 1.0), ("--rl-prior-swing", None)):
        assert f'"{flag}", type=float, default={default}' in src


def test_policy_node_uses_prior_swing_and_defaults_to_training_value():
    src = (ROOT / "scripts" / "rl_cmd_vel_go2_gz.py").read_text()
    ast.parse(src)
    assert "self.prior_swing = TROT_THIGH_SWING if prior_swing is None" in src
    assert "target[4:8] += self.prior_swing *" in src and "target[4:8] += TROT_THIGH_SWING" not in src
    assert '"--prior-swing", type=float, default=None' in src


def test_flight_recorder_command_uses_the_benchmark_fall_rule():
    cmd = bg.flight_recorder_command(argparse.Namespace(fall_z=0.12), 181, 0.1)
    assert cmd.endswith("--tag dom181 --ground-z 0.1 --fall-z 0.12") and "flight_recorder_go2.py" in cmd


def test_flight_recorder_flag_is_off_by_default():
    src = (ROOT / "scripts" / "benchmark_gazebo.py").read_text()
    assert '"--flight-recorder", action="store_true"' in src
