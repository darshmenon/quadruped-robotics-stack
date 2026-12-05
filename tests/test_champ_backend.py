"""The CHAMP benchmark backend is a stub. These tests pin that it fails loudly and early, so it can never produce a row."""
import importlib.util
import pathlib
import sys

import pytest

spec = importlib.util.spec_from_file_location("benchmark_gazebo_champ", pathlib.Path(__file__).parents[1] / "scripts" / "benchmark_gazebo.py")
bg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bg)


def test_run_trial_champ_raises_before_launching_anything():
    # args=None: if run_trial touched args or started a process before raising, this would fail with another error.
    with pytest.raises(NotImplementedError) as e:
        bg.run_trial("champ", 0, None)
    msg = str(e.value)
    assert "ground-truth" in msg and "/cmd_vel" in msg and "launcher" in msg


def test_main_champ_exits_with_the_not_implemented_error(monkeypatch, tmp_path):
    csv = tmp_path / "out.csv"
    monkeypatch.setattr(sys, "argv", ["benchmark_gazebo.py", "--controller", "champ", "--csv", str(csv)])
    with pytest.raises(NotImplementedError):
        bg.main()
    assert not csv.exists()  # no row written for a backend that did not run


def test_champ_is_still_an_accepted_choice():
    # the flag must stay accepted so the stub error, not an argparse error, tells the user what is missing
    src = pathlib.Path(bg.__file__).read_text()
    assert 'choices=["nmpc", "rl", "champ", "both"]' in src
