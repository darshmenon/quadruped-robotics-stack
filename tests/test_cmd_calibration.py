"""Speed command calibration: the table is inverted correctly and never extrapolates."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("cmd_calibration", ROOT / "training" / "cmd_calibration.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def sweep(tmp_path, rows):
    p = tmp_path / "sweep.csv"
    p.write_text("cmd,wz,vx\n" + "".join(f"{c},{w},{v}\n" for c, w, v in rows))
    return p


def test_inverts_the_measured_speeds(tmp_path):
    t = cc.load_table(sweep(tmp_path, [(0.2, 0.0, 0.25), (0.4, 0.0, 0.5), (0.4, 0.5, 0.1)]))
    assert cc.calibrated(0.25, t) == pytest.approx(0.2)
    assert cc.calibrated(0.375, t) == pytest.approx(0.3)


def test_holds_the_largest_command_and_passes_zero_and_reverse(tmp_path):
    t = cc.load_table(sweep(tmp_path, [(0.2, 0.0, 0.25)]))
    assert cc.calibrated(1.0, t) == pytest.approx(0.2)
    assert cc.calibrated(0.0, t) == 0.0 and cc.calibrated(-0.3, t) == -0.3


def test_rejects_a_table_that_cannot_be_inverted(tmp_path):
    with pytest.raises(ValueError):
        cc.load_table(sweep(tmp_path, [(0.2, 0.0, 0.3), (0.3, 0.0, 0.2)]))


def test_stand_hold_keeps_the_old_rule_unless_turning_is_allowed():
    assert cc.holds_stand((0.0, 0.0, 0.4), 0.05, can_turn=False)
    assert not cc.holds_stand((0.0, 0.0, -0.4), 0.05, can_turn=True)
    assert cc.holds_stand((0.0, 0.2, 0.0), 0.05, can_turn=True)
    assert not cc.holds_stand((0.2, 0.0, 0.0), 0.05, can_turn=False)
