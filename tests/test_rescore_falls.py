"""Acceptance tests for the ground-relative fall rule and the re-score of recorded NMPC runs.

Written before scripts/rescore_falls.py. The expected counts are the ones docs/BENCHMARK_PROTOCOL.md section 8
derives by hand from the recorded min_z, so the script must reproduce them (it is a check on that table).
"""
import csv
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bg = _load("benchmark_gazebo_mod", "scripts/benchmark_gazebo.py")
rs = _load("rescore_falls_mod", "scripts/rescore_falls.py")


def test_has_fallen_is_ground_relative():
    # big_flat surface is at z=0.1: base z 0.16 is only 0.06 m up, so fallen at fall_z 0.12.
    assert bg.has_fallen(0.16, 0.1, 0.12)
    # the same z on a ground-0 world is a standing robot.
    assert not bg.has_fallen(0.16, 0.0, 0.12)
    # the old absolute rule (z < 0.12) would have missed the first case.
    assert not (0.16 < 0.12)
    # boundary: exactly fall_z above ground is not fallen.
    assert not bg.has_fallen(0.22, 0.1, 0.12 - 1e-9)


def test_rescore_reproduces_protocol_table():
    res = rs.rescore_recorded(ROOT / "docs/data")
    assert res["replication20"] == (1, 20)
    assert res["light10"] == (0, 10)
    assert res["heavy10"] == (1, 10)
    assert res["original3"] == (0, 3)
    assert res["light10_plus_rep20"] == (1, 30)


def test_flagged_rows_are_the_two_documented_ones():
    flagged = rs.flagged_rows(ROOT / "docs/data")
    assert sorted((f["file"], f["row"]) for f in flagged) == [
        ("gazebo_benchmark.csv", 11), ("gazebo_benchmark_nmpc_rep2.csv", 18)]
    assert all(not f["recorded_fell"] for f in flagged)


def test_exit_code_is_one_when_a_recorded_nonfall_is_flagged():
    assert rs.main(["--data", str(ROOT / "docs/data")]) == 1


def test_exit_code_zero_on_clean_data(tmp_path):
    p = tmp_path / "gazebo_benchmark.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["controller", "trial", "reached", "fell", "time_s", "dist_m", "mean_speed", "max_lateral_m",
                    "final_lateral_m", "heading_change_deg", "min_z", "path_m", "sim_s", "wall_s"])
        for k in range(3):
            w.writerow(["nmpc", k + 1, 1, 0, 7.6, 4.75, 0.627, 0.01, 0, 0, 0.37, 4.77, 11, 50])
    assert rs.main(["--data", str(tmp_path)]) == 0
