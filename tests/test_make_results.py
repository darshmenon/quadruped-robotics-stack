import csv
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("make_results", ROOT / "scripts" / "make_results.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)


def test_real_data_numbers_match_the_documented_claims():
    text = mr.render(ROOT / "docs/data")
    assert "| 26/30 (" in text and "climber_eval_5cm_30ep.csv" in text   # README: 26 of 30
    assert "NMPC, 10 single runs (2026-11-22): reached 5 m goal | 10/10" in text
    assert "4.8-7.7 before each run" in text
    assert "0.19" in text and "0.35" in text                              # trot-prior tracking table


def test_wilson_matches_the_protocol_table():
    lo, hi = mr.wilson(0, 13)
    assert abs(100 * hi - 22.8) < 0.1
    lo, hi = mr.wilson(1, 30)
    assert abs(100 * lo - 0.6) < 0.1 and abs(100 * hi - 16.7) < 0.1


def test_missing_files_are_skipped_and_main_writes(tmp_path):
    out = tmp_path / "R.md"
    assert mr.main(["--data", str(tmp_path), "--out", str(out)]) == 0
    assert out.read_text().startswith("# Results")


def test_summary_row_counts_come_from_the_csv(tmp_path):
    p = tmp_path / "climber_eval.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["height_cm", "variant", "seed", "steps", "terminated", "stalled", "fell", "max_x", "steps_cleared", "reached_top", "ep_len_s"])
        for s in range(4):
            w.writerow([5, "", s, 1000, 0, 0 if s else 1, 0, 5.0, 4, 1 if s else 0, 20.0])
    text = mr.render(tmp_path)
    assert "| 3/4 (" in text and "stalls 1" in text
