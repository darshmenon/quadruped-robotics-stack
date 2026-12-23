import csv, importlib.util, pathlib
spec = importlib.util.spec_from_file_location("msr", pathlib.Path(__file__).parents[1] / "scripts" / "multi_seed_reach_report.py")
msr = importlib.util.module_from_spec(spec); spec.loader.exec_module(msr)


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["ep", "seed", "tx", "ty", "tz", "final", "fell", "speed", "pitch", "roll"])
        for i, (tx, ty, fin, fell, sp) in enumerate(rows):
            w.writerow([i, 900 + i, tx, ty, 0, fin, fell, sp, 0, 0])


def test_stats_and_verdict(tmp_path):
    good = [(0.3, 0.3, 0.04, 0, 0.4)] * 10
    bad = [(0.3, 0.3, 0.5, 0, 0.4)] * 4 + [(0.5, 0.0, 0.05, 0, 0.4)] * 6
    for n, r in (("g1", good), ("g2", good), ("b1", bad), ("b2", bad)):
        write(tmp_path / f"{n}.csv", r)
    s = msr.stats(msr.load(tmp_path / "b1.csv"))
    assert s["misses"] == 4 and s["reg_n"] == 4 and s["reg_ok"] == 0 and not s["v3"]
    new = [msr.stats(msr.load(tmp_path / f"{n}.csv")) for n in ("g1", "g2", "g1")]
    base = [s, s]
    assert msr.fix_verdict(new, base)[-1] == "VERDICT: PASS"
    assert msr.fix_verdict(base, new)[-1].startswith("VERDICT: NOT")


def test_missing_returns_2(tmp_path):
    assert msr.main([str(tmp_path / "nope.csv")]) == 2
