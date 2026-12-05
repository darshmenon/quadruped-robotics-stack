#!/usr/bin/env python3
"""Re-score recorded NMPC benchmark rows under the ground-relative fall rule.

    python3 scripts/rescore_falls.py [--data docs/data] [--fall-z 0.12] [--ground-z 0.1]

The CSVs keep only the minimum base height (min_z), so a row is "flagged" when min_z - ground_z < fall_z, which is what
benchmark_gazebo.has_fallen would have said. A flag is not a confirmed fall: min_z cannot tell a collapse from a deep crouch.
Only NMPC rows are scored (all recorded on big_flat.sdf, surface at z=0.1). RL rows are another world and are skipped.

Exit code 1 when any row recorded as fell=0 is flagged, i.e. when a "0 falls" claim from those CSVs does not survive the rule.
"""
import argparse
import csv
import math
from pathlib import Path

# Row sets in gazebo_benchmark.csv, by data row (1-based), as listed in docs/BENCHMARKS.md.
SETS_IN_MAIN = {"original3": range(1, 4), "heavy10": range(7, 17), "light10": range(17, 27)}
THRESHOLDS = (0.08, 0.10, 0.12, 0.15)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_nmpc(path):
    """[(data_row, recorded_fell, min_z)] for the NMPC rows of one CSV."""
    out = []
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f), start=1):
            if r.get("controller") != "nmpc" or r.get("min_z", "") in ("", None):
                continue
            out.append((i, int(r["fell"]), float(r["min_z"])))
    return out


def _count(rows, ground_z, fall_z):
    return sum(1 for _, _, z in rows if z - ground_z < fall_z)


def rescore_recorded(data_dir, ground_z=0.1, fall_z=0.12):
    """{set name: (falls under the ground-relative rule, rows)}."""
    data_dir = Path(data_dir)
    res = {}
    main = data_dir / "gazebo_benchmark.csv"
    rep = data_dir / "gazebo_benchmark_nmpc_rep2.csv"
    rows_main = read_nmpc(main) if main.exists() else []
    for name, rng in SETS_IN_MAIN.items():
        sel = [r for r in rows_main if r[0] in rng]
        res[name] = (_count(sel, ground_z, fall_z), len(sel))
    rows_rep = read_nmpc(rep) if rep.exists() else []
    res["replication20"] = (_count(rows_rep, ground_z, fall_z), len(rows_rep))
    light = [r for r in rows_main if r[0] in SETS_IN_MAIN["light10"]]
    res["light10_plus_rep20"] = (_count(light + rows_rep, ground_z, fall_z), len(light) + len(rows_rep))
    return res


def flagged_rows(data_dir, ground_z=0.1, fall_z=0.12):
    out = []
    for p in sorted(Path(data_dir).glob("gazebo_benchmark*.csv")):
        for row, fell, z in read_nmpc(p):
            if z - ground_z < fall_z:
                out.append(dict(file=p.name, row=row, recorded_fell=bool(fell), min_z=z, above_ground=round(z - ground_z, 3)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "docs/data"))
    ap.add_argument("--fall-z", type=float, default=0.12)
    ap.add_argument("--ground-z", type=float, default=0.1)
    a = ap.parse_args(argv)
    res = rescore_recorded(a.data, a.ground_z, a.fall_z)
    print(f"ground-relative rule: z - {a.ground_z} < {a.fall_z}")
    print(f"{'set':22s} {'recorded falls':>15s} {'rescored falls':>15s}  Wilson 95% (rescored)")
    # recorded falls per set come from the fell column
    main_p = Path(a.data) / "gazebo_benchmark.csv"
    rep_p = Path(a.data) / "gazebo_benchmark_nmpc_rep2.csv"
    rm = read_nmpc(main_p) if main_p.exists() else []
    rr = read_nmpc(rep_p) if rep_p.exists() else []
    rec = {n: sum(f for i, f, _ in rm if i in rng) for n, rng in SETS_IN_MAIN.items()}
    rec["replication20"] = sum(f for _, f, _ in rr)
    rec["light10_plus_rep20"] = rec["light10"] + rec["replication20"]
    for name, (k, n) in res.items():
        lo, hi = wilson(k, n)
        print(f"{name:22s} {rec[name]:>9d}/{n:<5d} {k:>9d}/{n:<5d}  {100*lo:.1f}-{100*hi:.1f}%")
    print("\nthreshold sweep (falls / rows, same sets):")
    for t in THRESHOLDS:
        r = rescore_recorded(a.data, a.ground_z, t)
        print(f"  fall_z {t:.2f}: " + ", ".join(f"{n} {k}/{m}" for n, (k, m) in r.items()))
    flagged = flagged_rows(a.data, a.ground_z, a.fall_z)
    print("\nflagged rows (min_z too low under the rule; unconfirmed, only min height is recorded):")
    for f in flagged:
        print(f"  {f['file']} row {f['row']}: min_z {f['min_z']} ({f['above_ground']} m above ground), recorded fell={int(f['recorded_fell'])}")
    bad = [f for f in flagged if not f["recorded_fell"]]
    if bad:
        print(f"\nFAIL: {len(bad)} row(s) recorded as fell=0 are flagged; a '0 falls' claim from these CSVs does not hold under the rule")
        return 1
    print("\nOK: no row recorded as fell=0 is flagged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
