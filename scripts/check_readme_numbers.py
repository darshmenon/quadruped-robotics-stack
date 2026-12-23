#!/usr/bin/env python3
"""Check README claims that cite docs/data against those files.

    python3 scripts/check_readme_numbers.py
    python3 scripts/check_readme_numbers.py --readme README.md --data docs/data

Every docs/data/*.csv named in the README must have a checker here. A stated
count or speed that does not match the file is an error. Exits 1 on any error.
"""
import argparse
import csv
import re
import sys
from pathlib import Path


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def cited(text):
    return set(re.findall(r"docs/data/[\w./-]+\.csv", text))


def _nums(cell):
    return [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", cell)]


def check_walk_tracking(text, data):
    """The trot-prior table and the 0% fall claim."""
    err = []
    m = re.search(
        r"\|\s*Command vx \(m/s\)\s*\|([^\n]+)\n\|[^\n]+\n\|\s*Achieved vx \(m/s\)\s*\|([^\n]+)",
        text)
    if not m:
        return ["walk_tracking.csv: README speed table not found"]
    cmds, ach = _nums(m.group(1)), _nums(m.group(2))
    if len(cmds) != len(ach):
        return [f"walk_tracking.csv: table has {len(cmds)} commands and {len(ach)} speeds"]
    rs = rows(data / "walk_tracking.csv")
    by_cmd = {round(float(r["cmd"]), 2): r for r in rs}
    for cmd, stated in zip(cmds, ach):
        r = by_cmd.get(round(cmd, 2))
        if r is None:
            err.append(f"walk_tracking.csv: no row for command {cmd}")
            continue
        got = round(float(r["vx"]), 2)
        if abs(got - stated) > 0.001:
            err.append(f"walk_tracking.csv: command {cmd} README says {stated:.2f}, file has {got:.2f}")
        if float(r["fall_pct"]) != 0.0:
            err.append(f"walk_tracking.csv: command {cmd} fall rate is {r['fall_pct']}, README says 0%")
    if "0% falls" not in text:
        err.append("walk_tracking.csv: README does not say 0% falls")
    return err


def check_walk_tracking_lat2(text, data):
    """lat2 barely moves at 0.1, overshoots 0.2-0.5, and does not fall. The 0.32 figure is a different run."""
    err = []
    rs = {round(float(r["cmd"]), 2): r for r in rows(data / "walk_tracking_lat2.csv")}
    low = rs.get(0.1)
    if low is None:
        return ["walk_tracking_lat2.csv: no 0.1 m/s row"]
    vx = float(low["vx"])
    if vx >= 0.1:
        err.append(f"walk_tracking_lat2.csv: 0.1 command achieved {vx:.3f}, README says it barely moves")
    if abs(vx - 0.32) < 0.05:
        err.append(f"walk_tracking_lat2.csv: 0.1 command achieved {vx:.3f}, but README says 0.32 was not reproduced")
    for cmd in (0.2, 0.3, 0.4, 0.5):
        r = rs.get(cmd)
        if r is None:
            err.append(f"walk_tracking_lat2.csv: no {cmd} m/s row")
            continue
        if float(r["vx"]) <= cmd:
            err.append(f"walk_tracking_lat2.csv: command {cmd} achieved {float(r['vx']):.3f}, README says faster than commanded")
        if float(r["fall_pct"]) != 0.0:
            err.append(f"walk_tracking_lat2.csv: command {cmd} fall rate is {r['fall_pct']}, README says 0%")
    if float(low["fall_pct"]) != 0.0:
        err.append(f"walk_tracking_lat2.csv: 0.1 command fall rate is {low['fall_pct']}, README says 0%")
    return err


def _group(path, height, variant=None):
    out = []
    for r in rows(path):
        if r.get("height_cm") != str(height):
            continue
        if variant is not None and r.get("variant", "") != variant:
            continue
        out.append(r)
    return out


def _count(group, col):
    return sum(int(float(r[col])) for r in group)


def check_climber(text, data):
    err = []
    claims = [
        (r"10 of 10 episodes reach the top, 0 falls, 0 stalls",
         data / "climber_eval.csv", "3", "", 10, 10, 0, 0),
        (r"8 of 10 episodes reach the top \(seeds 0-9, 1 fall, 1 stall\)",
         data / "climber_eval.csv", "5", "", 8, 10, 1, 1),
        (r"26 of 30 \(seeds 100-129, 1 fall, 3 stalls\)",
         data / "climber_eval_5cm_30ep.csv", "5", None, 26, 30, 1, 3),
        (r"reaches the top in only 3 of 10",
         data / "climber_eval_first_run_5cm_vecnorm_h05.csv", "5", "", 3, 10, None, None),
    ]
    for pattern, path, height, variant, top, n, falls, stalls in claims:
        if not re.search(pattern, text):
            err.append(f"{path.name}: README claim not found ({pattern})")
            continue
        group = _group(path, height, variant)
        if len(group) != n:
            err.append(f"{path.name}: height {height} has {len(group)} rows, README says {n}")
            continue
        got_top = _count(group, "reached_top")
        if got_top != top:
            err.append(f"{path.name}: reached top {got_top}/{n}, README says {top}/{n}")
        if falls is not None and _count(group, "fell") != falls:
            err.append(f"{path.name}: falls {_count(group, 'fell')}, README says {falls}")
        if stalls is not None and _count(group, "stalled") != stalls:
            err.append(f"{path.name}: stalls {_count(group, 'stalled')}, README says {stalls}")
    return err


# filename -> checker. A citation with no entry is an error.
CHECKERS = {
    "walk_tracking.csv": check_walk_tracking,
    "walk_tracking_lat2.csv": check_walk_tracking_lat2,
    "climber_eval.csv": check_climber,
    "climber_eval_5cm_30ep.csv": check_climber,
    "climber_eval_first_run_5cm_vecnorm_h05.csv": check_climber,
}


def check(text, data):
    """Return a list of mismatch strings. Empty means the README matches the files."""
    data = Path(data)
    err = []
    names = cited(text)
    unknown = sorted(n for n in names if Path(n).name not in CHECKERS)
    for n in unknown:
        err.append(f"{n}: cited in the README but this script does not check it")
    ran = set()
    for name in sorted({Path(n).name for n in names if Path(n).name in CHECKERS}):
        fn = CHECKERS[name]
        if fn in ran:
            continue
        ran.add(fn)
        missing = [p for p in CHECKERS if CHECKERS[p] is fn and not (data / p).exists()]
        if missing:
            err.append("missing " + ", ".join(missing))
            continue
        err.extend(fn(text, data))
    return err


def read_claims(readme):
    """README text plus docs/REFERENCE.md (the sections moved out of the README) when it sits next to it."""
    text = readme.read_text()
    ref = readme.parent / "docs" / "REFERENCE.md"
    return text + "\n" + ref.read_text() if ref.exists() else text


def main(argv=None):
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", default=str(root / "README.md"))
    ap.add_argument("--data", default=str(root / "docs/data"))
    a = ap.parse_args(argv)
    err = check(read_claims(Path(a.readme)), a.data)
    if err:
        print("\n".join(err))
        return 1
    print(f"README numbers match {a.data}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
