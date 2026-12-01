#!/usr/bin/env python3
"""Per-trial health report for NMPC Gazebo benchmark runs, from the CSV and the run logs.

    python3 scripts/sim_run_report.py --csv docs/data/gazebo_benchmark.csv --log run.log

--log is the benchmark's stdout; its "domain N" lines map each trial to training/logs/run_logs/bench_nmpc_{gz,plan}_N.log.
Per trial it prints the outcome, the planner and driver health counted from those logs and the machine load:
  planner exit codes (-11 means a planner crash), "NMPC solving fail" and Ipopt status counts, foothold-outside-map
  warnings, torque clamp rate and peak torques (TORQSPLIT lines), and the load tag.
Exit code 1 when any trial shows a planner crash (exit -11 / -6).
"""
import argparse
import csv
import re
import sys
from pathlib import Path

RUNLOGS = Path(__file__).resolve().parents[1] / "training/logs/run_logs"
CRASH_CODES = ("-11", "-6")


def domains_from_log(text):
    return list(dict.fromkeys(re.findall(r"domain (\d+)", text)))


def planner_stats(text):
    """Counts from a bench_nmpc_plan log."""
    exits = re.findall(r"process has died \[pid \d+, exit code (-?\d+), cmd '[^']*?(global_body_planner_node|local_planner_node)", text)
    return dict(
        nmpc_fail=len(re.findall(r"NMPC solving fail", text)),
        ipopt=sorted(set(re.findall(r"ApplicationReturnStatus = (-?\d+)", text))),
        outside_map=len(re.findall(r"outside the map", text)),
        exits=[(node, code) for code, node in exits],
    )


def torque_stats(text):
    """Clamp rate and peak torques from TORQSPLIT lines of a bench_nmpc_gz log."""
    clamped = seen = 0
    peak_total = peak_fb = peak_ff = 0.0
    for m in re.finditer(r"TORQSPLIT .*peak ff\s+([\d.]+) fb\s+([\d.]+) total\s+([\d.]+) Nm, clamped (\d+)/(\d+)", text):
        peak_ff = max(peak_ff, float(m[1]))
        peak_fb = max(peak_fb, float(m[2]))
        peak_total = max(peak_total, float(m[3]))
        clamped += int(m[4])
        seen += int(m[5])
    return dict(clamp_pct=100.0 * clamped / seen if seen else None, peak_ff=peak_ff, peak_fb=peak_fb, peak_total=peak_total)


def crashed(stats):
    return any(code in CRASH_CODES for _, code in stats["exits"])


def read(path):
    try:
        return Path(path).read_text(errors="ignore")
    except OSError:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="benchmark CSV (one row per trial)")
    ap.add_argument("--log", required=True, help="benchmark stdout with the 'domain N' lines, in trial order")
    ap.add_argument("--runlogs", default=str(RUNLOGS))
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(a.csv)))
    doms = domains_from_log(read(a.log))
    if len(doms) != len(rows):
        print(f"note: {len(rows)} CSV rows but {len(doms)} domains in the log; pairing in order up to the shorter", file=sys.stderr)
    bad = 0
    print(f"{'trial':>5} {'dom':>4} {'reach':>5} {'fell':>4} {'dist':>5} {'load':>5} {'nmpc_fail':>9} {'ipopt':>6} {'out_map':>7} "
          f"{'clamp%':>7} {'pk_Nm':>6}  planner exits")
    for r, d in zip(rows, doms):
        ps = planner_stats(read(Path(a.runlogs) / f"bench_nmpc_plan_{d}.log"))
        ts = torque_stats(read(Path(a.runlogs) / f"bench_nmpc_gz_{d}.log"))
        cp = f"{ts['clamp_pct']:.3f}" if ts["clamp_pct"] is not None else "-"
        flag = "  <-- PLANNER CRASH" if crashed(ps) else ""
        exits = " ".join(n.split("_")[0] + ":" + c for n, c in ps["exits"]) or "-"
        bad += crashed(ps)
        print(f"{r.get('trial', ''):>5} {d:>4} {r['reached']:>5} {r['fell']:>4} {r.get('dist_m', ''):>5} {r.get('load_max', ''):>5} "
              f"{ps['nmpc_fail']:>9} {','.join(ps['ipopt']) or '-':>6} {ps['outside_map']:>7} {cp:>7} {ts['peak_total']:>6.0f}  "
              f"{exits}{flag}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
