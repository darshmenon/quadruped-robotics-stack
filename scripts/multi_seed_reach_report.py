#!/usr/bin/env python3
"""Offline report over compose_walk_reach.py --log-csv files (no sim, CPU only).

Per run: falls, stood still (speed < 0.06), misses (final > 0.3 m), reached share, mean final,
mean speed, in-region reach rate (|ty| > 0.23 and tx < 0.34), and the four v3 conditions.
Across runs: mean and min/max of each, so a mean is never shown without its miss count.

  multi_seed_reach_report.py run1.csv run2.csv ...            # plain multi-seed table
  multi_seed_reach_report.py --fix lat17.csv lat18.csv lat19.csv --base trot15.csv trot16.csv
      # verdict by the last section of docs/data/walk_reach_pass_rule.md
Assumption: "walking speed" is the mean of the per-episode speed column.
"""
import argparse, csv, os, sys

MISS, STILL, REACH, REG_Y, REG_X = 0.3, 0.06, 0.10, 0.23, 0.34


def load(path):
    with open(path) as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


def stats(rows):
    n = len(rows)
    inreg = [r for r in rows if abs(r["ty"]) > REG_Y and r["tx"] < REG_X]
    s = dict(n=n, falls=sum(r["fell"] > 0.5 for r in rows),
             still=sum(r["speed"] < STILL for r in rows),
             misses=sum(r["final"] > MISS for r in rows),
             final=sum(r["final"] for r in rows) / n, speed=sum(r["speed"] for r in rows) / n,
             reg_n=len(inreg), reg_ok=sum(r["final"] <= REACH for r in inreg))
    s["v3"] = s["falls"] <= 3 and s["still"] <= 2 and s["final"] <= REACH and s["speed"] >= 0.24
    return s


def line(name, s):
    return (f"{name:28s} n={s['n']:3d} falls={s['falls']:2d} still={s['still']:2d} misses={s['misses']:2d} "
            f"final={s['final']:.3f} speed={s['speed']:.2f} region={s['reg_ok']}/{s['reg_n']} "
            f"v3={'PASS' if s['v3'] else 'FAIL'}")


def summary(ss):
    m = lambda k: sum(s[k] for s in ss) / len(ss)
    rng = lambda k: f"{min(s[k] for s in ss):g}-{max(s[k] for s in ss):g}"
    return (f"runs={len(ss)} mean misses={m('misses'):.1f} (range {rng('misses')}) mean final={m('final'):.3f} "
            f"(range {rng('final')}) mean falls={m('falls'):.1f} v3 passes={sum(s['v3'] for s in ss)}/{len(ss)}")


def fix_verdict(new, base):
    reg_ok = sum(s["reg_ok"] for s in new); reg_n = sum(s["reg_n"] for s in new)
    c1 = sum(s["v3"] for s in new) >= 2
    drop = sum(s["misses"] for s in base) / len(base) - sum(s["misses"] for s in new) / len(new)
    c2 = drop >= 3
    rate = reg_ok / reg_n if reg_n else 0.0
    c3 = rate >= 0.8
    out = [f"(1) >=2 of {len(new)} new seeds pass v3: {sum(s['v3'] for s in new)} -> {c1}",
           f"(2) mean miss drop vs baseline >= 3: {drop:.1f} -> {c2}",
           f"(3) pooled in-region reach rate >= 80%: {reg_ok}/{reg_n} = {rate:.0%} -> {c3}"]
    fell = [i for i, s in enumerate(new) if s["falls"] > 3]
    if fell:
        out.append(f"runs with falls > 3 (count as fail): {fell}")
    out.append("VERDICT: " + ("PASS" if c1 and c2 and c3 else "NOT A PASS (no claim)"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--fix", nargs="+", help="new-seed CSVs for the lateral fix verdict")
    ap.add_argument("--base", nargs="+", help="baseline CSVs for --fix")
    a = ap.parse_args(argv)
    paths = (a.fix or []) + (a.base or []) + a.csv
    if not paths:
        ap.error("no CSV given")
    missing = [p for p in paths if not os.path.exists(p)]
    if missing:
        print("missing (queue not finished?):", *missing, sep="\n  "); return 2
    if a.fix:
        if not a.base:
            ap.error("--fix needs --base")
        new = [stats(load(p)) for p in a.fix]; base = [stats(load(p)) for p in a.base]
        for p, s in zip(a.fix, new): print(line(os.path.basename(p), s))
        print("baseline"); [print(line(os.path.basename(p), s)) for p, s in zip(a.base, base)]
        print("new:", summary(new)); print("base:", summary(base))
        print(*fix_verdict(new, base), sep="\n")
    else:
        ss = [stats(load(p)) for p in a.csv]
        for p, s in zip(a.csv, ss): print(line(os.path.basename(p), s))
        print(summary(ss))
    return 0


if __name__ == "__main__":
    sys.exit(main())
