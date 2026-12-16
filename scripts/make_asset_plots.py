#!/usr/bin/env python3
"""Render the figures in assets/plots from docs/data/*.csv (MuJoCo results only).

    python3 scripts/make_asset_plots.py [--out assets/plots]
"""
import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DATA = Path(__file__).resolve().parents[1] / "docs/data"
COL = {"go2_walk_lat2": "#2a6f97", "mujoco_robust3": "#e09f3e", "mujoco_robust4": "#c1403d"}
NAME = {"go2_walk_lat2": "lat2 (default)", "mujoco_robust3": "robust3", "mujoco_robust4": "robust4"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def rows(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out / name, dpi=140)
    plt.close(fig)


def friction(out):
    fr = [r for r in rows("friction_sweep.csv") if r["family"] == "friction"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in COL:
        R = sorted([r for r in fr if r["model"].split("/")[-2] == m], key=lambda r: float(r["level"].rstrip("x")))
        ax.plot([float(r["level"].rstrip("x")) for r in R], [100 * float(r["vx_vs_baseline"]) for r in R], "o-", color=COL[m], label=NAME[m])
    ax.axhline(100, color="#999", lw=.8, ls="--")
    ax.set_xlabel("floor friction (x normal)"); ax.set_ylabel("speed (% of own normal speed)"); ax.legend(frameon=False)
    ax.set_title("Slippery floor: nobody falls, robust4 stops walking\n(MuJoCo, flat, 30 episodes per point, 0 falls in every cell)", fontsize=11)
    save(fig, out, "friction_speed.png")


def push_timing(out):
    pt = rows("push_timing.csv")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m in ("go2_walk_lat2", "mujoco_robust4"):
        xs = sorted({int(r["warmup_steps"]) for r in pt})
        ys = []
        for w in xs:
            R = [r for r in pt if r["model"] == m and int(r["warmup_steps"]) == w]
            ys.append(100 * sum(int(r["fell"]) for r in R) / len(R))
        ax.plot([w * 0.02 for w in xs], ys, "o-", color=COL[m], label=NAME[m])
    ax.set_xlabel("earliest push time in the window (s; push lands within 0.5 s after)"); ax.set_ylabel("falls (%) of 96 pushes"); ax.legend(frameon=False)
    ax.set_title("robust4 falls more the later it is pushed\n(MuJoCo, 0.6 m/s push, 8 directions x 12 seeds)", fontsize=11)
    save(fig, out, "push_timing.png")


def push_strength(out):
    pm = rows("push_map.csv")
    sp, w = [0.3, 0.45, 0.6], 0.26
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for i, m in enumerate(COL):
        v = [100 * np.mean([int(r["fell"]) for r in pm if r["model"] == m and float(r["speed"]) == s]) for s in sp]
        ax.bar(np.arange(3) + (i - 1) * w, v, w, color=COL[m], label=NAME[m])
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{s} m/s" for s in sp]); ax.set_ylabel("falls (%) of 96 pushes"); ax.legend(frameon=False)
    ax.set_title("Falls by push strength (all 8 directions pooled)\n(MuJoCo, one push per episode, flat ground)", fontsize=11)
    save(fig, out, "push_strength.png")


def push_direction(out):
    pm = [r for r in rows("push_map.csv") if float(r["speed"]) == 0.6]
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="polar")
    for m in COL:
        d = sorted({float(r["direction"]) for r in pm})
        v = [100 * np.mean([int(r["fell"]) for r in pm if r["model"] == m and float(r["direction"]) == x]) for x in d]
        ax.plot(np.radians(d + [d[0]]), v + [v[0]], "o-", color=COL[m], label=NAME[m])
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_title("Falls (%) by push direction, 0.6 m/s\n(0 deg = push forward, 90 = left; 12 pushes per point)", fontsize=11)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.32, 1.12))
    save(fig, out, "push_direction.png")


def speed_tracking(out):
    raw = sorted((float(r["cmd"]), float(r["vx"])) for r in rows("walk_tracking_lat2_widecmd.csv"))
    fix = rows("speed_rescale_check.csv")
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 0.6], [0, 0.6], color="#999", ls="--", lw=.8, label="perfect tracking")
    ax.plot(*zip(*raw), "o-", color=COL["mujoco_robust4"], label="raw command")
    ax.plot([float(r["target_vx"]) for r in fix], [float(r["achieved_vx"]) for r in fix], "s-", color=COL["go2_walk_lat2"], label="after rescale (x = target speed)")
    ax.set_xlabel("requested speed (m/s)"); ax.set_ylabel("achieved speed (m/s)"); ax.set_aspect("equal"); ax.legend(frameon=False)
    ax.set_title("lat2 speed tracking, raw vs rescaled command\n(MuJoCo, flat, 0 falls; rescale checked on 8 episodes per point)", fontsize=11)
    save(fig, out, "speed_tracking.png")


def stairs(out):
    sets = [("3 cm\nseeds 0-9", [r for r in rows("climber_eval.csv") if r["height_cm"] == "3"]),
            ("5 cm\nseeds 0-9", [r for r in rows("climber_eval.csv") if r["height_cm"] == "5"]),
            ("5 cm\nseeds 100-129", rows("climber_eval_5cm_30ep.csv"))]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (lab, R) in enumerate(sets):
        k, n = sum(int(r["reached_top"]) for r in R), len(R)
        lo, hi = wilson(k, n)
        ax.bar(i, 100 * k / n, color=COL["go2_walk_lat2"], width=.55)
        ax.errorbar(i, 100 * k / n, yerr=[[100 * (k / n - lo)], [100 * (hi - k / n)]], color="k", capsize=4)
        ax.text(i, 3, f"{k}/{n}", ha="center", color="w", fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in sets]); ax.set_ylim(0, 105); ax.set_ylabel("reached the top (%), 95% Wilson interval")
    ax.set_title("Stair climber with height scan (MuJoCo, four steps, 20 s)\n10 cm is not proven", fontsize=11)
    save(fig, out, "stair_climber.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "assets/plots"))
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (friction, push_timing, push_strength, push_direction, speed_tracking, stairs):
        f(out)
        print("wrote", f.__name__)


if __name__ == "__main__":
    main()
