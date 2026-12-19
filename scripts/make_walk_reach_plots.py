"""Two light plots from existing data (no sim): walk_reach12 pass-rule results and lat2 speed tracking.
  /usr/bin/python3 scripts/make_walk_reach_plots.py
Numbers for the first plot are copied from docs/data/walk_reach_pass_rule.md (30 episodes, seeds 700-729, one seed each)."""
import csv, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
out = os.path.join(root, "assets", "plots"); os.makedirs(out, exist_ok=True)

runs = ["hold_seed12\n(baseline)", "walk_reach12", "lat2, arm held\n(diagnosis)"]
still, falls = [14, 12, 11], [2, 2, 2]
fig, ax = plt.subplots(figsize=(6, 3.6))
x = range(3); w = 0.38
ax.bar([i - w / 2 for i in x], still, w, label="stood still (< 0.06 m/s)", color="#4c78a8")
ax.bar([i + w / 2 for i in x], falls, w, label="fell", color="#e45756")
ax.axhline(7, color="#4c78a8", ls="--", lw=1); ax.text(2.45, 7.3, "pass limit 7", ha="right", fontsize=8, color="#4c78a8")
ax.set_xticks(list(x)); ax.set_xticklabels(runs, fontsize=8); ax.set_ylabel("episodes out of 30")
ax.set_title("Walk + reach, vx 0.4 m/s: standing still is the same with the arm held", fontsize=9)
ax.legend(fontsize=8, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(out, "walk_reach12_stand_still.png"), dpi=130); plt.close(fig)

rows = list(csv.DictReader(open(os.path.join(root, "docs", "data", "walk_tracking_lat2_widecmd.csv"))))
c = [float(r["cmd"]) for r in rows]; v = [float(r["vx"]) for r in rows]
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot([0, 0.55], [0, 0.55], color="grey", ls="--", lw=1, label="ideal")
ax.plot(c, v, "o-", color="#4c78a8", label="lat2 (MuJoCo, fixed trot, 8 episodes per point)")
ax.set_xlabel("commanded vx (m/s)"); ax.set_ylabel("measured vx (m/s)"); ax.set_title("lat2 speed tracking", fontsize=10)
ax.legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(out, "lat2_speed_tracking.png"), dpi=130); plt.close(fig)
print("wrote 2 plots")
