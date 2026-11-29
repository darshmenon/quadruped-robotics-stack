"""Compare a MuJoCo and a Gazebo result of the same Go2 command ladder and flag what differs. Offline; runs nothing.

    python3 scripts/sim_parity_check.py --mujoco mj.csv --gazebo gz.csv --mj-config mj.json --gz-config gz.json [--out parity.json]

MuJoCo CSV: eval_tracking.py rows (cmd, episodes, falls, vx_mean, <group>_tau_peak, <group>_tau_at_limit_pct).
Gazebo CSV: benchmark_gazebo.py rows (cmd, reached, fell, mean_speed); one row per trial, `cmd` column needed.
Configs: JSON with kp, kd, mu, gait_hz and torque_limit {hip, thigh, calf} in Nm (any key may be missing: reported as
'unknown', never as a match). Every check is pass / fail / unknown; unknown is not counted as agreement.
Exit status 1 if any check fails. Simulation only: agreement here says nothing about hardware.
"""
import argparse
import csv
import json
import statistics
import sys

SPEED_TOL = 0.15  # fraction of command: relative speed gap allowed between simulators
FALL_TOL = 0.2    # absolute gap in fall fraction allowed
CFG_REL_TOL = 0.05


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def config_checks(mj, gz):
    out = []
    pairs = [("kp", mj.get("kp"), gz.get("kp")), ("kd", mj.get("kd"), gz.get("kd")),
             ("mu", mj.get("mu"), gz.get("mu")), ("gait_hz", mj.get("gait_hz"), gz.get("gait_hz"))]
    for g in ("hip", "thigh", "calf"):
        pairs.append((f"torque_limit_{g}", (mj.get("torque_limit") or {}).get(g), (gz.get("torque_limit") or {}).get(g)))
    for name, a, b in pairs:
        a, b = _f(a), _f(b)
        if a is None or b is None:
            out.append(dict(check=name, status="unknown", mujoco=a, gazebo=b))
        else:
            ok = abs(a - b) <= CFG_REL_TOL * max(abs(a), abs(b), 1e-9)
            out.append(dict(check=name, status="pass" if ok else "fail", mujoco=a, gazebo=b))
    return out


def per_command(mj_rows, gz_rows):
    mj, gz = {}, {}
    for r in mj_rows:
        mj[_f(r["cmd"])] = r
    for r in gz_rows:
        gz.setdefault(_f(r["cmd"]), []).append(r)
    out = []
    for cmd in sorted(set(mj) | set(gz)):
        m, g = mj.get(cmd), gz.get(cmd)
        if m is None or g is None:
            out.append(dict(check="ladder", cmd=cmd, status="unknown", note="command missing on one side"))
            continue
        mv = _f(m.get("vx_mean"))
        gv = statistics.mean(v for v in (_f(r.get("mean_speed")) for r in g) if v is not None) if any(_f(r.get("mean_speed")) is not None for r in g) else None
        mfall = _f(m.get("falls")) / max(_f(m.get("episodes")) or 1, 1) if _f(m.get("falls")) is not None else None
        gfall = sum(_f(r.get("fell")) or 0 for r in g) / len(g)
        speed = "unknown" if mv is None or gv is None else ("pass" if abs(mv - gv) <= SPEED_TOL * cmd else "fail")
        fall = "unknown" if mfall is None else ("pass" if abs(mfall - gfall) <= FALL_TOL else "fail")
        out.append(dict(check="speed", cmd=cmd, status=speed, mujoco=mv, gazebo=gv))
        out.append(dict(check="falls", cmd=cmd, status=fall, mujoco=mfall, gazebo=gfall))
    return out


def saturation_checks(mj_rows, mj_cfg, gz_cfg):
    """MuJoCo torque peaks against the Gazebo-side limit: a peak above it means Gazebo could not have produced the motion."""
    out = []
    for g in ("hip", "thigh", "calf"):
        lim = _f((gz_cfg.get("torque_limit") or {}).get(g))
        peaks = [_f(r.get(f"{g}_tau_peak")) for r in mj_rows]
        peaks = [p for p in peaks if p is not None]
        if lim is None or not peaks:
            out.append(dict(check=f"mj_peak_vs_gz_limit_{g}", status="unknown", mujoco=max(peaks, default=None), gazebo=lim))
        else:
            out.append(dict(check=f"mj_peak_vs_gz_limit_{g}", status="pass" if max(peaks) <= lim else "fail",
                            mujoco=max(peaks), gazebo=lim))
    return out


def compare(mj_rows, gz_rows, mj_cfg, gz_cfg):
    checks = config_checks(mj_cfg, gz_cfg) + per_command(mj_rows, gz_rows) + saturation_checks(mj_rows, mj_cfg, gz_cfg)
    summary = {s: sum(c["status"] == s for c in checks) for s in ("pass", "fail", "unknown")}
    return dict(simulation_only=True, summary=summary, checks=checks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mujoco", required=True)
    ap.add_argument("--gazebo", required=True)
    ap.add_argument("--mj-config", default=None)
    ap.add_argument("--gz-config", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = lambda p: json.load(open(p)) if p else {}
    res = compare(read_csv(a.mujoco), read_csv(a.gazebo), cfg(a.mj_config), cfg(a.gz_config))
    for c in res["checks"]:
        print(f'{c["status"]:8s} {c["check"]:28s} cmd={c.get("cmd", "-")} mujoco={c.get("mujoco")} gazebo={c.get("gazebo")}')
    print("summary", res["summary"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
    sys.exit(1 if res["summary"]["fail"] else 0)


if __name__ == "__main__":
    main()
