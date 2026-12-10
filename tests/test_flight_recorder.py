"""Acceptance tests for the flight recorder (written before scripts/flight_recorder_go2.py).

Pure Python: a synthetic fixed-rate stream stands in for the robot. The robot stands at z=0.38 and drops below the
ground-relative fall height at FALL_T. The recorder must dump once, with the seconds before and after the trigger.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import flight_recorder_go2 as fr  # noqa: E402

DT = 0.02          # 50 Hz
GROUND_Z = 0.1
FALL_Z = 0.12
FALL_T = 20.0


def stream(total_s, fall_at=None, start=0.0):
    t = start
    while t < start + total_s - 1e-9:
        z = 0.38
        if fall_at is not None and t >= fall_at:
            z = GROUND_Z + 0.05
        yield t, dict(z=z, effort_max=10.0 + t, nmpc_fail=int(t > 15.0))
        t += DT


def run(rec, **kw):
    dumps = []
    for t, f in stream(**kw):
        d = rec.add(t, **f)
        if d is not None:
            dumps.append(d)
    return dumps


def make(window=10.0, post=2.0):
    return fr.Recorder(window_s=window, post_s=post, ground_z=GROUND_Z, fall_z=FALL_Z)


def test_one_dump_with_pre_and_post_fall_data():
    dumps = run(make(), total_s=30.0, fall_at=FALL_T)
    assert len(dumps) == 1
    d = dumps[0]
    ts = [r["t"] for r in d.rows]
    assert abs(d.header["trigger_t"] - FALL_T) < DT + 1e-9
    assert d.header["trigger_t"] - ts[0] >= 9.5          # at least 9.5 s before the fall
    assert ts[-1] - d.header["trigger_t"] >= 2.0 - DT    # 2 s after
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert max(gaps) <= 2 * DT + 1e-9                    # no holes
    assert d.header["pre_s"] >= 9.5


def test_no_dump_when_the_robot_never_falls():
    assert run(make(), total_s=60.0, fall_at=None) == []


def test_buffer_is_bounded():
    rec = make()
    run(rec, total_s=120.0, fall_at=None)
    assert len(rec.buffer) <= int(10.0 / DT) + 2


def test_dump_once_per_trial_even_if_still_down():
    dumps = run(make(), total_s=40.0, fall_at=FALL_T)
    assert len(dumps) == 1


def test_short_history_is_reported_not_hidden():
    # fall 3 s after start: only ~3 s of history exists; the header must say so (pre_s ~3), not claim 10.
    dumps = run(make(), total_s=10.0, fall_at=3.0)
    assert len(dumps) == 1 and dumps[0].header["pre_s"] < 3.5


def test_write_dump_roundtrip(tmp_path):
    d = run(make(), total_s=30.0, fall_at=FALL_T)[0]
    p = fr.write_dump(d, tmp_path, tag="dom7")
    lines = p.read_text().splitlines()
    head = json.loads(lines[0].lstrip("# "))
    assert head["ground_z"] == GROUND_Z and head["fall_z"] == FALL_Z
    rows = list(csv.DictReader(lines[1:]))
    assert len(rows) == len(d.rows) and "nmpc_fail" in rows[0] and "effort_max" in rows[0]


def air_spawn_stream(total_s, fall_at=None):
    """Robot spawns at z=3, drops to the floor (landing below fall height), stands up to 0.38, optionally falls later."""
    t = 0.0
    while t < total_s - 1e-9:
        if t < 4.0:
            z = 3.0
        elif t < 4.6:
            z = 3.0 - (t - 4.0) / 0.6 * (3.0 - 0.075)
        elif t < 5.8:
            z = 0.075                      # lying on its feet after the drop: below the fall height
        elif t < 6.8:
            z = 0.075 + (t - 5.8) * 0.3
        else:
            z = 0.38
        if fall_at is not None and t >= fall_at:
            z = 0.05                      # ground_z is 0 here, so 0.05 m clearance is below fall_z
        yield t, dict(z=z, effort_max=1.0, nmpc_fail=0)
        t += DT


def test_air_spawn_landing_is_not_a_fall():
    rec = fr.Recorder(window_s=10.0, post_s=2.0, ground_z=0.0, fall_z=FALL_Z)
    dumps = [d for t, f in air_spawn_stream(30.0) if (d := rec.add(t, **f)) is not None]
    assert dumps == []


def test_real_fall_after_an_air_spawn_is_still_caught():
    rec = fr.Recorder(window_s=10.0, post_s=2.0, ground_z=0.0, fall_z=FALL_Z)
    dumps = [d for t, f in air_spawn_stream(40.0, fall_at=25.0) if (d := rec.add(t, **f)) is not None]
    assert len(dumps) == 1 and abs(dumps[0].header["trigger_t"] - 25.0) < 0.05 and dumps[0].header["pre_s"] >= 9.5
