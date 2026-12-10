#!/usr/bin/env python3
"""Flight recorder for the Go2 Gazebo stack: keep the last seconds in RAM and write them to disk when the robot falls.

    python3 scripts/flight_recorder_go2.py [--window 10] [--post 2] [--ground-z 0.1] [--fall-z 0.12] [--out training/logs/flight]

Subscribes to /robot_1/state/ground_truth (base height), /robot_1/control/joint_command (largest commanded joint effort)
and planner_failed (NMPC failure flag). A fall is the same rule the benchmark uses (benchmark_gazebo.has_fallen), counted only after the robot has stood for 1 s
(so the landing after an air spawn is not a fall). On the
fall it writes the window before it plus --post seconds after to <out>/<tag>.csv, with a one-line JSON header
(trigger time, how many seconds of history really existed, ground_z, fall_z). One dump per run.

Recorder and write_dump need no ROS, so tests/test_flight_recorder.py drives them with a synthetic stream.
"""
import argparse
import collections
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

try:
    from benchmark_gazebo import has_fallen
except Exception:  # pragma: no cover - same rule if the harness is not importable
    def has_fallen(z, ground_z, fall_z):
        return z - ground_z < fall_z


@dataclass
class Dump:
    header: dict
    rows: list


class Recorder:
    def __init__(self, window_s=10.0, post_s=2.0, ground_z=0.1, fall_z=0.12, stand_band=(0.20, 0.50), arm_s=1.0):
        self.window_s, self.post_s, self.ground_z, self.fall_z = window_s, post_s, ground_z, fall_z
        # A fall only counts once the robot has stood (clearance inside stand_band for arm_s seconds). Worlds such as gap_40cm
        # spawn the robot in the air and drop it; its landing at base height < fall_z is not a fall.
        self.stand_band, self.arm_s = stand_band, arm_s
        self.stand_since = None
        self.armed = False
        self.buffer = collections.deque()
        self.t0 = None
        self.trigger_t = None
        self.pre_rows = None
        self.post_rows = []
        self.done = False

    def add(self, t, **fields):
        """Feed one sample. Returns a Dump once, when the post-fall window is complete, else None."""
        if self.done:
            return None
        row = dict(t=t, **fields)
        if self.t0 is None:
            self.t0 = t
        if self.trigger_t is None:
            self.buffer.append(row)
            while self.buffer and t - self.buffer[0]["t"] > self.window_s:
                self.buffer.popleft()
            z = fields.get("z")
            if z is not None and not self.armed:
                clearance = z - self.ground_z
                if self.stand_band[0] <= clearance <= self.stand_band[1]:
                    if self.stand_since is None:
                        self.stand_since = t
                    elif t - self.stand_since >= self.arm_s:
                        self.armed = True
                else:
                    self.stand_since = None
            if self.armed and z is not None and has_fallen(z, self.ground_z, self.fall_z):
                self.trigger_t = t
                self.pre_rows = list(self.buffer)
        else:
            self.post_rows.append(row)
        if self.trigger_t is not None and t - self.trigger_t >= self.post_s:
            self.done = True
            rows = self.pre_rows + self.post_rows
            header = dict(trigger_t=self.trigger_t, pre_s=round(self.trigger_t - self.pre_rows[0]["t"], 3),
                          post_s=round(t - self.trigger_t, 3), ground_z=self.ground_z, fall_z=self.fall_z,
                          window_s=self.window_s, samples=len(rows))
            return Dump(header, rows)
        return None


def write_dump(dump, out_dir, tag):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    cols = []
    for r in dump.rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        f.write("# " + json.dumps(dump.header) + "\n")
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(dump.rows)
    return path


def main(argv=None):  # pragma: no cover - needs a running stack
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from quad_msgs.msg import LegCommandArray, RobotState
    from std_msgs.msg import Bool

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=float, default=10.0)
    ap.add_argument("--post", type=float, default=2.0)
    ap.add_argument("--ground-z", type=float, default=0.1)
    ap.add_argument("--fall-z", type=float, default=0.12)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "training/logs/flight"))
    ap.add_argument("--tag", default="flight")
    a = ap.parse_args(argv)

    rclpy.init()
    node = rclpy.create_node("flight_recorder_go2")
    rec = Recorder(a.window, a.post, a.ground_z, a.fall_z)
    last = dict(effort_max=0.0, nmpc_fail=0)

    def on_cmd(m):
        last["effort_max"] = max((abs(mc.effort) for lc in m.leg_commands for mc in lc.motor_commands), default=0.0)

    def on_fail(m):
        last["nmpc_fail"] = int(m.data)

    def on_state(m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        d = rec.add(t, z=m.body.pose.position.z, **last)
        if d is not None:
            p = write_dump(d, a.out, a.tag)
            node.get_logger().info(f"FLIGHT_DUMP {p} trigger_t={d.header['trigger_t']:.2f} pre_s={d.header['pre_s']}")

    node.create_subscription(RobotState, "/robot_1/state/ground_truth", on_state, qos_profile_sensor_data)
    node.create_subscription(LegCommandArray, "/robot_1/control/joint_command", on_cmd, qos_profile_sensor_data)
    node.create_subscription(Bool, "/robot_1/planner_failed", on_fail, 10)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
