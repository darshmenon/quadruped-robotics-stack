#!/usr/bin/env python3
"""Benchmark the Quad-SDK NMPC and the RL walker on the same Go2 task in Gazebo: walk to a goal straight ahead.

    scripts/benchmark_gazebo.sh --controller both --trials 3 --goal 5.0

Each trial starts a fresh Gazebo + controller stack in its own ROS_DOMAIN_ID / GZ_PARTITION, waits for the robot to
stand, then measures from simulator ground truth (not the controller's own estimate) until the goal is reached, the
robot falls, or the sim-time budget runs out. Everything it starts is stopped afterwards. One row per trial is
appended to --csv; a summary table is printed (and written to --md when given).

nmpc: ros2 launch quad_utils quad_gazebo.py (world big_flat.sdf) + quad_plan.py goal_state:=[goal, 0]
rl:   training/launch/gazebo_rl.launch.py (open world) + scripts/rl_cmd_vel_go2_gz.py, /cmd_vel = vx plus a yaw
      P-controller on heading (what a navigation layer would send), stopped at the goal.
"""
import argparse
import csv
import math
import os
import random
import signal
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FIELDS = ["controller", "trial", "reached", "fell", "time_s", "dist_m", "mean_speed", "max_lateral_m",
          "final_lateral_m", "heading_change_deg", "min_z", "path_m", "sim_s", "wall_s",
          "load_start", "load_end", "load_max", "mem_avail_mb", "tag",
          "world", "ground_z", "cmd"]
LOAD_LIMIT = 8.0  # docs/BENCHMARK_PROTOCOL.md: a run with load_max at or above this is tagged [LOAD>8]


# World-frame height of the start surface. big_flat's mesh slab puts it at +0.1 m; worlds not listed are assumed 0.
GROUND_Z = {"big_flat.sdf": 0.1}


def world_info(ctl, args):
    world = Path(args.nmpc_world if ctl == "nmpc" else args.rl_world).name
    ground = GROUND_Z.get(world, 0.0) if args.ground_z is None else args.ground_z
    return world, ground


def rl_launch_gains(args):
    """p_gain/d_gain launch arguments for the RL stack. Defaults are the values the benchmark always used (20 and 1.0)."""
    return f"p_gain:={args.rl_p_gain:g} d_gain:={args.rl_d_gain:g}"


def rl_policy_command(args):
    """Command line of the RL policy node. --prior-swing is added only when given, so the default run is unchanged."""
    cmd = f"python3 -u {REPO}/scripts/rl_cmd_vel_go2_gz.py --gyro-scale 1.0 --yaw-fb 0.0"
    if args.rl_prior_swing is not None:
        cmd += f" --prior-swing {args.rl_prior_swing:g}"
    if getattr(args, "rl_scale_prior", False):
        cmd += " --scale-prior"
    return cmd + f" --model {args.model}"


def flight_recorder_command(args, domain, ground_z):
    """Command line of the flight recorder for one trial: same fall rule and ground height as the benchmark."""
    return (f"python3 -u {REPO}/scripts/flight_recorder_go2.py --tag dom{domain} --ground-z {ground_z:g} "
            f"--fall-z {args.fall_z:g}")


def steer_error(x, y, yaw, x0, y0, yaw0, cross_track=0.0):
    """Heading error for the RL steering loop, in radians (positive = turn left).

    cross_track=0 holds the start heading only (every recorded run). With cross_track>0 (1/m) the target heading
    leans back toward the start line by atan(cross_track * left_offset), so a walker with a turning bias does not
    keep the sideways offset it has already picked up.
    """
    left = -(x - x0) * math.sin(yaw0) + (y - y0) * math.cos(yaw0)
    target = yaw0 - math.atan(cross_track * left)
    return math.atan2(math.sin(target - yaw), math.cos(target - yaw))


def has_fallen(z, ground_z, fall_z):
    return z - ground_z < fall_z


def mem_avail_mb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return ""


def other_sims_running():
    """True if a gz sim or ros2 launch from some other process is already running (checked before this trial starts)."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        if int(pid) == os.getpid():
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
        except OSError:
            continue
        if "gz sim" in cmd or "ros2 launch" in cmd:
            return True
    return False


def make_tag(load_max, shared):
    tags = []
    if load_max >= LOAD_LIMIT:
        tags.append("[LOAD>8]")
    if shared:
        tags.append("[SHARED]")
    return " ".join(tags)


class LoadTrace:
    """1-minute load average at trial start and end, and its maximum over the trial (sampled every `period` s)."""

    def __init__(self, period=5.0):
        self.period, self.max, self.start, self.end = period, 0.0, None, None
        self.mem = mem_avail_mb()
        self.shared = other_sims_running()
        self._stop = threading.Event()
        self._t = None

    def _sample(self):
        v = os.getloadavg()[0]
        self.max = max(self.max, v)
        return v

    def begin(self):
        self.start = self._sample()
        self._t = threading.Thread(target=self._loop, daemon=True)
        self._t.start()

    def _loop(self):
        while not self._stop.wait(self.period):
            self._sample()

    def finish(self):
        self._stop.set()
        self.end = self._sample()

    def columns(self):
        if self.start is None:
            return {}
        if self.end is None:
            self.finish()
        return dict(load_start=round(self.start, 2), load_end=round(self.end, 2), load_max=round(self.max, 2),
                    mem_avail_mb=self.mem, tag=make_tag(self.max, self.shared))


def stop(p):
    for sig in (signal.SIGINT, signal.SIGKILL):
        try:
            os.killpg(os.getpgid(p.pid), sig)
            p.wait(timeout=20)
            return
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue


def kill_partition(tag):
    """gz sim and helpers leave the launch's process group: stop whatever still carries this run's partition."""
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            if f"GZ_PARTITION={tag}" in open(f"/proc/{pid}/environ").read().split("\0") and int(pid) != os.getpid():
                os.kill(int(pid), signal.SIGKILL)
        except (OSError, ValueError):
            pass


def run_trial(ctl, trial, args):
    if ctl == "champ":
        raise NotImplementedError(
            "CHAMP backend is not implemented: it needs a launcher (launch/champ_go2_gazebo.launch.py), a ground-truth "
            "pose source and a /cmd_vel drive, and those can only be tested with a sim.")
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from std_msgs.msg import UInt8

    d = random.randint(60, 230)
    tag = f"go2_bench_{d}"
    env = dict(os.environ, ROS_DOMAIN_ID=str(d), GZ_PARTITION=tag, GO2_TROT_PRIOR="1")
    os.environ.update(env)
    base = "source /opt/ros/humble/setup.bash >/dev/null 2>&1; " \
           f"source {REPO}/ros2/install/setup.bash >/dev/null 2>&1; source {REPO}/ros2/quad_sdk_external/setup_env.sh >/dev/null 2>&1; "
    if ctl == "rl":
        base += f"export AMENT_PREFIX_PATH={REPO}/ros2/install/champ_description:{REPO}/ros2/install/champ_config:$AMENT_PREFIX_PATH; "
    logdir = REPO / "training/logs/run_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    procs = []

    def spawn(cmd, logname):
        return subprocess.Popen(["bash", "-c", base + "exec " + cmd], env=env, stdout=open(logdir / logname, "w"),
                                stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    st = {"x": None, "y": None, "z": None, "yaw": None, "t": None}
    row = dict(controller=ctl, trial=trial, reached=0, fell=0)
    wall0 = time.time()
    try:
        if ctl == "nmpc":
            procs.append(spawn(f"ros2 launch quad_utils quad_gazebo.py gui:=false rviz:=false world:={args.nmpc_world}",
                               f"bench_nmpc_gz_{d}.log"))
        else:
            urdf = "/tmp/go2_gz_noarm.urdf"
            subprocess.run([sys.executable, str(REPO / "scripts/make_go2_noarm_urdf.py"), "--out", urdf], check=True)
            procs.append(spawn(f"ros2 launch {REPO}/training/launch/gazebo_rl.launch.py headless:=true urdf:={urdf} "
                               f"world:={args.rl_world} stand_duration:=9.0 enable_lidar3d:=false enable_octomap:=false "
                               f"{rl_launch_gains(args)} mu:=1.0", f"bench_rl_gz_{d}.log"))
        print(f"[{ctl} #{trial}] domain {d}", flush=True)
        if args.flight_recorder:
            procs.append(spawn(flight_recorder_command(args, d, world_info(ctl, args)[1]), f"bench_flight_{d}.log"))

        rclpy.init()
        node = Node("benchmark_gazebo", parameter_overrides=[Parameter("use_sim_time", Parameter.Type.BOOL, True)])
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        threading.Thread(target=ex.spin, daemon=True).start()

        def put(p, q, t):
            st["x"], st["y"], st["z"] = p.x, p.y, p.z
            st["yaw"] = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            st["t"] = t

        if ctl == "nmpc":
            from quad_msgs.msg import RobotState
            node.create_subscription(RobotState, "/robot_1/state/ground_truth", lambda m: put(
                m.body.pose.position, m.body.pose.orientation, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 10)
            mode = node.create_publisher(UInt8, "/robot_1/control/mode", 10)
        else:
            node.create_subscription(Odometry, "/odom", lambda m: put(
                m.pose.pose.position, m.pose.pose.orientation, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9), 10)
            cmd = node.create_publisher(Twist, "/cmd_vel", 10)

        t0 = time.time()
        while st["x"] is None and time.time() - t0 < args.boot_wait:
            time.sleep(0.5)
        if st["x"] is None:
            print(f"[{ctl} #{trial}] no ground truth within {args.boot_wait:.0f} s -- sim did not come up", flush=True)
            return None

        if ctl == "nmpc":
            time.sleep(10.0)  # let the robot settle from its drop
            t1 = time.time()
            while time.time() - t1 < 5.0:  # hold stand: a one-shot publish can be lost to a discovery race
                mode.publish(UInt8(data=1))
                time.sleep(0.1)
            time.sleep(2.0)
            procs.append(spawn(f"ros2 launch quad_utils quad_plan.py goal_state:=\"[{args.goal}, 0.0]\"", f"bench_nmpc_plan_{d}.log"))
        else:
            time.sleep(args.stand_wait)
            plog = logdir / f"bench_rl_policy_{d}.log"
            procs.append(spawn(rl_policy_command(args), plog.name))
            tr = time.time()
            while "rl_cmd_vel ready" not in plog.read_text() and time.time() - tr < 300:
                time.sleep(1.0)  # torch import can take minutes on a loaded machine
            time.sleep(2.0)

        x0, y0, yaw0, tstart = st["x"], st["y"], st["yaw"], st["t"]
        row_t0 = None
        path, last, minz, maxlat = 0.0, (x0, y0), st["z"], 0.0
        wall_start = time.time()
        moved_at = None
        trace = []
        while True:
            x, y, z, yaw, t = st["x"], st["y"], st["z"], st["yaw"], st["t"]
            if args.trace:
                trace.append((round(t - tstart, 3), round(x - x0, 4), round(y - y0, 4), round(z, 4),
                              round(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0)), 4)))
            if ctl == "rl":
                err = steer_error(x, y, yaw, x0, y0, yaw0, args.rl_cross_track)
                m = Twist()
                m.linear.x = args.rl_vx if x - x0 < args.goal else 0.0
                m.angular.z = max(-args.rl_wz_max, min(args.rl_wz_max, args.rl_steer * err))
                cmd.publish(m)
            path += math.hypot(x - last[0], y - last[1])
            last = (x, y)
            minz = min(minz, z)
            maxlat = max(maxlat, abs(y - y0))
            if row_t0 is None and math.hypot(x - x0, y - y0) > 0.15:
                row_t0 = t  # time starts when the robot first leaves its spot, not when it was commanded
            sim = t - tstart
            if x - x0 >= args.goal - args.tol:
                row["reached"] = 1
                break
            if has_fallen(z, world_info(ctl, args)[1], args.fall_z):
                row["fell"] = 1
                break
            if sim > args.timeout or time.time() - wall_start > args.timeout * 15:
                break
            time.sleep(0.05)
        if args.trace and trace:
            tdir = REPO / "training/logs/gz_trace"; tdir.mkdir(parents=True, exist_ok=True)
            with open(tdir / f"trace_{d}.csv", "w") as tf:
                tf.write(f"# controller={ctl} trial={trial} fell={row['fell']} reached={row['reached']}\nsim_s,x,y,z,yaw\n")
                tf.writelines(",".join(map(str, r)) + "\n" for r in trace)
        x, y, yaw, t = st["x"], st["y"], st["yaw"], st["t"]
        dist = math.hypot(x - x0, y - y0)
        el = (t - row_t0) if row_t0 is not None else float("nan")
        row.update(time_s=round(el, 2), dist_m=round(dist, 2), mean_speed=round(dist / el, 3) if el == el and el > 0 else 0.0,
                   max_lateral_m=round(maxlat, 2), final_lateral_m=round(y - y0, 2),
                   heading_change_deg=round(math.degrees(math.atan2(math.sin(yaw - yaw0), math.cos(yaw - yaw0))), 1),
                   min_z=round(minz, 2), path_m=round(path, 2), sim_s=round(t - tstart, 1), wall_s=round(time.time() - wall0))
        print(f"[{ctl} #{trial}] {row}", flush=True)
        ex.shutdown()
        rclpy.shutdown()
        return row
    finally:
        for p in reversed(procs):
            stop(p)
        kill_partition(tag)
        try:
            import rclpy as _r
            if _r.ok():
                _r.shutdown()
        except Exception:
            pass


def summarize(rows, rl_label="RL walker (lat2)"):
    out = ["| Controller | Trials | Reached goal | Falls | Time to goal (s) | Mean speed (m/s) | Max lateral drift (m) | Final heading change (deg) | Path / straight |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    notes = []
    for ctl in ("nmpc", "rl", "champ"):
        allr = [x for x in rows if x["controller"] == ctl]
        if not allr:
            continue
        # docs/BENCHMARK_PROTOCOL.md: a trial taken at load >= 8 is a note, never controller evidence
        r = [x for x in allr if "[LOAD>8]" not in str(x.get("tag", ""))]
        if len(r) < len(allr):
            notes.append(f"{len(allr) - len(r)} of {len(allr)} {ctl} trials were taken at load >= {LOAD_LIMIT:g} and are "
                         "excluded from the row above (see the tag column of the CSV)")
        if not r:
            out.append(f"| {dict(nmpc='Quad-SDK NMPC', rl=rl_label, champ='CHAMP')[ctl]} | 0 valid | - | - | - | - | - | - | - |")
            continue
        ok = [x for x in r if x["reached"]]

        def mean(key, src=r):
            v = [float(x[key]) for x in src if x.get(key) not in (None, "") and float(x[key]) == float(x[key])]
            return f"{statistics.mean(v):.2f}" if v else "-"
        label = dict(nmpc="Quad-SDK NMPC", rl=rl_label, champ="CHAMP")[ctl]
        eff = [float(x["path_m"]) / max(float(x["dist_m"]), 1e-6) for x in r if float(x["dist_m"]) > 0.5]
        out.append(f"| {label} | {len(r)} | {len(ok)}/{len(r)} | "
                   f"{sum(int(x['fell']) for x in r)}/{len(r)} | {mean('time_s', ok)} | {mean('mean_speed', ok or r)} | "
                   f"{mean('max_lateral_m')} | {mean('heading_change_deg')} | {statistics.mean(eff):.2f} |" if eff else
                   f"| {label} | {len(r)} | {len(ok)}/{len(r)} | {sum(int(x['fell']) for x in r)}/{len(r)} | - | - | - | - | - |")
    return "\n".join(out + ([""] + [f"Note: {n}" for n in notes] if notes else []))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--controller", choices=["nmpc", "rl", "champ", "both"], default="both")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--goal", type=float, default=5.0, help="forward distance to walk (m)")
    ap.add_argument("--tol", type=float, default=0.25, help="goal reached within this distance (m)")
    ap.add_argument("--timeout", type=float, default=60.0, help="sim seconds allowed per trial")
    ap.add_argument("--fall-z", type=float, default=0.12, help="base height above the ground below which the robot counts as fallen")
    ap.add_argument("--ground-z", type=float, default=None,
                    help="world z of the ground; default 0.1 for big_flat.sdf, 0 for other worlds")
    ap.add_argument("--boot-wait", type=float, default=180.0)
    ap.add_argument("--stand-wait", type=float, default=25.0, help="RL: wall seconds for the stack to come up and stand")
    ap.add_argument("--model", default=str(REPO / "training/pretrained/go2_walk_lat2/go2_flat_walk.zip"))
    ap.add_argument("--rl-vx", type=float, default=0.4)
    ap.add_argument("--flight-recorder", action="store_true",
                    help="run scripts/flight_recorder_go2.py next to each trial; a fall writes training/logs/flight/dom<N>_*.csv")
    ap.add_argument("--trace", action="store_true",
                    help="write each trial's base pose over time (sim s, x, y, z, yaw relative to the start) to training/logs/gz_trace/trace_<domain>.csv; works for rl and nmpc")
    ap.add_argument("--rl-steer", type=float, default=4.0)
    ap.add_argument("--rl-p-gain", type=float, default=20.0, help="RL stack joint p_gain (default 20, what every recorded run used)")
    ap.add_argument("--rl-d-gain", type=float, default=1.0, help="RL stack joint d_gain (default 1.0)")
    ap.add_argument("--rl-scale-prior", action="store_true", help="pass --scale-prior to the RL policy node")
    ap.add_argument("--rl-prior-swing", type=float, default=None,
                    help="trot-prior thigh swing passed to the policy node (default: the node's own, -0.3)")
    ap.add_argument("--rl-wz-max", type=float, default=0.6)
    ap.add_argument("--rl-cross-track", type=float, default=0.0,
                    help="1/m; steer back to the start line, not only the start heading (default 0, as in recorded runs)")
    ap.add_argument("--rl-world", default=str(REPO / "training/envs/go2_gz_world_open.sdf"))
    ap.add_argument("--nmpc-world", default="big_flat.sdf")
    ap.add_argument("--csv", default=str(REPO / "docs/data/gazebo_benchmark.csv"))
    ap.add_argument("--md", default=None, help="also write the summary table to this file")
    args = ap.parse_args()

    if args.controller == "champ":
        run_trial("champ", 0, args)  # raises NotImplementedError before anything is launched
    ctls = ["nmpc", "rl"] if args.controller == "both" else [args.controller]
    rows = []
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new = not csv_path.exists()
    if not new:
        with open(csv_path, newline="") as f:
            old = next(csv.reader(f), [])
        if old != FIELDS:
            sys.exit(f"{csv_path} has a different header (older schema without the load columns?). "
                     "Pass --csv with a new file instead of appending to it.")
    for ctl in ctls:
        for k in range(1, args.trials + 1):
            load = LoadTrace()
            load.begin()
            try:
                r = run_trial(ctl, k, args)
            finally:
                load.finish()
            if r is None:
                r = dict(controller=ctl, trial=k, reached=0, fell=0, time_s="", dist_m=0, mean_speed=0, max_lateral_m="",
                         final_lateral_m="", heading_change_deg="", min_z="", path_m=0, sim_s="", wall_s="")
            r.update(load.columns())
            r["world"], r["ground_z"] = world_info(ctl, args)
            r["cmd"] = args.rl_vx if ctl == "rl" else ""  # commanded forward speed; scripts/sim_parity_check.py groups by it
            rows.append(r)
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                    new = False
                w.writerow(r)
    table = summarize(rows, rl_label=f"RL walker ({Path(args.model).parent.name})")
    print("\n" + table)
    if args.md:
        Path(args.md).write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
