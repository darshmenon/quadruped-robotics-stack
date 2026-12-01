import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location("sim_run_report", pathlib.Path(__file__).parents[1] / "scripts" / "sim_run_report.py")
srr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(srr)

PLAN = """[local_planner_node-2] [WARN] [1.0] [robot_1.local_planner]: NMPC solving fail, ApplicationReturnStatus = -13
[local_planner_node-2] [WARN] [1.0] [robot_1.local_planner]: Foot position is outside the map. Steer
[ERROR] [global_body_planner_node-1]: process has died [pid 5, exit code -11, cmd '/x/global_body_planner_node -r']
"""
GZ = "[robot_driver_node-11] [INFO] [1.0] [d]: TORQSPLIT leg 0 motor 1: peak ff  10.00 fb  50.00 total  60.00 Nm, clamped 3/100\n"


def test_planner_stats_counts_and_crash():
    s = srr.planner_stats(PLAN)
    assert s["nmpc_fail"] == 1 and s["ipopt"] == ["-13"] and s["outside_map"] == 1
    assert s["exits"] == [("global_body_planner_node", "-11")]
    assert srr.crashed(s)


def test_sigkill_at_teardown_is_not_a_crash():
    s = srr.planner_stats("[ERROR] [global_body_planner_node-1]: process has died [pid 5, exit code -9, cmd '/x/global_body_planner_node']")
    assert not srr.crashed(s)


def test_torque_stats():
    t = srr.torque_stats(GZ)
    assert t["clamp_pct"] == 3.0 and t["peak_total"] == 60.0 and t["peak_fb"] == 50.0


def test_main_flags_crash(tmp_path, capsys):
    (tmp_path / "bench_nmpc_plan_7.log").write_text(PLAN)
    (tmp_path / "bench_nmpc_gz_7.log").write_text(GZ)
    csvp = tmp_path / "r.csv"
    csvp.write_text("trial,reached,fell,dist_m,load_max\n1,0,0,1.5,4.0\n")
    logp = tmp_path / "b.log"
    logp.write_text("[nmpc #1] domain 7\n")
    rc = srr.main(["--csv", str(csvp), "--log", str(logp), "--runlogs", str(tmp_path)])
    assert rc == 1 and "PLANNER CRASH" in capsys.readouterr().out
