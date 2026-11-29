import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import sim_parity_check as sp  # noqa: E402

MJ = [dict(cmd="0.3", episodes="4", falls="0", vx_mean="0.30", hip_tau_peak="5", thigh_tau_peak="10", calf_tau_peak="30")]
GZ = [dict(cmd="0.3", fell="0", mean_speed="0.28"), dict(cmd="0.3", fell="0", mean_speed="0.32")]
CFG = dict(kp=20, kd=0.5, mu=1.0, gait_hz=2.5, torque_limit=dict(hip=23.7, thigh=23.7, calf=45.43))


def status(res, check):
    return [c["status"] for c in res["checks"] if c["check"] == check]


def test_matching_setups_pass():
    r = sp.compare(MJ, GZ, CFG, dict(CFG))
    assert r["summary"]["fail"] == 0 and status(r, "speed") == ["pass"]


def test_gain_and_torque_mismatch_flagged():
    gz = dict(CFG, kp=300, kd=30, torque_limit=dict(hip=23.7, thigh=23.7, calf=35.55))
    r = sp.compare(MJ, GZ, CFG, gz)
    assert status(r, "mj_peak_vs_gz_limit_calf") == ["pass"]  # peak 30 Nm fits under 35.55
    r = sp.compare([dict(MJ[0], calf_tau_peak="40")], GZ, CFG, gz)
    assert status(r, "kp") == ["fail"] and status(r, "kd") == ["fail"] and status(r, "torque_limit_calf") == ["fail"]
    assert status(r, "mj_peak_vs_gz_limit_calf") == ["fail"]


def test_speed_and_falls_gap():
    gz = [dict(cmd="0.3", fell="1", mean_speed="0.10")] * 2
    r = sp.compare(MJ, gz, CFG, CFG)
    assert status(r, "speed") == ["fail"] and status(r, "falls") == ["fail"]


def test_missing_data_is_unknown_not_pass():
    r = sp.compare(MJ, [dict(cmd="0.5", fell="0", mean_speed="0.4")], {}, {})
    assert status(r, "kp") == ["unknown"] and all(c["status"] == "unknown" for c in r["checks"] if c["check"] == "ladder")
