"""README figures that cite docs/data must match those files."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("check_readme_numbers", ROOT / "scripts" / "check_readme_numbers.py")
cr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cr)


def _write(dirpath, name, body):
    p = dirpath / name
    p.write_text(body)
    return p


def test_real_readme_matches_the_data_files():
    assert cr.check(cr.read_claims(ROOT / "README.md"), ROOT / "docs/data") == []


def test_a_changed_speed_and_an_unknown_file_are_reported(tmp_path):
    text = cr.read_claims(ROOT / "README.md").replace("| 0.19 |", "| 0.10 |", 1)
    text += "\nSee `docs/data/not_a_real_file.csv`.\n"
    err = cr.check(text, ROOT / "docs/data")
    assert any("0.10" in e and "walk_tracking.csv" in e for e in err)
    assert any("not_a_real_file.csv" in e for e in err)


def test_climber_count_mismatch(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    header = "height_cm,variant,seed,steps,terminated,stalled,fell,max_x,steps_cleared,reached_top,ep_len_s\n"
    body = "".join(f"3,,{i},1000,0,0,0,4,4,0,20\n" for i in range(10))
    _write(data, "climber_eval.csv", header + body)
    _write(data, "climber_eval_5cm_30ep.csv", header)
    _write(data, "climber_eval_first_run_5cm_vecnorm_h05.csv", header + "5,,0,1000,0,0,0,1,0,1,20\n")
    _write(data, "walk_tracking.csv", "model,scene,cmd,fall_pct,steps,dist_m,vx,layout\n")
    _write(data, "walk_tracking_lat2.csv", "model,scene,cmd,wz,fall_pct,steps,dist_m,vx,wz_act,layout\n")
    readme = "\n".join([
        "| Command vx (m/s) |  |",
        "|---|",
        "| Achieved vx (m/s) |  |",
        "0% falls `docs/data/walk_tracking.csv` `docs/data/walk_tracking_lat2.csv`",
        "10 of 10 episodes reach the top, 0 falls, 0 stalls `docs/data/climber_eval.csv`",
        "8 of 10 episodes reach the top (seeds 0-9, 1 fall, 1 stall)",
        "26 of 30 (seeds 100-129, 1 fall, 3 stalls) `docs/data/climber_eval_5cm_30ep.csv`",
        "reaches the top in only 3 of 10 `docs/data/climber_eval_first_run_5cm_vecnorm_h05.csv`",
    ])
    err = cr.check(readme, data)
    assert any("reached top 0/10" in e for e in err)
