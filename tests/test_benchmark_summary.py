import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location("benchmark_gazebo", pathlib.Path(__file__).parents[1] / "scripts" / "benchmark_gazebo.py")
bg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bg)


def row(reached, fell, tag="", ctl="nmpc"):
    return dict(controller=ctl, reached=reached, fell=fell, time_s=6.0, mean_speed=0.7, max_lateral_m=0.05,
                heading_change_deg=1.0, path_m=5.0, dist_m=5.0, tag=tag)


def test_label_is_rendered_not_literal():
    out = bg.summarize([row(1, 0)])
    assert "{label}" not in out and "Quad-SDK NMPC" in out


def test_fallback_row_keeps_falls():
    r = row(0, 1)
    r["dist_m"] = 0.0
    out = bg.summarize([r])
    assert "| Quad-SDK NMPC | 1 | 0/1 | 1/1 |" in out


def test_high_load_trials_are_excluded_and_noted():
    out = bg.summarize([row(1, 0), row(0, 1, tag="[LOAD>8]"), row(1, 0, tag="[LOAD>8] [SHARED]")])
    assert "| Quad-SDK NMPC | 1 | 1/1 | 0/1 |" in out
    assert "2 of 3 nmpc trials were taken at load" in out


def test_all_trials_high_load_gives_no_row_numbers():
    out = bg.summarize([row(1, 0, tag="[LOAD>8]")])
    assert "0 valid" in out and "1 of 1 nmpc" in out
