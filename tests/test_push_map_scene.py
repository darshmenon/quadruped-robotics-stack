"""push_map --scene is passed through to the env builder."""
import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).parents[1]
pytest.importorskip("mujoco")
pytest.importorskip("stable_baselines3")
spec = importlib.util.spec_from_file_location("push_map", ROOT / "training" / "push_map.py")
pm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pm)


def test_load_forwards_stairs_and_rough(monkeypatch):
    seen = {}

    class Core:
        curriculum_level = 0.0

    def build(scene, cmd, layout, vecnorm, wz=0.0):
        seen["scene"] = scene
        seen["cmd"] = cmd
        return object(), Core()

    monkeypatch.setattr(pm.ec, "_build", build)
    monkeypatch.setattr(pm.ec, "_find_vecnorm", lambda path: None)
    monkeypatch.setattr(pm.PPO, "load", lambda *a, **k: "model")
    env, core, model = pm.load("m.zip", 0.3, "stairs")
    assert seen == {"scene": "stairs", "cmd": 0.3}
    assert model == "model"
    pm.load("m.zip", 0.2, "rough")
    assert seen["scene"] == "rough"
