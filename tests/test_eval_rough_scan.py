"""eval_checkpoints must be able to build the rough scene with the 18-point height scan (GO2_ROUGH_VISION=1)."""
import pathlib
import sys


ROOT = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "training"))
import eval_checkpoints as ec  # noqa: E402  (imports play_policy first: import order segfaults mujoco)


def test_vision_switch_per_scene():
    assert ec.scene_uses_vision("rough", {"GO2_ROUGH_VISION": "1"})
    assert not ec.scene_uses_vision("rough", {})
    assert not ec.scene_uses_vision("rough", {"GO2_STAIRS_VISION": "1"})   # stairs flag must not leak into rough
    assert ec.scene_uses_vision("stairs", {"GO2_STAIRS_VISION": "1"})
    assert not ec.scene_uses_vision("stairs", {"GO2_ROUGH_VISION": "1"})
    assert not ec.scene_uses_vision("flat", {"GO2_STAIRS_VISION": "1", "GO2_ROUGH_VISION": "1"})


def test_rough_observation_is_18_longer_with_vision(monkeypatch):
    layout = (False, 1, True)
    lens = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("GO2_ROUGH_VISION", flag)
        env, core = ec._build("rough", 0.35, layout, None)
        lens[flag] = env.reset().shape[-1]
    assert lens["1"] - lens["0"] == 18


def test_seeded_episodes_are_repeatable():
    class E:
        def __init__(self): self.seeds = []
        def seed(self, s): self.seeds.append(s)
        def reset(self): raise StopIteration
    e = E()
    try:
        ec._episodes(e, None, None, 3, 10, seed0=3000)
    except StopIteration:
        pass
    assert e.seeds == [3000]


def _height_range(monkeypatch, level):
    if level is None:
        monkeypatch.delenv("GO2_EVAL_TERRAIN_LEVEL", raising=False)
    else:
        monkeypatch.setenv("GO2_EVAL_TERRAIN_LEVEL", str(level))
    env, core = ec._build("rough", 0.35, (False, 1, True), None)
    env.seed(3000)
    env.reset()
    h = core.model.hfield_data
    return float(h.max() - h.min())


def test_rough_scene_is_flat_unless_a_terrain_level_is_set(monkeypatch):
    assert _height_range(monkeypatch, None) == 0.0          # the default eval "rough" scene has no relief
    assert _height_range(monkeypatch, 1.0) > 0.05


def test_terrain_follows_the_episode_seed_when_rough(monkeypatch):
    monkeypatch.setenv("GO2_EVAL_TERRAIN_LEVEL", "1.0")
    env, core = ec._build("rough", 0.35, (False, 1, True), None)
    hs = []
    for s in (3000, 3001, 3000):
        env.seed(s)
        env.reset()
        hs.append(core.model.hfield_data.copy())
    assert abs(hs[0] - hs[1]).max() > 0 and abs(hs[0] - hs[2]).max() == 0
