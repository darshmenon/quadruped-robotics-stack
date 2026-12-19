"""check_claims finds cited data files and flags missing ones."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("check_claims", ROOT / "scripts" / "check_claims.py")
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)


def test_cited_paths_ignore_trailing_punctuation(tmp_path):
    (tmp_path / "A.md").write_text("see docs/data/x.csv, and (docs/data/y_z.csv).")
    assert set(cc.cited_paths(tmp_path, ["A.md"])) == {"docs/data/x.csv", "docs/data/y_z.csv"}


def test_repo_claims_are_current():
    assert cc.problems() == []
