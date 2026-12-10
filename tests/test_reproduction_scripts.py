"""The helpers of the fresh-clone check: which targets `make all` runs, and how a clone's
results are compared with the repository's (scripts/time_make_all.py,
scripts/compare_fresh_run.py)."""

import importlib.util
import json

import pytest

from ceu.config import ROOT


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def timing():
    return _script("time_make_all")


@pytest.fixture(scope="module")
def compare():
    return _script("compare_fresh_run")


def test_targets_of_all_expands_recipe_less_targets_in_order(timing, tmp_path):
    mk = tmp_path / "Makefile"
    mk.write_text(
        "PY := python\n.PHONY: all a b\n\nall: data a report\n\ndata:\n\techo data\n\n"
        "a: b c\n\nb:\n\techo b\n\nc: b\n\techo c\n\nreport:\n\techo r\n"
    )
    assert timing.targets_of_all(mk) == ["data", "b", "c", "report"]


def test_targets_of_all_on_the_repository_makefile(timing):
    targets = timing.targets_of_all(ROOT / "Makefile")
    assert targets[0] == "data" and targets[-1] == "report"
    assert targets.index("audit-file") < targets.index("sim") < targets.index("fit")
    assert len(set(targets)) == len(targets)


def test_diff_finds_every_changed_leaf(compare):
    a = {"x": 1, "y": [1.0, float("nan")], "z": {"w": "a", "seconds": 3.0}, "gone": 1}
    b = {"x": 1, "y": [1.0, float("nan")], "z": {"w": "b", "seconds": 4.5}, "new": 2}
    out = []
    compare.diff(a, b, [], out)
    assert out == [
        (["gone"], 1, "<missing>"),
        (["new"], "<missing>", 2),
        (["z", "seconds"], 3.0, 4.5),
        (["z", "w"], "a", "b"),
    ]
    out = []
    compare.diff({"n": 1}, {"n": 1.0}, [], out)
    assert out == [(["n"], 1, 1.0)]  # a type change counts as a difference


def test_runtime_paths_are_told_apart_from_results(compare):
    assert compare.is_runtime(["fit", "seconds"])
    assert compare.is_runtime(["_meta", "h1", "written_utc"])
    assert compare.is_runtime(["scoring_events", "[0]", "rows"])
    assert not compare.is_runtime(["h1", "by_estimator", "ht", "quoted", "R_10", "point"])


def _git(repo, *args):
    import subprocess

    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_compare_json_uses_the_committed_results_and_skips_files_make_all_does_not_write(
    compare, tmp_path
):
    repo, clone = tmp_path / "repo", tmp_path / "clone"
    for root in (repo, clone):
        (root / "results").mkdir(parents=True)
    (repo / "results" / "test_coverage.json").write_text("{}")
    (repo / "results" / "reproduction.json").write_text("{}")
    (repo / "results" / "a.json").write_text(json.dumps({"v": 1, "seconds": 2}))
    _git(repo, "init", "-q")
    _git(repo, "add", "results")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "r")
    # a later, uncommitted change in the repository is not part of the comparison
    (repo / "results" / "a.json").write_text(json.dumps({"v": 2, "seconds": 2}))
    (clone / "results" / "a.json").write_text(json.dumps({"v": 1, "seconds": 9}))
    (clone / "results" / "b.json").write_text("{}")
    files = compare.compare_json(repo, clone, "HEAD")
    assert set(files) == {"results/a.json", "results/b.json"}
    assert files["results/a.json"]["status"] == "runtime fields only"
    assert files["results/b.json"]["status"] == "missing in repository"
