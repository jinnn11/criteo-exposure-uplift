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


def _commit_all(repo, message="r"):
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", message)


def test_a_recorded_hash_counts_as_runtime_only_when_it_is_the_hash_of_a_runtime_only_file(
    compare, tmp_path
):
    import hashlib

    repo, clone = tmp_path / "repo", tmp_path / "clone"
    for root in (repo, clone):
        (root / "results").mkdir(parents=True)

    def write(root, sel_time, sel_value, other_hash=None):
        sel = json.dumps({"choice": sel_value, "written_utc": sel_time}).encode()
        (root / "results" / "selection.json").write_bytes(sel)
        digest = hashlib.sha256(sel).hexdigest()
        rec = {"v": 1, "selection_sha256": digest, "scores_sha256": other_hash or "0" * 64}
        (root / "results" / "headline.json").write_text(json.dumps(rec))

    write(repo, "2026-01-01T00:00:00Z", "A")
    _git(repo, "init", "-q")
    _commit_all(repo)
    # the clone's selection differs only in its write time: the hash in headline.json follows
    write(clone, "2026-01-02T00:00:00Z", "A")
    files = compare.compare_json(repo, clone, "HEAD")
    assert files["results/selection.json"]["status"] == "runtime fields only"
    head = files["results/headline.json"]
    assert head["status"] == "runtime fields and file hashes only"
    assert head["hash_paths_differing"] == [
        {"path": "selection_sha256", "sha256_of": "results/selection.json"}
    ]
    # a selection that differs in value keeps the hash a real difference
    write(clone, "2026-01-02T00:00:00Z", "B")
    files = compare.compare_json(repo, clone, "HEAD")
    assert files["results/selection.json"]["status"] == "differs"
    assert files["results/headline.json"]["status"] == "differs"
    # a differing hash of a file that is not compared stays a difference too
    write(clone, "2026-01-01T00:00:00Z", "A", other_hash="1" * 64)
    files = compare.compare_json(repo, clone, "HEAD")
    assert files["results/selection.json"]["status"] == "identical"
    assert [d["path"] for d in files["results/headline.json"]["other_paths_differing"]] == [
        "scores_sha256"
    ]


def test_report_lines_compare_their_numbers_apart_from_times_and_hashes(compare, tmp_path):
    f = compare.numbers_apart_from_times_and_hashes
    a = "- Selected at 2026-12-10T02:53:28Z (`04e4a3702840`), aggregate at `8fb382a`; 1,234.5 users"
    b = "- Selected at 2026-12-10T14:02:16Z (`54795dc7aed9`), aggregate at `3204015`; 1,234.5 users"
    assert f(a) == f(b) == ["1,234.5"]
    assert f(a.replace("1,234.5", "1,234.6")) != f(b)
    repo, clone = tmp_path / "repo", tmp_path / "clone"
    for root in (repo, clone):
        (root / "results" / "robustness").mkdir(parents=True)
        for name in compare.TEXT_FILES:
            (root / name).write_text("same\n")
    (repo / "RESULTS.md").write_text(f"x\n{a}\n")
    _git(repo, "init", "-q")
    _commit_all(repo)
    (clone / "RESULTS.md").write_text(f"x\n{b}\nextra 7\n")
    out = compare.compare_text(repo, clone, "HEAD")
    assert out["README.md"]["identical"]
    res = out["RESULTS.md"]
    assert [d["line"] for d in res["lines_differing"]] == [2, 3]
    assert [d["same_numbers_apart_from_times_and_hashes"] for d in res["lines_differing"]] == [
        True,
        False,
    ]
    assert res["lines_differing"][1]["repository"] == "<missing>"
    assert res["lines_with_other_numbers_differing"] == 1


def test_changed_after_tells_value_changes_from_runtime_changes(compare, tmp_path):
    repo = tmp_path / "repo"
    (repo / "results").mkdir(parents=True)
    (repo / "results" / "a.json").write_text(json.dumps({"v": 1, "seconds": 1}))
    (repo / "results" / "b.json").write_text(json.dumps({"v": 1, "seconds": 1}))
    (repo / "results" / "test_coverage.json").write_text("{}")
    _git(repo, "init", "-q")
    _commit_all(repo)
    _git(repo, "tag", "clone")
    (repo / "results" / "a.json").write_text(json.dumps({"v": 2, "seconds": 1}))
    (repo / "results" / "b.json").write_text(json.dumps({"v": 1, "seconds": 5}))
    (repo / "results" / "c.json").write_text("{}")
    (repo / "results" / "test_coverage.json").write_text('{"x": 1}')
    _commit_all(repo, "later")
    assert compare.changed_after(repo, "clone", "HEAD") == {
        "results/a.json": "values changed",
        "results/b.json": "runtime fields only",
        "results/c.json": "added",
    }
