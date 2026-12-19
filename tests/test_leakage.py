"""Leakage guards: the grouped split, explicit column lists, and (slow) the saved split."""

import importlib.util

import numpy as np
import pytest

from ceu.config import RESULTS, ROOT, load_config, path
from ceu.data import FEATURES, OUTCOMES
from ceu.io import read_json
from ceu.splits import EVAL, FIT, VAL, assign_split, straddling_groups


def _train_module():
    spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "03_train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_grouped_split_keeps_feature_vectors_together_and_hits_the_shares():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 2**63, 200_000, dtype=np.uint64)
    keys = np.concatenate([keys, keys[:50_000], keys[:20_000]])  # duplicated vectors
    split = assign_split(keys, 20261209, 0.30, 0.20)
    assert straddling_groups(keys, split) == 0
    assert np.array_equal(split[:50_000], split[200_000:250_000])
    share = np.bincount(split[:200_000], minlength=3) / 200_000
    assert share[EVAL] == pytest.approx(0.30, abs=0.005)
    assert share[VAL] == pytest.approx(0.70 * 0.20, abs=0.005)
    assert share[FIT] == pytest.approx(0.70 * 0.80, abs=0.005)
    # A row-level split would straddle duplicated groups; the counter sees it.
    row_split = (rng.random(keys.size) < 0.3).astype(np.int8)
    assert straddling_groups(keys, row_split) > 0


def test_column_lists_keep_outcomes_out_of_features_and_reach_away_from_visits():
    mod = _train_module()
    assert "visit" not in mod.COLUMNS["e"] and "conversion" not in mod.COLUMNS["e"]
    for name, cols in mod.COLUMNS.items():
        assert "conversion" not in cols, name
        assert [c for c in cols if c in FEATURES] == FEATURES, name
        label = mod.MODEL_SPECS[name][0]
        assert label in cols
    # visit is loaded only by the outcome models (label) and as a row filter
    assert {n for n, c in mod.COLUMNS.items() if "visit" in c} == {
        "p_nv",
        "p_nv_logit",
        "mu0",
        "mu1",
        "e_minus",
        "a_hat",
    }
    assert not set(OUTCOMES) & set(FEATURES)


def test_decile_bins_learned_on_training_rows_reproduce_the_audit_bins():
    from ceu.audit import quantile_bins
    from ceu.nuisance import apply_decile_bins, fit_decile_bins

    rng = np.random.default_rng(1)
    n = 50_000
    x = np.column_stack(
        [
            rng.normal(size=n),
            np.where(rng.random(n) < 0.9, 0.0, rng.exponential(size=n)),  # point mass
            rng.integers(0, 4, n).astype(float),  # few distinct values
        ]
    )
    specs = fit_decile_bins(x)
    codes, sizes = apply_decile_bins(x, specs)
    for j in range(x.shape[1]):
        assert np.array_equal(codes[:, j], quantile_bins(x[:, j]))
        assert codes[:, j].max() < sizes[j]
    # New rows get codes from the training edges, inside the same code space.
    new, _ = apply_decile_bins(rng.normal(size=(1000, 3)) * 3, specs)
    assert (new >= 0).all() and (new < np.asarray(sizes)).all()


@pytest.mark.slow
def test_saved_split_is_disjoint_grouped_and_representative():
    import pyarrow.parquet as pq

    cfg = load_config()
    split = np.load(path("data/splits/split.npy"))
    ids = {n: np.load(path(f"data/splits/{n}_ids.npy")) for n in ("fit", "val", "eval")}
    allids = np.concatenate(list(ids.values()))
    assert allids.size == split.size and np.unique(allids).size == split.size
    table = pq.read_table(path(cfg["data"]["parquet"]), columns=["fv_key", "treatment", "visit"])
    keys = table.column("fv_key").to_numpy()
    assert straddling_groups(keys, split) == 0
    t = table.column("treatment").to_numpy().astype(bool)
    y = table.column("visit").to_numpy().astype(bool)
    for code in (FIT, VAL, EVAL):
        m = split == code
        for cell in (t & y, t & ~y, ~t & y, ~t & ~y):
            assert abs(100 * cell[m].mean() - 100 * cell.mean()) < 0.1
    prof = read_json(RESULTS / "splits.json")
    assert prof["groups_straddling_splits"] == 0


@pytest.mark.slow
def test_every_saved_nuisance_model_uses_only_the_twelve_features():
    nuis = read_json(RESULTS / "nuisances.json")
    for name, rec in nuis.items():
        if name.startswith("_"):
            continue
        assert rec["feature_names"] == FEATURES, name
        assert not set(rec["feature_names"]) & set(OUTCOMES + ["treatment"]), name


def test_learner_column_lists_and_the_scoring_columns():
    mod = _train_module()
    assert "visit" not in mod.LEARNER_COLUMNS["e_cf"]
    for name, cols in mod.LEARNER_COLUMNS.items():
        assert "conversion" not in cols, name
        assert [c for c in cols if c in FEATURES] == FEATURES, name
    # Scoring reads the features and row IDs only: no assignment, exposure or outcome.
    assert set(mod.SCORE_COLUMNS) == {"row_id", *FEATURES}
    # Cross-fitted nuisances use the label and population of their Step 2 counterparts.
    for name, (label, pop, _, base) in mod.CF_SPECS.items():
        assert (label, pop) == mod.MODEL_SPECS[base][:2], name
        assert label in mod.LEARNER_COLUMNS[name], name


@pytest.mark.slow
def test_every_saved_booster_and_the_logistic_model_read_only_the_features():
    import lightgbm as lgb

    models = path("data/models")
    files = sorted(models.glob("*.txt")) + sorted((models / "cf").glob("*.txt"))
    assert len(files) >= 19
    for f in files:
        names = lgb.Booster(model_file=str(f)).feature_name()
        expected = [*FEATURES, "treatment"] if f.stem == "s_learner" else FEATURES
        assert names == expected, f.name
    z = np.load(models / "p_nv_logit.npz", allow_pickle=False)
    assert len(z["sizes"]) == len(FEATURES)
    assert {k for k in z.files if k.startswith("edges_")} == {
        f"edges_f{j}" for j in range(len(FEATURES))
    }
    assert z["coef"].size == int(z["sizes"].sum()) - len(FEATURES)


@pytest.mark.slow
def test_every_saved_learner_uses_only_the_features_and_t_only_in_the_s_learner():
    learned = read_json(RESULTS / "learners.json")
    for name, rec in learned.items():
        if name.startswith("_") or "feature_names" not in rec:
            continue
        expected = [*FEATURES, "treatment"] if name == "s_learner" else FEATURES
        assert rec["feature_names"] == expected, name


@pytest.mark.slow
def test_selection_is_complete_and_predates_the_evaluation_scores():
    import hashlib

    import pyarrow.parquet as pq

    sel = read_json(RESULTS / "selection.json")
    man = read_json(RESULTS / "manifest.json")["evaluation_scores"]
    assert sel["complete"] is True
    assert len(man["scoring_events"]) == 1, "the evaluation set was scored more than once"
    event = man["scoring_events"][0]
    assert event["rescore"] is False
    assert event["sha256"] == man["sha256"]
    scored = event["written_utc"]
    assert sel["itt"]["written_utc"] <= sel["tau"]["written_utc"] <= scored
    sha = hashlib.sha256(path("results/selection.json").read_bytes()).hexdigest()
    assert sha == man["selection_sha256"], "selection.json changed after scoring"
    scores = path("data/scores/eval_scores.parquet")
    assert hashlib.sha256(scores.read_bytes()).hexdigest() == man["sha256"]
    table = pq.read_table(scores, columns=["row_id"])
    assert np.array_equal(
        table.column("row_id").to_numpy(), np.load(path("data/splits/eval_ids.npy"))
    )
    names = pq.read_schema(scores).names
    assert not {"treatment", "exposure", "visit", "conversion"} & set(names)


def test_git_state_names_the_commit_and_the_changed_paths(tmp_path):
    import re
    import subprocess

    from ceu.provenance import git_state, require_committed

    st = git_state()
    assert re.fullmatch(r"[0-9a-f]{40}", st["git_head"])
    assert isinstance(st["git_dirty"], bool)
    # A scratch repository: committed file passes, an edit or a new file fails.
    run = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True)  # noqa: E731
    run("init", "-q")
    run("config", "user.name", "t")
    run("config", "user.email", "t@example.com")
    (tmp_path / "a.py").write_text("x = 1\n")
    run("add", "a.py")
    run("commit", "-q", "-m", "a")
    assert require_committed(["a.py"], tmp_path)["git_dirty"] is False
    (tmp_path / "a.py").write_text("x = 2\n")
    with pytest.raises(RuntimeError):
        require_committed(["a.py"], tmp_path)
    (tmp_path / "b.py").write_text("y = 1\n")
    with pytest.raises(RuntimeError):
        require_committed(["b.py"], tmp_path)
    assert git_state(tmp_path)["git_changed_paths"] == ["a.py", "b.py"]


def test_a_fresh_split_archives_the_previous_runs_scoring_records():
    from ceu.provenance import archive_previous_run

    event = {"written_utc": "2026-12-10T03:02:09Z", "sha256": "ab", "rescore": False}
    man = {
        "splits": {"split.npy": {"sha256": "cd"}},
        "evaluation_scores": {"sha256": "ab", "scoring_events": [event]},
        "evaluation": {"events": [{"stage": "check"}]},
    }
    assert archive_previous_run(man, "2026-12-11T00:00:00Z") is True
    # The new run starts without scoring records; the old ones are kept unchanged.
    assert "evaluation_scores" not in man and "evaluation" not in man
    assert man["splits"] == {"split.npy": {"sha256": "cd"}}
    (old,) = man["previous_runs"]
    assert old["archived_utc"] == "2026-12-11T00:00:00Z"
    assert old["evaluation_scores"]["scoring_events"] == [event]
    assert old["evaluation"] == {"events": [{"stage": "check"}]}
    # Nothing to archive: the manifest is left as it is.
    assert archive_previous_run(man, "2026-12-12T00:00:00Z") is False
    assert len(man["previous_runs"]) == 1
