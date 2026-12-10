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
    # Cross-fitted nuisances use the label and population of their Day 2 counterparts.
    for name, (label, pop, _, base) in mod.CF_SPECS.items():
        assert (label, pop) == mod.MODEL_SPECS[base][:2], name
        assert label in mod.LEARNER_COLUMNS[name], name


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
    scored = man["scoring_events"][0]["written_utc"]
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
