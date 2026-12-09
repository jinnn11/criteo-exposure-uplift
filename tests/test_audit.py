"""Audit diagnostics on synthetic data: balance, AUC, grouped folds, duplicates, C2ST."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ceu import audit as A


def _balanced(n=200_000, k=4, p=0.85, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, k))
    t = (rng.random(n) < p).astype(np.int8)
    return x, t


def test_balanced_simulation_gives_small_z():
    x, t = _balanced()
    for j in range(x.shape[1]):
        row = A.balance_row(x[:, j], t)
        assert abs(row["z"]) < 4
        assert row["decile_chi2"]["bins"] == 10
        assert row["decile_chi2"]["p"] > 1e-4


def test_injected_imbalance_is_detected():
    x, t = _balanced(seed=1)
    x[t == 1, 0] += 0.1
    row = A.balance_row(x[:, 0], t)
    assert row["z"] > 6
    assert row["smd"] == pytest.approx(0.1, abs=0.02)
    assert row["decile_chi2"]["p"] < 1e-6


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_point_mass_at_the_min_or_max_gets_its_own_bin(side):
    rng = np.random.default_rng(2)
    x = np.where(rng.random(100_000) < 0.95, 10.0, 10.0 + side * rng.random(100_000))
    t = (rng.random(100_000) < 0.85).astype(np.int8)
    assert A.decile_chi2(x, t)["bins"] == 2
    b = A.quantile_bins(x)
    assert np.unique(b[x == 10.0]).size == 1
    assert not np.isin(b[x != 10.0], b[x == 10.0]).any()


def test_detects_imbalance_hidden_in_a_point_mass():
    rng = np.random.default_rng(8)
    n = 200_000
    t = (rng.random(n) < 0.85).astype(np.int8)
    p_mass = np.where(t == 1, 0.93, 0.95)  # treated less often at the mass point
    x = np.where(rng.random(n) < p_mass, 5.0, 5.0 + rng.random(n))
    r = A.decile_chi2(x, t)
    assert r["bins"] == 2 and r["p"] < 1e-10


def test_share_diff_z_matches_hand_computation():
    t = np.array([1] * 800 + [0] * 200, dtype=np.int8)
    ind = np.array([1] * 400 + [0] * 400 + [1] * 60 + [0] * 140, dtype=bool)
    r = A.share_diff(ind, t)
    se = np.sqrt(0.5 * 0.5 / 800 + 0.3 * 0.7 / 200)
    assert r["share_treated"] == 0.5 and r["share_control"] == 0.3
    assert r["z"] == pytest.approx(0.2 / se)
    pp = 460 / 1000
    assert r["z_pooled"] == pytest.approx(0.2 / np.sqrt(pp * (1 - pp) * (1 / 800 + 1 / 200)))


def test_auc_delong_matches_sklearn_with_ties_and_covers_truth():
    rng = np.random.default_rng(3)
    n = 20_000
    y = rng.random(n) < 0.3
    s = np.round(rng.standard_normal(n) + 0.5 * y, 1)  # rounding creates ties
    r = A.auc_delong(y, s)
    assert r["auc"] == pytest.approx(roc_auc_score(y, s), abs=1e-12)
    # Bootstrap SE as an independent check of DeLong's SE.
    aucs = []
    for _ in range(200):
        i = rng.integers(0, n, n)
        aucs.append(roc_auc_score(y[i], s[i]))
    assert r["se_delong"] == pytest.approx(np.std(aucs), rel=0.2)


def test_auc_delong_null_is_not_significant():
    rng = np.random.default_rng(4)
    y = rng.random(50_000) < 0.85
    s = rng.random(50_000)
    r = A.auc_delong(y, s)
    assert abs(r["z_vs_half"]) < 4
    assert r["ci95"][0] < 0.5 < r["ci95"][1]


def test_grouped_folds_keep_groups_together_and_are_balanced():
    rng = np.random.default_rng(5)
    keys = rng.integers(0, 2**63, size=50_000, dtype=np.uint64)
    keys = np.concatenate([keys, keys[:10_000]])  # duplicated groups
    f = A.grouped_folds(keys, 5, salt=123)
    assert np.array_equal(f[:10_000], f[50_000:])
    shares = np.bincount(f, minlength=5) / f.size
    assert np.all(np.abs(shares - 0.2) < 0.01)
    u = A.hash_unit(keys, 7)
    assert u.min() >= 0 and u.max() < 1


def _duplicated_design(n_vectors=60_000, copies=2, p=0.85, seed=6):
    """Every feature vector appears `copies` times; arms drawn independently per row."""
    rng = np.random.default_rng(seed)
    keys = np.repeat(rng.integers(0, 2**63, size=n_vectors, dtype=np.uint64), copies)
    keys = np.concatenate([keys, rng.integers(0, 2**63, size=n_vectors, dtype=np.uint64)])
    n = keys.size
    t = (rng.random(n) < p).astype(np.int8)
    y = np.zeros(n, dtype=np.int8)
    return keys, t, y


def test_duplicate_counter_on_float64_keys():
    keys, t, y = _duplicated_design(n_vectors=1000, copies=3)
    z = np.zeros_like(y)
    out = A.duplicate_profile(keys, t, y, z, z, split_seed=0, eval_share=0.3)
    assert out["distinct_feature_vectors"] == 2000
    assert out["duplicated_groups"] == 1000
    assert out["rows_in_duplicated_groups"] == 3000
    assert out["extra_copies_feature_key"] == 2000
    sizes = {b["size"]: b["groups"] for b in out["group_size_distribution"]}
    assert sizes["1"] == 1000 and sizes["3"] == 1000


def test_keep_first_shifts_arm_share_but_fv_key_flag_does_not():
    keys, t, y = _duplicated_design()
    z = np.zeros_like(y)
    out = A.duplicate_profile(keys, t, y, z, z, split_seed=0, eval_share=0.3)
    flagged_share = out["arm_share"]["treated_share_among_flagged"]
    n_flagged = out["rows_in_duplicated_groups"]
    assert abs(flagged_share - 0.85) < 4 * np.sqrt(0.85 * 0.15 / n_flagged) * 1.5
    # Keep-first on all columns drops one row of every same-arm pair: 72% of pairs are
    # both treated vs 2% both control, so the kept rows are less treated than 85%.
    kept = out["keep_first_on_all_columns_float64"]["after"]["treated_share"]
    assert kept < 0.83
    assert out["keep_first_on_all_columns_float64"]["dropped_treated_share"] > 0.95


def test_duplicate_shares_by_visit_status_and_float32_inflation():
    keys, t, y = _duplicated_design(n_vectors=2000, copies=2)
    # Visitors only among the unique vectors (the last 2,000 rows), as in the released file
    # where duplicated vectors are almost all non-visitors.
    y[-2000:-1000] = 1
    z = np.zeros_like(y)
    # A coarser key that merges each unique vector with its neighbour (like a float32 cast).
    keys32 = keys.copy()
    keys32[-2000::2] = keys32[-1999::2]
    out = A.duplicate_profile(keys, t, y, z, z, split_seed=0, eval_share=0.3, keys32=keys32)
    vis, nv = out["by_visit_status"]["visitors"], out["by_visit_status"]["nonvisitors"]
    assert vis["rows"] == 1000 and vis["rows_in_duplicated_vectors"] == 0
    assert nv["rows"] == 5000 and nv["rows_in_duplicated_vectors"] == 4000
    assert nv["share_in_duplicated_vectors"] == pytest.approx(0.8)
    f32 = out["keep_first_on_all_columns_float32"]
    f64 = out["keep_first_on_all_columns_float64"]
    extra = f32["extra_copies_dropped"] - f64["extra_copies_dropped"]
    assert f32["extra_copies_over_float64"] == extra > 0
    assert f32["inflation_over_float64"] == pytest.approx(
        f32["extra_copies_over_float64"] / f64["extra_copies_dropped"]
    )


def test_row_level_split_straddles_but_grouped_split_cannot():
    keys, t, y = _duplicated_design(n_vectors=5000)
    z = np.zeros_like(y)
    out = A.duplicate_profile(keys, t, y, z, z, split_seed=1, eval_share=0.3)
    # A pair straddles a 70/30 row split with probability 2 * 0.3 * 0.7 = 0.42.
    assert out["row_level_split_straddle"]["share_of_duplicated_groups"] == pytest.approx(
        0.42, abs=0.03
    )
    # The grouped split is not measured by the audit (no constant is written as a result).
    assert "grouped_split_straddling_groups" not in out["row_level_split_straddle"]
    folds = A.grouped_folds(keys, 10, salt=9)
    _, inv = A.group_sizes(keys)
    for g in np.unique(inv)[:200]:
        assert np.unique(folds[inv == g]).size == 1


def test_arm_runs():
    t = np.array([1, 1, 0, 0, 0, 1, 0], dtype=np.int8)
    s, e = A.arm_runs(t)
    assert s.tolist() == [0, 2, 5, 6] and e.tolist() == [2, 5, 6, 7]


@pytest.mark.parametrize("signal", [0.0, 1.0])
def test_c2st_detects_dependence_only_when_present(signal):
    rng = np.random.default_rng(7)
    n = 30_000
    x = rng.standard_normal((n, 3)).astype(np.float32)
    p = 1 / (1 + np.exp(-(1.7 + signal * x[:, 0])))
    t = (rng.random(n) < p).astype(np.int8)
    keys = rng.integers(0, 2**63, size=n, dtype=np.uint64)
    cfg = A.C2STConfig(
        folds=3,
        learning_rate=0.1,
        num_leaves=7,
        min_data_in_leaf=50,
        max_rounds=200,
        early_stopping_rounds=20,
        threads=2,
        seed=1,
    )
    oof, info = A.c2st_oof(x, t, keys, cfg, cache_dir=None, log=lambda _: None)
    res = A.c2st_summary(t, oof, keys, info, cfg)
    auc = res["auc_pooled_oof"]
    if signal == 0:
        assert abs(auc["auc"] - 0.5) < 0.03
    else:
        assert auc["auc"] > 0.65 and auc["ci95"][0] > 0.6


@pytest.mark.parametrize("df", [1, 2, 5, 9])
def test_log10_chi2_sf_matches_scipy_and_stays_finite(df):
    from scipy import stats

    for x in (10.0, 100.0, 1000.0):
        assert A.log10_chi2_sf(x, df) == pytest.approx(
            stats.chi2.logsf(x, df) / np.log(10), rel=1e-3
        )
    # Where scipy underflows, the expansion continues the scipy values smoothly.
    big = A.log10_chi2_sf(50_000.0, df)
    assert np.isfinite(big) and big < A.log10_chi2_sf(1000.0, df)


def test_weighted_auc_matches_sklearn_and_reduces_to_delong():
    rng = np.random.default_rng(11)
    n = 20_000
    y = rng.random(n) < 0.3
    s = np.round(rng.standard_normal(n) + 0.4 * y, 1)
    w = rng.uniform(0.5, 2.0, n)
    r = A.auc_weighted(y, s, w)
    assert r["auc"] == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-10)
    r1 = A.auc_weighted(y, s, np.ones(n))
    d = A.auc_delong(y, s)
    assert r1["auc"] == pytest.approx(d["auc"], abs=1e-12)
    assert r1["se_delong_weighted"] == pytest.approx(d["se_delong"], rel=1e-3)
