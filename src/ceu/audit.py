"""Result 0 audit, descriptive half: balance by stratum, a classifier two-sample test,
the duplicate profile on the float64 feature-vector key, and the row-order profile.

Nothing here fits a model that the policy pipeline uses, and nothing here writes a
file that the policy pipeline reads.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from ceu.data import _mix64_array


# ---------------------------------------------------------------------------
# Balance
# ---------------------------------------------------------------------------
def _moments(x: np.ndarray) -> tuple[int, float, float]:
    n = x.size
    m = float(x.mean(dtype=np.float64))
    v = float(x.var(dtype=np.float64, ddof=1)) if n > 1 else float("nan")
    return n, m, v


def log10_chi2_sf(chi2: float, df: int) -> float:
    """log10 of the chi-square upper tail, finite even when the p-value underflows.

    Uses scipy where it is finite; otherwise the asymptotic expansion of the upper
    incomplete gamma function, log Q(s, z) ~ (s-1) log z - z - log Gamma(s)
    + log(1 + (s-1)/z + (s-1)(s-2)/z^2), with s = df/2 and z = chi2/2.
    """
    from scipy.special import gammaln

    lp = float(stats.chi2.logsf(chi2, df))
    if np.isfinite(lp):
        return lp / np.log(10)
    s, z = df / 2.0, chi2 / 2.0
    corr = 1 + (s - 1) / z + (s - 1) * (s - 2) / z**2
    return float(((s - 1) * np.log(z) - z - gammaln(s) + np.log(corr)) / np.log(10))


def quantile_bins(x: np.ndarray, bins: int = 10, min_point_share: float = 0.01) -> np.ndarray:
    """Bin index at the pooled quantiles, with heavy point masses in their own bins.

    Edges are the unique deciles, so mass points collapse duplicate edges. A value
    lying exactly on an edge and holding at least ``min_point_share`` of the rows
    (a point mass, e.g. 95% of rows at a feature's minimum or maximum) gets its own
    bin; other values on an edge go to the interval below it. Bin indices are not
    contiguous; empty bins are dropped by the caller.
    """
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    edges = np.unique(np.quantile(x, qs))
    idx = np.searchsorted(edges, x, side="left")  # number of edges strictly below x
    on_edge = (idx < edges.size) & (x == edges[np.minimum(idx, edges.size - 1)])
    heavy = np.bincount(idx[on_edge], minlength=edges.size) >= min_point_share * x.size
    return 2 * idx + (on_edge & heavy[np.minimum(idx, edges.size - 1)])


def decile_chi2(x: np.ndarray, t: np.ndarray, bins: int = 10) -> dict:
    """Chi-square test of arm x bin independence on pooled-decile bins (see quantile_bins)."""
    b = quantile_bins(x, bins)
    k = int(b.max()) + 1
    table = np.bincount(b * 2 + t.astype(np.int64), minlength=2 * k).reshape(k, 2)
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2:
        return {"bins": int(table.shape[0]), "chi2": 0.0, "df": 0, "p": 1.0, "cramers_v": 0.0}
    n = table.sum()
    expected = table.sum(axis=1, keepdims=True) * table.sum(axis=0, keepdims=True) / n
    chi2 = float(((table - expected) ** 2 / expected).sum())
    df = table.shape[0] - 1
    return {
        "bins": int(table.shape[0]),
        "chi2": chi2,
        "df": int(df),
        "p": float(stats.chi2.sf(chi2, df)),
        "log10_p": log10_chi2_sf(chi2, df),
        "cramers_v": float(np.sqrt(chi2 / n)),
    }


def balance_row(x: np.ndarray, t: np.ndarray, bins: int = 10) -> dict:
    """SMD, Welch z and the decile-bin chi-square for one feature in one population."""
    t = t.astype(bool)
    n1, m1, v1 = _moments(x[t])
    n0, m0, v0 = _moments(x[~t])
    diff = m1 - m0
    se = np.sqrt(v1 / n1 + v0 / n0)
    return {
        "n_treated": n1,
        "n_control": n0,
        "mean_treated": m1,
        "mean_control": m0,
        "sd_treated": float(np.sqrt(v1)),
        "sd_control": float(np.sqrt(v0)),
        "smd": float(diff / np.sqrt((v1 + v0) / 2)) if v1 + v0 > 0 else 0.0,
        "z": float(diff / se) if se > 0 else 0.0,
        "decile_chi2": decile_chi2(x, t, bins),
    }


def share_diff(ind: np.ndarray, t: np.ndarray) -> dict:
    """Share of an indicator by arm, with the unpooled two-sample z."""
    t = t.astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    p1 = float(ind[t].mean()) if n1 else float("nan")
    p0 = float(ind[~t].mean()) if n0 else float("nan")
    if n1 == 0 or n0 == 0:  # an empty arm: shares are reported, no test is possible
        z = z_pooled = float("nan")
    else:
        se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
        pp = (p1 * n1 + p0 * n0) / (n1 + n0)
        se_pooled = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n0))
        z = float((p1 - p0) / se) if se > 0 else 0.0
        z_pooled = float((p1 - p0) / se_pooled) if se_pooled > 0 else 0.0
    return {
        "share_treated": p1,
        "share_control": p0,
        "diff_pp": 100 * (p1 - p0),
        "z": z,
        "z_pooled": z_pooled,
        "n_treated": n1,
        "n_control": n0,
    }


# ---------------------------------------------------------------------------
# AUC with DeLong standard error
# ---------------------------------------------------------------------------
def auc_delong(y: np.ndarray, s: np.ndarray) -> dict:
    """AUC of score s for binary label y, with DeLong's SE (midranks; O(n log n)).

    Also returns the SE under the null of no separation (Mann-Whitney), the z
    against AUC = 0.5 and its two-sided p-value.
    """
    y = np.asarray(y).astype(bool)
    s = np.asarray(s, dtype=np.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    r = stats.rankdata(s)
    r1 = stats.rankdata(s[y])
    r0 = stats.rankdata(s[~y])
    v10 = (r[y] - r1) / n0
    v01 = 1.0 - (r[~y] - r0) / n1
    auc = float(v10.mean())
    se = float(np.sqrt(v10.var(ddof=1) / n1 + v01.var(ddof=1) / n0))
    se0 = float(np.sqrt((n1 + n0 + 1) / (12.0 * n1 * n0)))
    z0 = (auc - 0.5) / se0
    return {
        "auc": auc,
        "se_delong": se,
        "ci95": [auc - 1.959964 * se, auc + 1.959964 * se],
        "se_null": se0,
        "z_vs_half": float(z0),
        "p_vs_half_two_sided": float(2 * stats.norm.sf(abs(z0))),
        "log10_p_vs_half": float((np.log(2) + stats.norm.logsf(abs(z0))) / np.log(10)),
        "n_pos": n1,
        "n_neg": n0,
    }


def auc_weighted(y: np.ndarray, s: np.ndarray, w: np.ndarray) -> dict:
    """Weighted AUC with a weighted DeLong SE (weights treated as fixed; ties count half).

    AUC_w = sum_{i pos, j neg} w_i w_j [1(s_j < s_i) + 0.5 * 1(s_j = s_i)] / (W_pos W_neg).
    """
    y = np.asarray(y).astype(bool)
    w = np.asarray(w, dtype=np.float64)
    _, inv = np.unique(np.asarray(s, dtype=np.float64), return_inverse=True)
    m = int(inv.max()) + 1
    wp = np.bincount(inv[y], weights=w[y], minlength=m)
    wn = np.bincount(inv[~y], weights=w[~y], minlength=m)
    big_p, big_n = wp.sum(), wn.sum()
    below_n = np.cumsum(wn) - wn  # negative weight strictly below each score
    above_p = big_p - np.cumsum(wp)  # positive weight strictly above each score
    v10 = (below_n + 0.5 * wn) / big_n  # per score value, for positives
    v01 = (above_p + 0.5 * wp) / big_p  # per score value, for negatives
    auc = float((wp * v10).sum() / big_p)
    var = (w[y] ** 2 * (v10[inv[y]] - auc) ** 2).sum() / big_p**2
    var += (w[~y] ** 2 * (v01[inv[~y]] - auc) ** 2).sum() / big_n**2
    se = float(np.sqrt(var))
    return {
        "auc": auc,
        "se_delong_weighted": se,
        "ci95": [auc - 1.959964 * se, auc + 1.959964 * se],
    }


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-15) -> float:
    p = np.clip(np.asarray(p, dtype=np.float64), eps, 1 - eps)
    y = np.asarray(y, dtype=np.float64)
    return float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean())


# ---------------------------------------------------------------------------
# Hash-based grouped folds
# ---------------------------------------------------------------------------
def hash_unit(keys: np.ndarray, salt: int) -> np.ndarray:
    """Map uint64 keys to U(0,1) pseudo-random numbers, deterministically per (key, salt)."""
    k = np.asarray(keys, dtype=np.uint64) ^ np.uint64(salt & ((1 << 64) - 1))
    h = _mix64_array(_mix64_array(k))
    return (h >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def grouped_folds(keys: np.ndarray, n_folds: int, salt: int) -> np.ndarray:
    """Fold index in 0..n_folds-1, constant within a feature-vector group."""
    return np.minimum((hash_unit(keys, salt) * n_folds).astype(np.int64), n_folds - 1)


# ---------------------------------------------------------------------------
# Classifier two-sample test (C2ST)
# ---------------------------------------------------------------------------
@dataclass
class C2STConfig:
    folds: int = 5
    learning_rate: float = 0.1
    num_leaves: int = 63
    min_data_in_leaf: int = 200
    max_rounds: int = 1000
    early_stopping_rounds: int = 50
    inner_val_share: float = 0.10
    threads: int = 5
    seed: int = 20261209


def c2st_oof(
    x: np.ndarray,
    t: np.ndarray,
    keys: np.ndarray,
    cfg: C2STConfig,
    cache_dir: Path | None = None,
    tag: str = "pop",
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold LightGBM predictions of T from X, with folds grouped by fv_key.

    Each fold's predictions and training log are cached under ``cache_dir`` so an
    interrupted run resumes at the next fold.
    """
    import lightgbm as lgb

    from ceu.io import read_json, write_json

    fold = grouped_folds(keys, cfg.folds, cfg.seed)
    inner = hash_unit(keys, cfg.seed + 1) < cfg.inner_val_share
    oof = np.full(t.size, np.nan)
    info = []
    settings = {k: v for k, v in asdict(cfg).items() if k != "threads"}
    for k in range(cfg.folds):
        pred_file = cache_dir / f"c2st_{tag}_fold{k}.npy" if cache_dir else None
        info_file = cache_dir / f"c2st_{tag}_fold{k}.json" if cache_dir else None
        test = fold == k
        if (
            pred_file is not None
            and pred_file.exists()
            and info_file.exists()
            and read_json(info_file).get("settings") == settings
            and read_json(info_file).get("n_test") == int(test.sum())
        ):
            oof[test] = np.load(pred_file)
            info.append(read_json(info_file))
            log(f"[c2st {tag}] fold {k}: cached")
            continue
        fit = (~test) & (~inner)
        es = (~test) & inner
        params = {
            "objective": "binary",
            "learning_rate": cfg.learning_rate,
            "num_leaves": cfg.num_leaves,
            "min_data_in_leaf": cfg.min_data_in_leaf,
            "num_threads": cfg.threads,
            "seed": cfg.seed + k,
            "deterministic": True,
            "force_row_wise": True,
            "verbose": -1,
        }
        dfit = lgb.Dataset(x[fit], label=t[fit], params={"verbose": -1})
        des = lgb.Dataset(x[es], label=t[es], reference=dfit)
        booster = lgb.train(
            params,
            dfit,
            num_boost_round=cfg.max_rounds,
            valid_sets=[des],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        p = booster.predict(x[test], num_iteration=booster.best_iteration)
        oof[test] = p
        rec = {
            "fold": k,
            "n_fit": int(fit.sum()),
            "n_early_stop": int(es.sum()),
            "n_test": int(test.sum()),
            "best_iteration": int(booster.best_iteration),
            "early_stop_logloss": float(booster.best_score["valid_0"]["binary_logloss"]),
            "settings": settings,
        }
        info.append(rec)
        if pred_file is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(pred_file, p)
            write_json(rec, info_file)
        log(f"[c2st {tag}] fold {k}: best_iteration={rec['best_iteration']}")
    return oof, info


def c2st_summary(t: np.ndarray, oof: np.ndarray, keys: np.ndarray, info: list[dict], cfg) -> dict:
    """AUC (pooled out-of-fold, DeLong CI; and per fold) and log-loss vs the constant."""
    fold = grouped_folds(keys, cfg.folds, cfg.seed)
    pooled = auc_delong(t, oof)
    per_fold = []
    for k in range(cfg.folds):
        m = fold == k
        a = auc_delong(t[m], oof[m])
        per_fold.append({**info[k], "auc": a["auc"], "se_delong": a["se_delong"]})
    p_const = float(t.mean())
    return {
        "auc_pooled_oof": pooled,
        "auc_mean_of_folds": float(np.mean([f["auc"] for f in per_fold])),
        "per_fold": per_fold,
        "logloss_oof": log_loss(t, oof),
        "logloss_constant_treated_share": log_loss(t, np.full(t.size, p_const)),
        "treated_share": p_const,
        "n": int(t.size),
    }


# ---------------------------------------------------------------------------
# Duplicates on the float64 feature-vector key
# ---------------------------------------------------------------------------
def group_sizes(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-row size of its key group, and the per-row group index."""
    _, inv, cnt = np.unique(keys, return_inverse=True, return_counts=True)
    return cnt[inv], inv


def _rates(t: np.ndarray, y: np.ndarray) -> dict:
    t = t.astype(bool)
    n1, n0 = int(t.sum()), int((~t).sum())
    y1 = float(y[t].mean()) if n1 else float("nan")
    y0 = float(y[~t].mean()) if n0 else float("nan")
    return {
        "rows": n1 + n0,
        "treated_share": n1 / (n1 + n0) if n1 + n0 else float("nan"),
        "visit_rate_treated": y1,
        "visit_rate_control": y0,
        "itt_visit_pp": 100 * (y1 - y0),
        "rel_lift_visit_pct": 100 * (y1 / y0 - 1) if y0 else float("nan"),
    }


def exact_duplicate_rows(keys: np.ndarray, code: np.ndarray) -> dict:
    """'Exact duplicate rows' on all columns: rows equal on (feature key, T, C, Y, D).

    Returns the number of extra copies (what keep-first deduplication drops) and a
    boolean mask of the rows keep-first keeps (first occurrence in file order).
    """
    order = np.lexsort((np.arange(keys.size), code, keys))
    sk, sc = keys[order], code[order]
    new_group = np.ones(keys.size, dtype=bool)
    new_group[1:] = (sk[1:] != sk[:-1]) | (sc[1:] != sc[:-1])
    keep = np.zeros(keys.size, dtype=bool)
    keep[order[new_group]] = True  # first row of each group in file order
    return {"extra_copies": int(keys.size - new_group.sum()), "keep_first_mask": keep}


def duplicate_profile(
    keys: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    d: np.ndarray,
    c: np.ndarray,
    split_seed: int,
    eval_share: float,
    keys32: np.ndarray | None = None,
) -> dict:
    """Duplicate profile on fv_key (float64), the keep-first artifact and the drop-all rule."""
    n = keys.size
    size, inv = group_sizes(keys)
    flagged = size > 1
    t_b = t.astype(bool)
    n_groups = int(inv.max()) + 1
    gsize = np.bincount(inv)
    bands = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 9), (10, 99), (100, None)]
    dist = []
    for lo, hi in bands:
        m = (gsize >= lo) if hi is None else (gsize >= lo) & (gsize <= hi)
        dist.append(
            {
                "size": f"{lo}+" if hi is None else (str(lo) if lo == hi else f"{lo}-{hi}"),
                "groups": int(m.sum()),
                "rows": int(gsize[m].sum()),
            }
        )

    # Arm composition of duplicated groups vs independent assignment at the file share.
    p = float(t_b.mean())
    treated_in_group = np.bincount(inv, weights=t_b.astype(np.float64))
    dup = gsize > 1
    m_sizes, k_treated = gsize[dup], treated_in_group[dup]
    pure = (k_treated == 0) | (k_treated == m_sizes)
    expected_pure = (p**m_sizes + (1 - p) ** m_sizes).sum()
    two = m_sizes == 2
    obs_two = np.bincount(k_treated[two].astype(np.int64), minlength=3)[::-1]  # TT, TC, CC
    exp_two = two.sum() * np.array([p * p, 2 * p * (1 - p), (1 - p) ** 2])
    chi2_two = float(((obs_two - exp_two) ** 2 / exp_two).sum()) if two.any() else float("nan")

    # Row-level random split (what a non-grouped split would do).
    rng = np.random.default_rng(split_seed)
    in_eval = rng.random(n) < eval_share
    eval_per_group = np.bincount(inv, weights=in_eval.astype(np.float64))
    straddle = dup & (eval_per_group > 0) & (eval_per_group < gsize)

    code = (t.astype(np.int64) << 3) | (c.astype(np.int64) << 2) | (y.astype(np.int64) << 1)
    code |= d.astype(np.int64)
    ex64 = exact_duplicate_rows(keys, code)
    keep64 = ex64["keep_first_mask"]
    dropped64 = ~keep64

    # Who sits in duplicated vectors: dropping them all (R3) removes these shares.
    by_visit = {}
    for name, m in (("visitors", y == 1), ("nonvisitors", y == 0)):
        by_visit[name] = {
            "rows": int(m.sum()),
            "rows_in_duplicated_vectors": int((flagged & m).sum()),
            "share_in_duplicated_vectors": float(flagged[m].mean()) if m.any() else float("nan"),
            "flagged_share_by_arm": share_diff(flagged[m], t_b[m]),
        }

    out = {
        "rows": n,
        "distinct_feature_vectors": n_groups,
        "duplicated_groups": int(dup.sum()),
        "rows_in_duplicated_groups": int(flagged.sum()),
        "share_rows_in_duplicated_groups": float(flagged.mean()),
        "extra_copies_feature_key": int(n - n_groups),
        "max_group_size": int(gsize.max()),
        "group_size_distribution": dist,
        "arm_share": {
            "treated_share_all_rows": p,
            "treated_share_among_flagged": float(t_b[flagged].mean()),
            "treated_share_among_unique": float(t_b[~flagged].mean()),
            "flagged_share_by_arm": share_diff(flagged, t_b),
            "note": "flagged = the row's float64 feature vector occurs more than once in the file",
        },
        "within_group_arm_concordance": {
            "duplicated_groups": int(dup.sum()),
            "arm_pure_groups": int(pure.sum()),
            "arm_pure_expected_if_independent": float(expected_pure),
            "size2_groups_TT_TC_CC_observed": obs_two.tolist(),
            "size2_groups_TT_TC_CC_expected_if_independent": exp_two.tolist(),
            "size2_chi2_df2": chi2_two,
            "size2_log10_p": log10_chi2_sf(chi2_two, 2) if two.any() else float("nan"),
        },
        "outcomes_flagged_vs_unique": {
            "flagged": _rates(t[flagged], y[flagged])
            | {"exposure_rate_treated": float(d[flagged & t_b].mean())},
            "unique": _rates(t[~flagged], y[~flagged])
            | {"exposure_rate_treated": float(d[~flagged & t_b].mean())},
        },
        "by_visit_status": by_visit,
        "row_level_split_straddle": {
            "eval_share": eval_share,
            "seed": split_seed,
            "straddling_groups": int(straddle.sum()),
            "rows_in_straddling_groups": int(gsize[straddle].sum()),
            "share_of_duplicated_groups": float(straddle.sum() / dup.sum()),
            "note": "A seeded row-level random split, for comparison. The primary split assigns "
            "whole fv_key groups; that none straddle it is asserted on the saved split by "
            "tests/test_leakage.py, not measured here.",
        },
        "keep_first_on_all_columns_float64": {
            "extra_copies_dropped": ex64["extra_copies"],
            "share_of_rows_dropped": ex64["extra_copies"] / n,
            "dropped_treated_nonvisitor_share": float((t_b & (y == 0))[dropped64].mean()),
            "dropped_treated_share": float(t_b[dropped64].mean()),
            "after": _rates(t[keep64], y[keep64]),
        },
        "drop_all_flagged_rows": _rates(t[~flagged], y[~flagged]),
        "full_file": _rates(t, y),
    }
    if keys32 is not None:
        ex32 = exact_duplicate_rows(keys32, code)
        keep32 = ex32["keep_first_mask"]
        extra_over_64 = ex32["extra_copies"] - ex64["extra_copies"]
        out["keep_first_on_all_columns_float32"] = {
            "note": "Same rule after casting features to float32, which merges distinct vectors.",
            "distinct_feature_vectors_float32": int(np.unique(keys32).size),
            "extra_copies_dropped": ex32["extra_copies"],
            "extra_copies_over_float64": extra_over_64,
            "inflation_over_float64": (
                extra_over_64 / ex64["extra_copies"] if ex64["extra_copies"] else float("nan")
            ),
            "share_of_rows_dropped": ex32["extra_copies"] / n,
            "dropped_treated_nonvisitor_share": float((t_b & (y == 0))[~keep32].mean()),
            "dropped_treated_share": float(t_b[~keep32].mean()),
            "after": _rates(t[keep32], y[keep32]),
        }
    return out


# ---------------------------------------------------------------------------
# Row order
# ---------------------------------------------------------------------------
def arm_runs(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end (exclusive) of each maximal run of constant treatment in file order."""
    starts = np.r_[0, np.flatnonzero(np.diff(t) != 0) + 1]
    ends = np.r_[starts[1:], t.size]
    return starts, ends


# ---------------------------------------------------------------------------
# Design check extras (report-only): calibration slope, fold-nested weights
# ---------------------------------------------------------------------------
def calibration_slope(y: np.ndarray, p: np.ndarray, bins: int = 10, iters: int = 50) -> dict:
    """How spread out predicted probabilities are against the observed labels.

    ``logistic``: the recalibration slope b of P(y = 1) = sigmoid(a + b logit p), fit by
    Newton's method (b < 1: predictions too spread out, b > 1: too compressed), with its
    model-based SE. ``binned``: the slope of the observed share on the mean prediction
    over quantile bins of p (weighted least squares, weights = rows per bin).
    """
    y = np.asarray(y, dtype=np.float64)
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    lp = np.log(pc / (1 - pc))
    a = float(np.log(y.mean() / (1 - y.mean())) - lp.mean())
    b = 1.0
    for _ in range(iters):
        mu = 1.0 / (1.0 + np.exp(-(a + b * lp)))
        r = y - mu
        v = mu * (1 - mu)
        g = np.array([r.sum(), (r * lp).sum()])
        h = np.array([[v.sum(), (v * lp).sum()], [(v * lp).sum(), (v * lp * lp).sum()]])
        step = np.linalg.solve(h, g)
        a, b = a + step[0], b + step[1]
        if np.abs(step).max() < 1e-10:
            break
    cov = np.linalg.inv(h)
    edges = np.unique(np.quantile(pc, np.linspace(0, 1, bins + 1)[1:-1]))
    idx = np.searchsorted(edges, pc, side="right")
    n = np.bincount(idx).astype(np.float64)
    keep = n > 0
    mp = np.bincount(idx, weights=pc)[keep] / n[keep]
    sh = np.bincount(idx, weights=y)[keep] / n[keep]
    w = n[keep]
    xm, ym = np.average(mp, weights=w), np.average(sh, weights=w)
    binned = float(np.sum(w * (mp - xm) * (sh - ym)) / np.sum(w * (mp - xm) ** 2))
    return {
        "logistic_slope": float(b),
        "logistic_slope_se": float(np.sqrt(cov[1, 1])),
        "logistic_intercept": float(a),
        "binned_slope": binned,
        "bins": int(keep.sum()),
    }


def fold_pairs(n_folds: int) -> list[tuple[int, int]]:
    return [(j, k) for j in range(n_folds) for k in range(j + 1, n_folds)]


def nested_predictions(k: int, pair_preds: dict, fold: np.ndarray, n_folds: int) -> np.ndarray:
    """Predictions for every row outside fold k from models that never saw fold k.

    ``pair_preds[(a, b)]`` (a < b) holds, in row order, the predictions for the rows of
    folds a and b of a model fit without both folds. A row of fold j != k gets the
    prediction of the model fit without folds j and k; rows of fold k get NaN.
    """
    out = np.full(fold.size, np.nan)
    for j in range(n_folds):
        if j == k:
            continue
        a, b = min(j, k), max(j, k)
        rows = (fold == a) | (fold == b)
        out[fold == j] = pair_preds[(a, b)][fold[rows] == j]
    return out
