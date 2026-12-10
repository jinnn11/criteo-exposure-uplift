"""Nuisance models: LightGBM wrappers, grouped cross-fitting with a fold cache, and the
logistic regression on decile dummies used to cross-check the design propensity.

Folds and the inner early-stopping split are hashed on the float64 feature-vector key
(``ceu.audit.grouped_folds``, ``ceu.audit.hash_unit``), so identical feature vectors
never sit on both sides of a fit. Every model sees only the feature columns it is
given; callers pass f0-f11 and nothing post-treatment.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ceu.audit import grouped_folds, hash_unit, quantile_bins

LGB_FIXED = {"deterministic": True, "force_row_wise": True, "verbose": -1}


def lgb_params(spec: dict, threads: int, seed: int) -> dict:
    """LightGBM parameters from a model spec of configs/default.yaml (lightgbm.*)."""
    return {
        "objective": spec["objective"],
        "learning_rate": spec["learning_rate"],
        "num_leaves": spec["num_leaves"],
        "min_data_in_leaf": spec["min_data_in_leaf"],
        "num_threads": threads,
        "seed": seed,
        **LGB_FIXED,
    }


def fit_lgb(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_es: np.ndarray,
    y_es: np.ndarray,
    spec: dict,
    threads: int,
    seed: int,
    feature_names: list[str] | None = None,
    w_fit: np.ndarray | None = None,
    w_es: np.ndarray | None = None,
):
    """Fit with early stopping on (x_es, y_es); returns the booster (best iteration kept)."""
    import lightgbm as lgb

    dfit = lgb.Dataset(
        x_fit,
        label=y_fit,
        weight=w_fit,
        feature_name=feature_names or "auto",
        params={"verbose": -1},
    )
    des = lgb.Dataset(x_es, label=y_es, weight=w_es, reference=dfit)
    return lgb.train(
        lgb_params(spec, threads, seed),
        dfit,
        num_boost_round=spec["max_rounds"],
        valid_sets=[des],
        callbacks=[lgb.early_stopping(spec["early_stopping_rounds"], verbose=False)],
    )


def crossfit_lgb(
    x: np.ndarray,
    label: np.ndarray,
    keys: np.ndarray,
    fit_pop: np.ndarray | None,
    spec: dict,
    folds: int,
    inner_share: float,
    seed: int,
    threads: int,
    cache_dir: Path | None = None,
    tag: str = "model",
    weight: np.ndarray | None = None,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, list[dict]]:
    """Out-of-fold predictions for every row.

    Fold k's model is fit on rows of the other folds that are in ``fit_pop`` (all rows
    if None), outside the inner split, and stops early on the inner split's rows of
    ``fit_pop``. It predicts every row of fold k, including rows outside ``fit_pop``
    (for example visitors, for a propensity fit on non-visitors). Each fold's
    predictions are cached, keyed by the settings, so an interrupted run resumes.
    """
    from ceu.io import read_json, write_json

    fold = grouped_folds(keys, folds, seed)
    inner = hash_unit(keys, seed + 1) < inner_share
    pop = np.ones(label.size, dtype=bool) if fit_pop is None else fit_pop
    oof = np.full(label.size, np.nan)
    info = []
    settings = {"spec": spec, "folds": folds, "inner_share": inner_share, "seed": seed}
    settings["weighted"] = weight is not None
    for k in range(folds):
        test = fold == k
        pred_file = cache_dir / f"{tag}_fold{k}.npy" if cache_dir else None
        info_file = cache_dir / f"{tag}_fold{k}.json" if cache_dir else None
        if pred_file is not None and pred_file.exists() and info_file.exists():
            rec = read_json(info_file)
            if rec.get("settings") == settings and rec.get("n_test") == int(test.sum()):
                oof[test] = np.load(pred_file)
                info.append(rec)
                log(f"[{tag}] fold {k}: cached")
                continue
        fit = (~test) & (~inner) & pop
        es = (~test) & inner & pop
        booster = fit_lgb(
            x[fit],
            label[fit],
            x[es],
            label[es],
            spec,
            threads,
            seed + k,
            w_fit=None if weight is None else weight[fit],
            w_es=None if weight is None else weight[es],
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
        log(f"[{tag}] fold {k}: best_iteration={rec['best_iteration']}")
    return oof, info


# ---------------------------------------------------------------------------
# Logistic regression on decile dummies (cross-check of the design propensity)
# ---------------------------------------------------------------------------
def decile_codes(x: np.ndarray, bins: int = 10) -> tuple[np.ndarray, list[int]]:
    """Per-feature bin codes (``ceu.audit.quantile_bins``, recoded 0..m-1) on the rows given."""
    codes = np.empty(x.shape, dtype=np.int16)
    sizes = []
    for j in range(x.shape[1]):
        b = quantile_bins(x[:, j], bins)
        _, inv = np.unique(b, return_inverse=True)
        codes[:, j] = inv
        sizes.append(int(inv.max()) + 1)
    return codes, sizes


def _onehot(codes: np.ndarray, sizes: list[int]):
    """Sparse one-hot design without each feature's first bin (the intercept carries it)."""
    from scipy import sparse

    n = codes.shape[0]
    offsets = np.concatenate([[0], np.cumsum(np.asarray(sizes) - 1)[:-1]])
    c = codes.astype(np.int32)
    keep = c > 0
    rows = np.nonzero(keep)[0].astype(np.int32)
    cols = (c + offsets[None, :].astype(np.int32) - 1)[keep]
    data = np.ones(rows.size, dtype=np.float64)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, int(sum(sizes) - len(sizes))))


def crossfit_logistic_deciles(
    codes: np.ndarray,
    sizes: list[int],
    label: np.ndarray,
    keys: np.ndarray,
    fit_pop: np.ndarray,
    folds: int,
    seed: int,
    log: Callable[[str], None] = print,
) -> tuple[np.ndarray, list[dict]]:
    """Unpenalized logistic regression of ``label`` on decile dummies, cross-fitted.

    Fold k's model is fit on ``fit_pop`` rows of the other folds (all of them: an
    unpenalized model needs no early stopping) and predicts every row of fold k.
    """
    from sklearn.linear_model import LogisticRegression

    fold = grouped_folds(keys, folds, seed)
    oof = np.full(label.size, np.nan)
    info = []
    for k in range(folds):
        test = fold == k
        fit = (~test) & fit_pop
        model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000, tol=1e-8)  # unpenalized
        model.fit(_onehot(codes[fit], sizes), label[fit])
        oof[test] = model.predict_proba(_onehot(codes[test], sizes))[:, 1]
        info.append({"fold": k, "n_fit": int(fit.sum()), "n_iter": int(model.n_iter_[0])})
        log(f"[logistic deciles] fold {k}: n_iter={info[-1]['n_iter']}")
    return oof, info


def fit_decile_bins(x: np.ndarray, bins: int = 10, min_point_share: float = 0.01) -> list[dict]:
    """Per-feature bin edges and point masses learned on the rows given.

    The same rule as ``ceu.audit.quantile_bins``, kept so that it can be applied to new
    rows: ``apply_decile_bins(x, fit_decile_bins(x))`` reproduces quantile_bins column by
    column. Used where bins are learned on training rows and applied to validation and
    evaluation rows.
    """
    qs = np.linspace(0, 1, bins + 1)[1:-1]
    specs = []
    for j in range(x.shape[1]):
        col = x[:, j]
        edges = np.unique(np.quantile(col, qs))
        idx = np.searchsorted(edges, col, side="left")
        on_edge = (idx < edges.size) & (col == edges[np.minimum(idx, edges.size - 1)])
        heavy = np.bincount(idx[on_edge], minlength=edges.size) >= min_point_share * col.size
        specs.append({"edges": edges, "heavy": heavy})
    return specs


def apply_decile_bins(x: np.ndarray, specs: list[dict]) -> tuple[np.ndarray, list[int]]:
    """Raw bin codes 0..2E (E edges per feature) and the code-space size per feature."""
    codes = np.empty(x.shape, dtype=np.int16)
    sizes = []
    for j, s in enumerate(specs):
        edges, heavy = s["edges"], s["heavy"]
        col = x[:, j]
        idx = np.searchsorted(edges, col, side="left")
        last = np.minimum(idx, edges.size - 1)
        on_edge = (idx < edges.size) & (col == edges[last])
        codes[:, j] = 2 * idx + (on_edge & heavy[last])
        sizes.append(2 * edges.size + 1)
    return codes, sizes


def fit_logistic_deciles(codes: np.ndarray, sizes: list[int], label: np.ndarray):
    """Unpenalized logistic regression on decile dummies (one fit, no cross-fitting).

    A code that never occurs in the fitting rows gives an all-zero column, whose
    coefficient stays at 0 (its gradient is zero), so such rows get the reference bin.
    """
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=1000, tol=1e-8)  # unpenalized
    model.fit(_onehot(codes, sizes), label)
    return model


def predict_logistic_deciles(model, codes: np.ndarray, sizes: list[int]) -> np.ndarray:
    return model.predict_proba(_onehot(codes, sizes))[:, 1]


def predict_logistic_saved(npz_path, x64: np.ndarray, feature_names: list[str]) -> np.ndarray:
    """Predictions of the saved decile-dummy logistic model (``data/models/p_nv_logit.npz``).

    ``x64`` holds the exact float64 features in ``feature_names`` order; the bins are the
    ones learned on the fit rows and stored with the coefficients.
    """
    z = np.load(npz_path)
    specs = [{"edges": z[f"edges_{f}"], "heavy": z[f"heavy_{f}"]} for f in feature_names]
    codes, sizes = apply_decile_bins(x64, specs)
    if list(sizes) != [int(s) for s in z["sizes"]]:
        raise ValueError("bin code space differs from the saved model's")
    logit = _onehot(codes, sizes) @ z["coef"] + float(np.ravel(z["intercept"])[0])
    return 1.0 / (1.0 + np.exp(-logit))
