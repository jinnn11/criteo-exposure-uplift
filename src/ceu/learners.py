"""Targeting policies P0-P11 (PREREGISTRATION.md, section 4): the uplift learners, the
per-exposure learners, and the training pseudo-outcomes of the DR and DR-Wald learners.

- P5 S-learner: one binary LightGBM on [X, T]; score f(x, 1) - f(x, 0).
- P6 T-learner: mu1(x) - mu0(x) from the outcome models of P1 and P3.
- P7 X-learner (Kunzel et al. 2019): imputed effects Y - mu0(x) on treated rows and
  mu1(x) - Y on control rows, one L2 model per arm, combined as g tau0 + (1 - g) tau1
  with g the treated share of the training rows.
- P8 DR-learner (Kennedy 2023): L2 regression on X of the AIPW pseudo-outcome
  Gamma^Y = m1 - m0 + T (Y - m1) / p - (1 - T) (Y - m0) / (1 - p), with 2-fold
  cross-fitted nuisances and p the design propensity p_nv.
- P9 ratio: ITT*(x) / max(e(x), f), f a percentile of e on the validation fold.
- P10 DR-Wald: L2 regression on X of
  psi = theta_pre + (Gamma^Y - theta_pre Gamma^D) / max(e, f), with
  Gamma^D = e + T (D - e) / p and theta_pre the P9 score with the 1st-percentile floor.
- P11 mixed cost: ITT*(x) / (lambda + e(x)).

Every function takes numpy arrays and a LightGBM spec (``configs/default.yaml`` →
``lightgbm.*``), so the unit tests run the same code on simulated data with small
settings. Feature matrices hold the twelve features only; the S-learner appends the
assignment T. No outcome or exposure column ever enters a feature matrix.
"""

from __future__ import annotations

import numpy as np

from ceu.audit import hash_unit
from ceu.nuisance import fit_lgb

# Policy ID -> column of the scores files. P1, P3, P4 and P4b are the nuisance models'
# own predictions and are stored once, under the nuisance name.
POLICY_COLUMNS: dict[str, str] = {
    "P0": "P0_random",
    "P1": "mu0",
    "P2": "P2_threshold",
    "P3": "mu1",
    "P4": "e",
    "P4b": "e_minus",
    "P5": "P5_s_learner",
    "P6": "P6_t_learner",
    "P7": "P7_x_learner",
    "P8": "P8_dr_learner",
    "P9_f0.1": "P9_ratio_f0.1",
    "P9_f1": "P9_ratio_f1",
    "P9_f5": "P9_ratio_f5",
    "P10": "P10_dr_wald",
    "P11_l0.01": "P11_mixed_l0.01",
    "P11_l0.03": "P11_mixed_l0.03",
    "P11_l0.1": "P11_mixed_l0.1",
}
POLICY_NAMES: dict[str, str] = {
    "P0": "random",
    "P1": "baseline mu0(x)",
    "P2": "threshold -|mu0(x) - 0.5|",
    "P3": "response mu1(x)",
    "P4": "reach e(x), exposure labels of treated users",
    "P4b": "reach e_minus(x), exposure labels of treated non-visitors",
    "P5": "S-learner",
    "P6": "T-learner",
    "P7": "X-learner",
    "P8": "DR-learner",
    "P9_f0.1": "per-exposure ratio, floor at the 0.1th percentile of e (validation)",
    "P9_f1": "per-exposure ratio, floor at the 1st percentile of e (validation)",
    "P9_f5": "per-exposure ratio, floor at the 5th percentile of e (validation)",
    "P10": "per-exposure DR-Wald, floor at the 1st percentile of e (validation)",
    "P11_l0.01": "mixed cost, lambda = 0.01",
    "P11_l0.03": "mixed cost, lambda = 0.03",
    "P11_l0.1": "mixed cost, lambda = 0.1",
}
ITT_CANDIDATES = ["P5", "P6", "P7", "P8"]
TAU_RATIO = ["P9_f0.1", "P9_f1", "P9_f5"]
TAU_CANDIDATES = [*TAU_RATIO, "P10"]
# Nuisance predictions of the training models stored next to the scores; evaluation
# needs them for HT weights (p_nv), exposure budgets (e) and the R2 re-weighting.
NUISANCE_COLUMNS = ["p_nv", "p_nv_logit", "p_all", "mu0", "mu1", "e", "e_minus", "a_hat"]


def floor_key(pct: float) -> str:
    return f"f{pct:g}"


def lambda_key(lam: float) -> str:
    return f"l{lam:g}"


def predict(booster, x: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
    """Predictions at the best iteration (models saved at it have no later trees)."""
    it = getattr(booster, "best_iteration", 0)
    num_iteration = it if it and it > 0 else None
    out = np.empty(x.shape[0], dtype=np.float64)
    for s in range(0, x.shape[0], chunk):
        out[s : s + chunk] = booster.predict(x[s : s + chunk], num_iteration=num_iteration)
    return out


# ---------------------------------------------------------------------------
# Scores that need no fitting
# ---------------------------------------------------------------------------
def threshold_score(mu0: np.ndarray) -> np.ndarray:
    return -np.abs(np.asarray(mu0, dtype=np.float64) - 0.5)


def ratio_score(itt: np.ndarray, e: np.ndarray, floor: float) -> np.ndarray:
    """P9: incremental visits per exposed user, ITT(x) / max(e(x), f)."""
    if floor <= 0:
        raise ValueError("the floor must be positive")
    return np.asarray(itt, dtype=np.float64) / np.maximum(np.asarray(e, dtype=np.float64), floor)


def mixed_score(itt: np.ndarray, e: np.ndarray, lam: float) -> np.ndarray:
    """P11: ITT(x) / (lambda + e(x)), the ranking for cost c_user + c_exp e(x)."""
    return np.asarray(itt, dtype=np.float64) / (lam + np.asarray(e, dtype=np.float64))


def floors_from_validation(e_val: np.ndarray, percentiles) -> dict[str, float]:
    """Floors f at percentiles of e over all validation users (numpy 'linear' method)."""
    return {floor_key(p): float(np.percentile(e_val, p)) for p in percentiles}


# ---------------------------------------------------------------------------
# S-learner (P5)
# ---------------------------------------------------------------------------
def s_matrix(x: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    tcol = np.broadcast_to(np.asarray(t, dtype=x.dtype), (x.shape[0],))
    return np.column_stack([x, tcol])


def fit_s_learner(
    x_fit, t_fit, y_fit, x_es, t_es, y_es, spec, threads, seed, feature_names: list[str]
):
    """One binary LightGBM of Y on [X, T]; early stopping on (x_es, t_es, y_es)."""
    return fit_lgb(
        s_matrix(x_fit, t_fit),
        y_fit,
        s_matrix(x_es, t_es),
        y_es,
        spec,
        threads,
        seed,
        feature_names=[*feature_names, "treatment"],
    )


def s_learner_effect(booster, x: np.ndarray, chunk: int = 1_000_000) -> np.ndarray:
    """f(x, 1) - f(x, 0) on the probability scale."""
    out = np.empty(x.shape[0], dtype=np.float64)
    for s in range(0, x.shape[0], chunk):
        xc = x[s : s + chunk]
        out[s : s + chunk] = predict(booster, s_matrix(xc, 1.0)) - predict(
            booster, s_matrix(xc, 0.0)
        )
    return out


# ---------------------------------------------------------------------------
# X-learner (P7)
# ---------------------------------------------------------------------------
def x_imputed_effects(y, t, mu0_hat, mu1_hat) -> np.ndarray:
    """Y - mu0(x) on treated rows, mu1(x) - Y on control rows."""
    y = np.asarray(y, dtype=np.float64)
    return np.where(np.asarray(t) == 1, y - mu0_hat, mu1_hat - y)


def fit_x_learner(
    x_fit,
    t_fit,
    y_fit,
    mu0_fit,
    mu1_fit,
    x_es,
    t_es,
    y_es,
    mu0_es,
    mu1_es,
    spec,
    threads,
    seed,
    feature_names: list[str],
):
    """Second stage of the X-learner: (tau0 fit on controls, tau1 fit on treated)."""
    d_fit = x_imputed_effects(y_fit, t_fit, mu0_fit, mu1_fit)
    d_es = x_imputed_effects(y_es, t_es, mu0_es, mu1_es)
    models = []
    for arm in (0, 1):
        f, e = np.asarray(t_fit) == arm, np.asarray(t_es) == arm
        models.append(
            fit_lgb(x_fit[f], d_fit[f], x_es[e], d_es[e], spec, threads, seed + arm, feature_names)
        )
    return models[0], models[1]


def x_combine(tau0: np.ndarray, tau1: np.ndarray, g: float) -> np.ndarray:
    """g tau0 + (1 - g) tau1, g the treated share of the training rows."""
    return g * np.asarray(tau0) + (1.0 - g) * np.asarray(tau1)


# ---------------------------------------------------------------------------
# Pseudo-outcomes (P8, P10)
# ---------------------------------------------------------------------------
def aipw_pseudo_outcome(y, t, m0, m1, p) -> np.ndarray:
    """Gamma^Y = m1 - m0 + T (Y - m1) / p - (1 - T) (Y - m0) / (1 - p)."""
    y, t = np.asarray(y, dtype=np.float64), np.asarray(t, dtype=np.float64)
    return m1 - m0 + t * (y - m1) / p - (1.0 - t) * (y - m0) / (1.0 - p)


def exposure_pseudo_outcome(d, t, e, p) -> np.ndarray:
    """Gamma^D = e + T (D - e) / p (the control term is zero: D = 0 when T = 0)."""
    d, t = np.asarray(d, dtype=np.float64), np.asarray(t, dtype=np.float64)
    return e + t * (d - e) / p


def dr_wald_pseudo_outcome(gy, gd, theta_pre, e, floor: float) -> np.ndarray:
    """psi = theta_pre + (Gamma^Y - theta_pre Gamma^D) / max(e, f).

    Its conditional mean is theta_pre + (ITT(x) - theta_pre E[Gamma^D | x]) / max(e, f),
    which equals ITT(x) / e(x) when the exposure nuisances are right and e(x) >= f,
    whatever theta_pre is.
    """
    return theta_pre + (gy - theta_pre * gd) / np.maximum(e, floor)


# ---------------------------------------------------------------------------
# Two-fold cross-fitting of training nuisances (P8, P10)
# ---------------------------------------------------------------------------
def two_folds(keys: np.ndarray, salt: int) -> np.ndarray:
    """Fold 0 or 1 per row, constant within a feature-vector group."""
    return (hash_unit(keys, salt) >= 0.5).astype(np.int8)


def crossfit_two_fold(
    x: np.ndarray,
    label: np.ndarray,
    fold: np.ndarray,
    fit_mask: np.ndarray,
    x_es: np.ndarray,
    label_es: np.ndarray,
    spec: dict,
    threads: int,
    seed: int,
    x_new: np.ndarray | None = None,
    feature_names: list[str] | None = None,
):
    """Out-of-fold predictions for every row of x, and fold-averaged ones for x_new.

    The model of fold k is fit on the rows of fold 1 - k within ``fit_mask`` and stops
    early on (x_es, label_es); it predicts every row of fold k (rows outside ``fit_mask``
    included) and, with weight 1/2, every row of ``x_new``.
    Returns (oof, new, models, info).
    """
    oof = np.full(x.shape[0], np.nan)
    new = None if x_new is None else np.zeros(x_new.shape[0])
    models, info = [], []
    for k in (0, 1):
        train = fit_mask & (fold == 1 - k)
        booster = fit_lgb(
            x[train], label[train], x_es, label_es, spec, threads, seed + k, feature_names
        )
        test = fold == k
        oof[test] = predict(booster, x[test])
        if new is not None:
            new += 0.5 * predict(booster, x_new)
        models.append(booster)
        info.append(
            {
                "fold": k,
                "fit_rows": int(train.sum()),
                "predicted_rows": int(test.sum()),
                "best_iteration": int(booster.best_iteration),
            }
        )
    return oof, new, models, info


# ---------------------------------------------------------------------------
# Selection on the validation fold
# ---------------------------------------------------------------------------
def select_best(values: dict[str, float]) -> str:
    """The key with the highest finite value; an exact tie goes to the earlier key."""
    best = None
    for k, v in values.items():
        if v is None or not np.isfinite(v):
            continue
        if best is None or v > values[best]:
            best = k
    if best is None:
        raise ValueError("no candidate has a finite validation metric")
    return best
