"""Policy-value metrics on a scored set: orders with shared tie-breaks, HT-design terms,
per-user value curves, the Qini, exposure-budget prefixes and value per paid exposure.

Definitions (PREREGISTRATION.md, sections 3 and 6; Amendment 1, A5.1), for a set of N
users with design propensity p (p̂_nv clipped to [0.75, 0.95]):

- h^Y_i = T_i Y_i / p_i − (1 − T_i) Y_i / (1 − p_i) and h^D_i = T_i D_i / p_i (HT-design);
- a policy's order sorts users by score, highest first, and breaks ties with a seeded
  uniform key shared by every policy (A5.1);
- S_π(u) is the first ceil(u N) users of the order, V_π(u) = (1000 / N) Σ_{S_π(u)} h^Y;
- the Qini Q_π is the mean over u = 1%, 2%, ..., 100% of V_π(u) − u V(1);
- with planned exposures E_all = Σ_i ê_i, S_π(b) is the shortest prefix with
  Σ ê ≥ b E_all, and VPE_π(b) = 1000 Σ_{S_π(b)} h^Y / Σ_{S_π(b)} h^D.

Everything here takes plain arrays, so the same functions serve the validation fold
(model selection) and, later, the evaluation set.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

QINI_PCTS = np.arange(1, 101)  # u = 1%, 2%, ..., 100%


def tie_break_key(n: int, seed: int) -> np.ndarray:
    """One uniform draw per row of the set being ranked, in row-ID order (A5.1)."""
    return np.random.default_rng(seed).random(n)


def policy_order(score: np.ndarray, tie_key: np.ndarray) -> np.ndarray:
    """Row indices sorted by score, highest first; ties broken by the shared key."""
    score = np.asarray(score, dtype=np.float64)
    if score.shape != tie_key.shape:
        raise ValueError("score and tie_key must have the same shape")
    if not np.isfinite(score).all():
        raise ValueError("policy scores must be finite")
    return np.lexsort((tie_key, -score))


def ht_terms(
    t: np.ndarray, y: np.ndarray, d: np.ndarray, p: np.ndarray, clip: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """HT-design terms h^Y and h^D with the propensity clipped to ``clip``."""
    p = np.clip(np.asarray(p, dtype=np.float64), clip[0], clip[1])
    t = np.asarray(t, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    if np.any(d * (1.0 - t) != 0):
        raise ValueError("exposure among controls: one-sided noncompliance is violated")
    return t * y / p - (1.0 - t) * y / (1.0 - p), t * d / p


def user_cut(n: int, frac: float) -> int:
    """ceil(frac * n) in exact arithmetic (frac given as a decimal such as 0.1)."""
    if not 0 < frac <= 1:
        raise ValueError("frac must lie in (0, 1]")
    return math.ceil(Fraction(str(frac)) * n)


def value_curve(order: np.ndarray, hy: np.ndarray, pcts=QINI_PCTS) -> np.ndarray:
    """V(u) per 1,000 users at u = pcts / 100 (integer percentages)."""
    n = hy.size
    cs = np.cumsum(hy[order])
    ks = -(-(np.asarray(pcts, dtype=np.int64) * n) // 100)  # ceil(p n / 100), exact
    return 1000.0 / n * cs[ks - 1]


def qini(curve: np.ndarray) -> float:
    """Mean over u = 1%, ..., 100% of V(u) − u V(1); ``curve`` from ``value_curve``."""
    if curve.size != QINI_PCTS.size:
        raise ValueError("the Qini needs V(u) at u = 1%, ..., 100%")
    u = QINI_PCTS / 100.0
    return float(np.mean(curve - u * curve[-1]))


def exposure_prefix(cum_e: np.ndarray, e_all: float, b: float) -> int:
    """Length of the shortest prefix whose planned exposures reach b * e_all."""
    k = int(np.searchsorted(cum_e, b * e_all, side="left")) + 1
    return min(k, cum_e.size)


def policy_metrics(
    score: np.ndarray,
    tie_key: np.ndarray,
    hy: np.ndarray,
    hd: np.ndarray,
    e_hat: np.ndarray,
    user_fracs,
    exposure_fracs,
) -> dict:
    """V(u) on the user grid and the Qini curve; VPE and its parts on the exposure grid."""
    n = hy.size
    order = policy_order(score, tie_key)
    curve = value_curve(order, hy)
    cs_y = np.cumsum(hy[order])
    cs_d = np.cumsum(hd[order])
    cs_e = np.cumsum(e_hat[order])
    e_all = float(np.sum(e_hat))
    per_user = {}
    for u in user_fracs:
        k = user_cut(n, u)
        per_user[f"{u:g}"] = {
            "k": k,
            "value_per_1000_users": 1000.0 / n * float(cs_y[k - 1]),
            "value_above_random": 1000.0 / n * float(cs_y[k - 1]) - u * curve[-1],
        }
    per_exposure = {}
    for b in exposure_fracs:
        k = exposure_prefix(cs_e, e_all, b)
        sy, sd = float(cs_y[k - 1]), float(cs_d[k - 1])
        per_exposure[f"{b:g}"] = {
            "k": k,
            "share_of_users": k / n,
            "vpe_per_1000_exposures": 1000.0 * sy / sd if sd > 0 else float("nan"),
            "value_per_1000_users": 1000.0 * sy / n,
            "planned_exposures": float(cs_e[k - 1]),
            "realized_exposures_ht": sd,
        }
    return {
        "n": n,
        "v_all_per_1000_users": float(curve[-1]),
        "qini": qini(curve),
        "curve_pct": QINI_PCTS.tolist(),
        "curve_value_per_1000_users": curve.tolist(),
        "per_user_budget": per_user,
        "per_exposure_budget": per_exposure,
        "e_all_planned": e_all,
    }
