"""Effect estimators.

Day 1 holds the cell-based estimators for S1 (naive vs IV): the ITT, the exposure
rate, the Wald effect on the exposed, the naive exposed-vs-unexposed and
exposed-vs-control gaps, delta-method SEs and a Poisson bootstrap. They only need
the 16 (T, D, Y, C) cell counts, which are sufficient statistics for all of them:
the sum of n i.i.d. Poisson(1) bootstrap weights is Poisson(n), so drawing one
Poisson count per cell is an exact Poisson bootstrap over users.

All values are released-file values (they depend on Criteo's unknown non-visitor
sampling rate); the naive-to-Wald ratio is the number that travels.
"""

from __future__ import annotations

import numpy as np

CELL_KEYS = [f"T{t}D{d}Y{y}C{c}" for t in (0, 1) for d in (0, 1) for y in (0, 1) for c in (0, 1)]


def _parse(key: str) -> dict[str, int]:
    return {"T": int(key[1]), "D": int(key[3]), "Y": int(key[5]), "C": int(key[7])}


_MASKS = {k: _parse(k) for k in CELL_KEYS}


def _sum(n: np.ndarray, **fixed: int) -> np.ndarray:
    """Sum of cell counts matching the fixed values; n has shape (..., 16)."""
    idx = [i for i, k in enumerate(CELL_KEYS) if all(_MASKS[k][a] == v for a, v in fixed.items())]
    return n[..., idx].sum(axis=-1)


def iv_stats(n: np.ndarray, outcome: str = "Y") -> dict[str, np.ndarray]:
    """S1 quantities from cell counts n (shape (16,) or (reps, 16)), as proportions."""
    n = np.asarray(n, dtype=np.float64)
    o = {outcome: 1}
    n1, n0 = _sum(n, T=1), _sum(n, T=0)
    nd = _sum(n, T=1, D=1)
    y1, y0 = _sum(n, T=1, **o) / n1, _sum(n, T=0, **o) / n0
    e = nd / n1
    y_exp = _sum(n, T=1, D=1, **o) / nd
    y_unexp = _sum(n, T=1, D=0, **o) / (n1 - nd)
    itt = y1 - y0
    wald = itt / e
    naive = y_exp - y_unexp
    return {
        "rate_treated": y1,
        "rate_control": y0,
        "itt": itt,
        "rel_lift": y1 / y0 - 1,
        "exposure_rate_treated": e,
        "wald": wald,
        "rate_exposed_treated": y_exp,
        "rate_unexposed_treated": y_unexp,
        "naive_exposed_vs_unexposed": naive,
        "exposed_vs_control": y_exp - y0,
        "naive_over_wald": naive / wald,
        "exposed_vs_control_over_wald": (y_exp - y0) / wald,
        "complier_untreated_rate": (y0 - (1 - e) * y_unexp) / e,
        "complier_treated_rate": y_exp,
    }


def iv_delta_se(n: np.ndarray, outcome: str = "Y") -> dict[str, float]:
    """Delta-method SEs for the ITT, the exposure rate, the Wald effect and the gaps."""
    n = np.asarray(n, dtype=np.float64)
    o = {outcome: 1}
    n1, n0 = _sum(n, T=1), _sum(n, T=0)
    nd = _sum(n, T=1, D=1)
    y1, y0 = _sum(n, T=1, **o) / n1, _sum(n, T=0, **o) / n0
    e = nd / n1
    p_yd = _sum(n, T=1, D=1, **o) / n1  # P(Y=1, D=1 | T=1)
    y_exp = _sum(n, T=1, D=1, **o) / nd
    y_unexp = _sum(n, T=1, D=0, **o) / (n1 - nd)
    var_itt = y1 * (1 - y1) / n1 + y0 * (1 - y0) / n0
    var_e = e * (1 - e) / n1
    cov_itt_e = (p_yd - y1 * e) / n1
    itt = y1 - y0
    var_wald = var_itt / e**2 + itt**2 * var_e / e**4 - 2 * itt * cov_itt_e / e**3
    return {
        "itt": float(np.sqrt(var_itt)),
        "exposure_rate_treated": float(np.sqrt(var_e)),
        "wald": float(np.sqrt(var_wald)),
        "naive_exposed_vs_unexposed": float(
            np.sqrt(y_exp * (1 - y_exp) / nd + y_unexp * (1 - y_unexp) / (n1 - nd))
        ),
        "exposed_vs_control": float(np.sqrt(y_exp * (1 - y_exp) / nd + y0 * (1 - y0) / n0)),
    }


def poisson_cell_bootstrap(n: np.ndarray, reps: int, seed: int) -> np.ndarray:
    """Exact Poisson bootstrap over users, drawn at the cell level: shape (reps, 16)."""
    rng = np.random.default_rng(seed)
    return rng.poisson(np.asarray(n, dtype=np.float64), size=(reps, len(n))).astype(np.float64)


def cells_vector(cells: dict[str, int]) -> np.ndarray:
    return np.array([cells[k] for k in CELL_KEYS], dtype=np.float64)


def reweight_nonvisitors(n: np.ndarray, r: float) -> np.ndarray:
    """Give every non-visitor weight r (r = 1/q) in both arms."""
    w = np.array([r if _MASKS[k]["Y"] == 0 else 1.0 for k in CELL_KEYS])
    return np.asarray(n, dtype=np.float64) * w
