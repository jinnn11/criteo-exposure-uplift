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


# ---------------------------------------------------------------------------
# Row-level estimators of the visit ITT and relative lift (Result 0)
# ---------------------------------------------------------------------------
# Every estimator below is a smooth function of a few sums over rows. Each one is
# written as (1) the row-level components to sum and (2) a function from those sums
# to the two arm means (mu1, mu0). The point estimate uses the full-sample sums; the
# bootstrap uses the same function on Poisson-weighted sums of hash buckets
# (``bucket_sums`` / ``poisson_boot``), so both share one code path.
# ITT = mu1 - mu0 (per released row); relative lift = mu1 / mu0 - 1.


def clip_p(p: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=np.float64), clip[0], clip[1])


def downsampled_to_original(mu: np.ndarray, r: float | np.ndarray) -> np.ndarray:
    """Re-calibration after negative downsampling: mu_r = mu / (mu + r (1 - mu))."""
    mu = np.asarray(mu, dtype=np.float64)
    return mu / (mu + r * (1.0 - mu))


def corrected_propensity(
    p: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, r: float | np.ndarray, clip
) -> np.ndarray:
    """R2(c): multiply the odds of p by (1 - mu_0,r) / (1 - mu_1,r), then clip.

    p is a propensity fitted on non-visitors; mu0, mu1 are released-file visit
    probabilities and r the assumed non-visitor weight (r = 1/q).
    """
    p = np.asarray(p, dtype=np.float64)
    m0 = downsampled_to_original(mu0, r)
    m1 = downsampled_to_original(mu1, r)
    odds = p / (1.0 - p) * (1.0 - m0) / (1.0 - m1)
    return clip_p(odds / (1.0 + odds), clip)


def _f(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float64)


# Components: a dict name -> per-row values (1-D, or 2-D with one column per value).
def comp_dim(y, t) -> dict:
    t = _f(t)
    return {"n1": t, "n0": 1 - t, "y1": t * y, "y0": (1 - t) * y}


def means_dim(s) -> tuple:
    return s["y1"] / s["n1"], s["y0"] / s["n0"]


def comp_ht(y, t, p, tag: str) -> dict:
    t, y, p = _f(t), _f(y), _f(p)
    return {f"{tag}_a": t * y / p, f"{tag}_b": (1 - t) * y / (1 - p)}


def means_ht(s, tag: str) -> tuple:
    return s[f"{tag}_a"] / s["n"], s[f"{tag}_b"] / s["n"]


def comp_aipw(y, t, m0, m1, p, tag: str) -> dict:
    t, y = _f(t), _f(y)
    return {
        f"{tag}_a": m1 + t * (y - m1) / p,
        f"{tag}_b": m0 + (1 - t) * (y - m0) / (1 - p),
    }


def means_aipw(s, tag: str) -> tuple:
    return s[f"{tag}_a"] / s["n"], s[f"{tag}_b"] / s["n"]


def comp_cupac(y, t, g, tag: str = "cupac") -> dict:
    """CUPAC: covariate g (out-of-fold prediction of Y from X, fit without T)."""
    t, y, g = _f(t), _f(y), _f(g)
    return {
        f"{tag}_g1": t * g,
        f"{tag}_g0": (1 - t) * g,
        f"{tag}_gg": g * g,
        f"{tag}_gy": g * y,
        f"{tag}_y": y,
    }


def means_cupac(s, tag: str = "cupac") -> tuple:
    n = s["n"]
    g, y = (s[f"{tag}_g1"] + s[f"{tag}_g0"]) / n, s[f"{tag}_y"] / n
    theta = (s[f"{tag}_gy"] / n - g * y) / (s[f"{tag}_gg"] / n - g * g)
    m1, m0 = means_dim(s)
    g1, g0 = s[f"{tag}_g1"] / s["n1"], s[f"{tag}_g0"] / s["n0"]
    return m1 - theta * (g1 - g), m0 - theta * (g0 - g)


def lin_design(x: np.ndarray, center: np.ndarray) -> np.ndarray:
    """[1, x - center] as float64."""
    xc = np.asarray(x, dtype=np.float64) - center
    return np.column_stack([np.ones(xc.shape[0]), xc])


def comp_lin(y, t, x, center, tag: str = "lin") -> dict:
    """Per-arm sums of z z' (upper triangle) and z y, with z = [1, x - center].

    Lin (2013): OLS of Y on T, centred X and T x centred X. Its T coefficient equals
    the difference of the arm-wise OLS intercepts with X centred at the pooled mean,
    which is what ``means_lin`` computes from these sums (any fixed centre works:
    the pooled mean is recomputed from the sums).
    """
    z = lin_design(x, center)
    k = z.shape[1]
    iu = np.triu_indices(k)
    zz = (z[:, iu[0]] * z[:, iu[1]]).astype(np.float64)
    t = _f(t)[:, None]
    y = _f(y)[:, None]
    return {
        f"{tag}_zz1": zz * t,
        f"{tag}_zz0": zz * (1 - t),
        f"{tag}_zy1": z * y * t,
        f"{tag}_zy0": z * y * (1 - t),
    }


def _sym(upper: np.ndarray, k: int) -> np.ndarray:
    """(..., k(k+1)/2) upper-triangle sums -> (..., k, k) symmetric matrices."""
    iu = np.triu_indices(k)
    m = np.zeros(upper.shape[:-1] + (k, k))
    m[..., iu[0], iu[1]] = upper
    m[..., iu[1], iu[0]] = upper
    return m


def means_lin(s, tag: str = "lin") -> tuple:
    zy1, zy0 = np.atleast_2d(s[f"{tag}_zy1"]), np.atleast_2d(s[f"{tag}_zy0"])
    k = zy1.shape[-1]
    a1, a0 = _sym(np.atleast_2d(s[f"{tag}_zz1"]), k), _sym(np.atleast_2d(s[f"{tag}_zz0"]), k)
    zbar = (a1[..., 0, :] + a0[..., 0, :]) / (a1[..., 0, :1] + a0[..., 0, :1])  # pooled mean of z
    b1 = np.linalg.solve(a1, zy1[..., None])[..., 0]
    b0 = np.linalg.solve(a0, zy0[..., None])[..., 0]
    m1, m0 = (b1 * zbar).sum(-1), (b0 * zbar).sum(-1)
    if np.ndim(s[f"{tag}_zy1"]) == 1:
        return float(m1[0]), float(m0[0])
    return m1, m0


def lin_hc1(y, t, x, chunk: int = 1_000_000) -> dict:
    """Lin's estimate with its HC1 standard error (two chunked passes, numpy only)."""
    x = np.asarray(x)
    center = x.mean(axis=0, dtype=np.float64)
    t = np.asarray(t).astype(bool)
    n, k = x.shape[0], x.shape[1] + 1
    out = {}
    coef, xtx_inv = {}, {}
    for arm in (1, 0):
        idx = np.flatnonzero(t == bool(arm))
        a = np.zeros((k, k))
        b = np.zeros(k)
        for s in range(0, idx.size, chunk):
            z = lin_design(x[idx[s : s + chunk]], center)
            a += z.T @ z
            b += z.T @ np.asarray(y[idx[s : s + chunk]], dtype=np.float64)
        xtx_inv[arm] = np.linalg.inv(a)
        coef[arm] = xtx_inv[arm] @ b
    var = 0.0
    for arm in (1, 0):
        idx = np.flatnonzero(t == bool(arm))
        meat = np.zeros((k, k))
        for s in range(0, idx.size, chunk):
            z = lin_design(x[idx[s : s + chunk]], center)
            e = np.asarray(y[idx[s : s + chunk]], dtype=np.float64) - z @ coef[arm]
            meat += (z * e[:, None] ** 2).T @ z
        v = xtx_inv[arm] @ meat @ xtx_inv[arm]
        var += v[0, 0]
    p_total = 2 * k  # parameters of the interacted model
    var *= n / (n - p_total)
    out["mu1"], out["mu0"] = float(coef[1][0]), float(coef[0][0])
    out["itt"] = out["mu1"] - out["mu0"]
    out["se_hc1"] = float(np.sqrt(var))
    return out


def comp_poststrat(y, t, strata: np.ndarray, n_strata: int, tag: str = "ps") -> dict:
    """Per-stratum, per-arm counts and visit sums (strata coded 0..n_strata-1)."""
    t = np.asarray(t).astype(bool)
    strata = np.asarray(strata, dtype=np.int64)
    assert strata.max() < n_strata
    out = {}
    for name, w in (
        ("n1", t.astype(np.float64)),
        ("n0", (~t).astype(np.float64)),
        ("y1", t * _f(y)),
        ("y0", (~t) * _f(y)),
    ):
        out[f"{tag}_{name}"] = (strata, w, n_strata)
    return out


def means_poststrat(s, tag: str = "ps") -> tuple:
    n1, n0 = np.atleast_2d(s[f"{tag}_n1"]), np.atleast_2d(s[f"{tag}_n0"])
    y1, y0 = np.atleast_2d(s[f"{tag}_y1"]), np.atleast_2d(s[f"{tag}_y0"])
    ok = (n1 > 0) & (n0 > 0)  # a stratum with an empty arm is dropped
    w = np.where(ok, n1 + n0, 0.0)
    w = w / w.sum(-1, keepdims=True)
    m1 = (w * np.where(ok, y1 / np.where(ok, n1, 1), 0)).sum(-1)
    m0 = (w * np.where(ok, y0 / np.where(ok, n0, 1), 0)).sum(-1)
    if np.ndim(s[f"{tag}_n1"]) == 1:
        return float(m1[0]), float(m0[0])
    return m1, m0


# ---------------------------------------------------------------------------
# Sums by hash bucket, and the Poisson bootstrap over buckets
# ---------------------------------------------------------------------------
def _bucket_sum(v, bucket: np.ndarray, n_buckets: int) -> np.ndarray:
    if isinstance(v, tuple):  # (codes, weights): sum per (bucket, code)
        codes, w, n_codes = v
        flat = np.bincount(
            bucket.astype(np.int64) * n_codes + codes, weights=w, minlength=n_buckets * n_codes
        )
        return flat.reshape(n_buckets, n_codes)
    if np.ndim(v) == 1:
        return np.bincount(bucket, weights=v, minlength=n_buckets)
    return np.column_stack(
        [np.bincount(bucket, weights=v[:, j], minlength=n_buckets) for j in range(v.shape[1])]
    )


def bucket_sums(comp_fn, n_rows: int, bucket: np.ndarray, n_buckets: int, chunk: int = 500_000):
    """Per-bucket sums of every component, computed in row chunks to bound memory.

    ``comp_fn(sl)`` returns the components (name -> per-row values) of the rows in
    slice ``sl``. Values are 1-D, 2-D (one column per summed value), or a tuple
    (codes, weights, n_codes) summed per (bucket, code). Returns name -> array with
    the bucket as its first axis.
    """
    out: dict = {}
    for s in range(0, n_rows, chunk):
        sl = slice(s, min(n_rows, s + chunk))
        b = bucket[sl]
        for name, v in comp_fn(sl).items():
            acc = _bucket_sum(v, b, n_buckets)
            out[name] = acc if name not in out else out[name] + acc
    return out


def total_sums(bsums: dict) -> dict:
    """Full-sample sums from bucket sums (a 1-replicate view, shapes (q,) or scalars)."""
    return {k: v.sum(axis=0) for k, v in bsums.items()}


def poisson_weights(reps: int, n_buckets: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).poisson(1.0, size=(reps, n_buckets)).astype(np.float64)


def boot_sums(bsums: dict, w: np.ndarray) -> dict:
    """Weighted sums per replicate: name -> (reps,) or (reps, q)."""
    return {k: w @ v for k, v in bsums.items()}


def itt_rel(means: tuple) -> dict:
    m1, m0 = means
    return {"mu1": m1, "mu0": m0, "itt": m1 - m0, "rel": m1 / m0 - 1}


def pct_ci(v: np.ndarray, level: float = 0.95) -> list[float]:
    a = (1 - level) / 2
    return [float(np.nanpercentile(v, 100 * a)), float(np.nanpercentile(v, 100 * (1 - a)))]
