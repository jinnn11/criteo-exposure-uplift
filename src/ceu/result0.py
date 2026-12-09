"""Result 0: the visit lift under every estimator, the footprint share F and its reading
rules, weighted balance among non-visitors, and the footprint slope.

Shared by the real-file audit (``scripts/02_audit.py``) and the pipeline simulation
(``scripts/02b_pipeline_sim.py``), so both run the same estimators. The reading rules
follow ``PREREGISTRATION.md`` (section 3; Amendment 1, A1.6-A1.7 and A2; Amendment 2).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ceu import effects as E

ADJUSTED = "aipw_phat"  # the "adjusted" estimate in F (AIPW with the all-rows propensity)


@dataclass
class Inputs:
    """Row arrays for the Result 0 estimators. Propensities are P(T=1 | x)."""

    y: np.ndarray
    t: np.ndarray
    x_lin: np.ndarray  # features for Lin's regression
    mu0: np.ndarray  # out-of-fold visit model among controls (released scale)
    mu1: np.ndarray  # out-of-fold visit model among treated
    g: np.ndarray  # out-of-fold prognostic score P(Y | X), fit without T
    p_all: np.ndarray  # out-of-fold all-rows propensity
    p_nv: dict[str, np.ndarray]  # design propensities fitted on non-visitors, by model
    strata: np.ndarray  # post-stratification cell codes 0..n_strata-1
    n_strata: int
    clip: tuple[float, float]
    r_grid: list[float] = field(default_factory=lambda: [1.0, 5.0, 20.0])
    r_rows: np.ndarray | None = None  # per-row r (simulation only: the true 1/q of the row's test)
    p_design: float = 0.85


def ht_versions(inp: Inputs) -> list[str]:
    """Names of the HT-design variants: plain and R2(c) at each r, per propensity model."""
    out = []
    for m in inp.p_nv:
        out.append(f"ht_{m}")
        out += [f"ht_{m}_r{r:g}" for r in inp.r_grid]
        if inp.r_rows is not None:
            out.append(f"ht_{m}_trueq")
    return out


def make_comp_fn(inp: Inputs):
    """Row components of every estimator, for ``effects.bucket_sums``."""
    center = inp.x_lin[: min(1_000_000, inp.y.size)].astype(np.float64).mean(axis=0)
    p_all = E.clip_p(inp.p_all, inp.clip)

    def comp_fn(sl: slice) -> dict:
        y, t = inp.y[sl].astype(np.float64), inp.t[sl].astype(np.float64)
        mu0, mu1 = inp.mu0[sl], inp.mu1[sl]
        c = {"n": np.ones(y.size)}
        c |= E.comp_dim(y, t)
        c |= E.comp_ht(y, t, np.full(y.size, inp.p_design), "ht_085")
        for m, p in inp.p_nv.items():
            pm = E.clip_p(p[sl], inp.clip)
            c |= E.comp_ht(y, t, pm, f"ht_{m}")
            for r in inp.r_grid:
                pc = E.corrected_propensity(pm, mu0, mu1, r, inp.clip)
                c |= E.comp_ht(y, t, pc, f"ht_{m}_r{r:g}")
            if inp.r_rows is not None:
                pc = E.corrected_propensity(pm, mu0, mu1, inp.r_rows[sl], inp.clip)
                c |= E.comp_ht(y, t, pc, f"ht_{m}_trueq")
        c |= E.comp_aipw(y, t, mu0, mu1, p_all[sl], ADJUSTED)
        c |= E.comp_aipw(y, t, mu0, mu1, np.full(y.size, inp.p_design), "aipw_085")
        c |= E.comp_cupac(y, t, inp.g[sl])
        c |= E.comp_lin(y, t, inp.x_lin[sl], center)
        c |= E.comp_poststrat(y, t, inp.strata[sl], inp.n_strata)
        return c

    return comp_fn


def estimator_names(inp: Inputs) -> list[str]:
    return ["dim", "ht_085", *ht_versions(inp), ADJUSTED, "aipw_085", "cupac", "lin", "poststrat"]


def means(s: dict, name: str) -> tuple:
    if name == "dim":
        return E.means_dim(s)
    if name.startswith("ht_"):
        return E.means_ht(s, name)
    if name.startswith("aipw_"):
        return E.means_aipw(s, name)
    if name == "cupac":
        return E.means_cupac(s)
    if name == "lin":
        return E.means_lin(s)
    if name == "poststrat":
        return E.means_poststrat(s)
    raise KeyError(name)


def estimates(s: dict, names: list[str]) -> dict:
    """name -> {mu1, mu0, itt, rel} from sums (scalars, or one value per replicate)."""
    return {n: E.itt_rel(means(s, n)) for n in names}


def footprint_share(est: dict, ht_name: str, adjusted: str = ADJUSTED, dim: str = "dim"):
    """F = (ITT_HT - ITT_adjusted) / (ITT_DiM - ITT_adjusted)."""
    num = est[ht_name]["itt"] - est[adjusted]["itt"]
    den = est[dim]["itt"] - est[adjusted]["itt"]
    return num / den, den


# ---------------------------------------------------------------------------
# Reading rules for F
# ---------------------------------------------------------------------------
def read_f(
    f: float,
    ci: list[float],
    denom_ci: list[float],
    passed: bool,
    f_null: float | None = None,
) -> dict:
    """Reading of the quoted F (PREREGISTRATION.md, A2 as amended, and A1.7).

    ``passed``: the propensity behind F passed the weighted balance check (A1.2). If
    not, F is a labelled bound (A1.7): an upper bound when below F_null for the same
    version, a lower bound when above.
    """
    lo, hi = ci
    if denom_ci[0] <= 0 <= denom_ci[1]:
        return {"reading": "not reported: the denominator's CI includes 0 (A2.1)", "rule": "A2.1"}
    if not passed:
        side = "upper" if (f_null is not None and f < f_null) else "lower"
        out = {"labelled": "design correction incomplete", "bound": f"{side} bound"}
        if side == "lower" and lo > 0.5:
            return out | {"reading": "mostly footprint (lower bound)", "rule": "A1.7"}
        if side == "upper" and hi < 0.5:
            return out | {"reading": "near 0% (upper bound)", "rule": "A1.7"}
        return out | {"reading": "inconclusive", "rule": "A1.7"}
    if lo > 0.5:
        entirely = hi >= 1.0 and f >= 1.0
        return {
            "reading": "entirely footprint" if entirely else "mostly footprint",
            "rule": "A2.2",
        }
    if lo > 0 and hi < 1.0:
        return {"reading": "both footprint and design-level imbalance", "rule": "A2.3"}
    if hi < 0.5:
        return {
            "reading": "near 0%: the imbalance is real confounding, and the adjusted number "
            "is the better guide",
            "rule": "A2.4",
        }
    return {"reading": "inconclusive", "rule": "A2.5"}


# ---------------------------------------------------------------------------
# Balance after weighting (A1.2) and the footprint slope
# ---------------------------------------------------------------------------
def weighted_balance(x: np.ndarray, t: np.ndarray, w: np.ndarray) -> dict:
    """Weighted mean difference of one covariate, z with the linearized SE (weights fixed)."""
    t = np.asarray(t).astype(bool)
    x = np.asarray(x, dtype=np.float64)
    out = {}
    stats = {}
    for arm, m in (("treated", t), ("control", ~t)):
        wa, xa = w[m], x[m]
        sw = wa.sum()
        mean = float((wa * xa).sum() / sw)
        var = float((wa * (xa - mean) ** 2).sum() / sw)
        se2 = float((wa**2 * (xa - mean) ** 2).sum() / sw**2)
        stats[arm] = (mean, var, se2)
        out[f"mean_{arm}"] = mean
    (m1, v1, s1), (m0, v0, s0) = stats["treated"], stats["control"]
    out["smd"] = (m1 - m0) / np.sqrt((v1 + v0) / 2) if v1 + v0 > 0 else 0.0
    out["z"] = (m1 - m0) / np.sqrt(s1 + s0) if s1 + s0 > 0 else 0.0
    return out


def ht_weights(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    t = np.asarray(t).astype(bool)
    return np.where(t, 1.0 / p, 1.0 / (1.0 - p))


def footprint_xy(p_all: np.ndarray, mu0: np.ndarray, mu1: np.ndarray, p_design: float = 0.85):
    """L = logit p(x) - logit(0.85) and G = log[(1 - mu0(x)) / (1 - mu1(x))]."""
    p = np.clip(np.asarray(p_all, dtype=np.float64), 1e-6, 1 - 1e-6)
    lx = np.log(p / (1 - p)) - np.log(p_design / (1 - p_design))
    gx = np.log1p(-np.asarray(mu0, dtype=np.float64)) - np.log1p(-np.asarray(mu1, dtype=np.float64))
    return lx, gx


def slope_from_sums(s: dict) -> np.ndarray:
    n = s["fp_n"]
    mg, ml = s["fp_g"] / n, s["fp_l"] / n
    return (s["fp_gl"] / n - mg * ml) / (s["fp_gg"] / n - mg * mg)


def binned_footprint(lx: np.ndarray, gx: np.ndarray, bins: int = 20) -> list[dict]:
    """Mean L and G within quantile bins of G (the binned footprint plot)."""
    edges = np.unique(np.quantile(gx, np.linspace(0, 1, bins + 1)[1:-1]))
    b = np.searchsorted(edges, gx, side="right")
    n = np.bincount(b)
    sg = np.bincount(b, weights=gx)
    sl = np.bincount(b, weights=lx)
    sll = np.bincount(b, weights=lx * lx)
    out = []
    for i in np.flatnonzero(n):
        ml = sl[i] / n[i]
        sd = np.sqrt(max(sll[i] / n[i] - ml * ml, 0.0))
        out.append(
            {
                "n": int(n[i]),
                "mean_G": sg[i] / n[i],
                "mean_L": ml,
                "sd_L": sd,
                "se_L": sd / np.sqrt(n[i]),
            }
        )
    return out
