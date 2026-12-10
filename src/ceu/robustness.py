"""Robustness checks (PREREGISTRATION.md, section 8): R1, R3, R5-R9 and S4.

Policy values reuse the weighted prefix sums of ``ceu.evaluation``: this module adds the
row quantities of the extra estimators and outcomes, turns sums into metrics, and holds
the H1/H2 readouts that every check shares. It also holds R9, the pipeline simulation
applied to policy comparisons, computed from exact expected cell counts.

Extra estimators (R1, report-only beside the three pre-registered ones):
- ``ht085``: Horvitz-Thompson with the constant design propensity 0.85;
- ``aipw085``: AIPW with p = 0.85 and the evaluation outcome and exposure nuisances;
- ``ps``: post-stratification on f6 x f7 bins within each set (strata with an empty arm
  in the set are dropped, as in the audit).
Conversions (R7): ``htc`` (HT-design), ``dimc`` and ``aipwc`` (AIPW-p̂ with conversion
nuisances); the cost side (exposures) is the visit pipeline's.
"""

from __future__ import annotations

import numpy as np

from ceu import evaluation as E
from ceu import pipeline_sim as S
from ceu.effects import clip_p, corrected_propensity

CONST_P = 0.85


# ---------------------------------------------------------------------------
# Row quantities of the extra estimators
# ---------------------------------------------------------------------------
def add_extra_columns(
    cols: E.Columns,
    t,
    y,
    d,
    p_nv,
    clip,
    nuis: dict | None = None,
    strata: np.ndarray | None = None,
    n_strata: int = 0,
    conv=None,
    conv_nuis: dict | None = None,
) -> None:
    """Add the R1 and R7 columns to ``cols`` (built by ``E.build_columns`` at r = 1)."""
    t, y, d = (np.asarray(v, dtype=np.int8) for v in (t, y, d))
    vis, exp = cols.rows["vis"], cols.rows["exp"]
    tv = t[vis].astype(np.float64)
    cols.values["vis"]["hy085"] = tv / CONST_P - (1.0 - tv) / (1.0 - CONST_P)
    cols.values["exp"]["hd085"] = np.full(exp.size, 1.0 / CONST_P)
    if nuis is not None:
        m0, m1 = nuis["m0"], nuis["m1"]
        e1 = m1 * nuis["a_hat"] + (1.0 - m1) * nuis["e_minus"]
        tf, yf, df = (v.astype(np.float64) for v in (t, y, d))
        cols.values["all"]["gy085"] = (
            m1 - m0 + tf * (yf - m1) / CONST_P - (1.0 - tf) * (yf - m0) / (1.0 - CONST_P)
        )
        cols.values["all"]["gd085"] = e1 + tf * (df - e1) / CONST_P
    if strata is not None:
        s = np.asarray(strata, dtype=np.int64)
        tb = t.astype(bool)
        for j in range(n_strata):
            in_j = s == j
            cols.values["all"][f"psn1_{j}"] = (in_j & tb).astype(np.float64)
            cols.values["all"][f"psn0_{j}"] = (in_j & ~tb).astype(np.float64)
            cols.values["vis"][f"psy1_{j}"] = (in_j[vis] & tb[vis]).astype(np.float64)
            cols.values["vis"][f"psy0_{j}"] = (in_j[vis] & ~tb[vis]).astype(np.float64)
            cols.values["exp"][f"psd1_{j}"] = in_j[exp].astype(np.float64)
    if conv is not None:
        c = np.asarray(conv, dtype=np.int8)
        if np.any(c[y == 0] != 0):
            raise ValueError("a conversion without a visit")
        p = clip_p(p_nv, clip)
        cv = c[vis].astype(np.float64)
        cols.values["vis"]["cv"] = cv
        cols.values["vis"]["tc"] = cv * tv
        cols.values["vis"]["hyc"] = cv * (tv / p[vis] - (1.0 - tv) / (1.0 - p[vis]))
        if conv_nuis is not None:
            m0c, m1c = conv_nuis["m0c"], conv_nuis["m1c"]
            ph = clip_p(conv_nuis["p_all"], clip)
            tf, cf = t.astype(np.float64), c.astype(np.float64)
            cols.values["all"]["gyc"] = (
                m1c - m0c + tf * (cf - m1c) / ph - (1.0 - tf) * (cf - m0c) / (1.0 - ph)
            )


def ps_names(n_strata: int) -> list[str]:
    return [f"ps{k}_{j}" for k in ("n1", "n0", "y1", "y0", "d1") for j in range(n_strata)]


# ---------------------------------------------------------------------------
# Metrics from sums (r = 1). ``arr`` is (B, sets, columns) with column ``names``.
# ---------------------------------------------------------------------------
def _get(arr, names):
    def get(c):
        return E.col(arr, names, c)

    return get


def ps_parts(arr, names, n_strata: int) -> dict[str, np.ndarray]:
    """Post-stratified incremental visits and exposures of each set (strata with an empty
    arm in the set dropped) and the users dropped."""
    get = _get(arr, names)

    def stack(k):
        return np.stack([get(f"ps{k}_{j}") for j in range(n_strata)], axis=-1)

    n1, n0, y1, y0, d1 = (stack(k) for k in ("n1", "n0", "y1", "y0", "d1"))
    ok = (n1 > 0) & (n0 > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        eff = np.where(ok, y1 / np.where(ok, n1, 1.0) - y0 / np.where(ok, n0, 1.0), 0.0)
        dt = np.where(ok, d1 / np.where(ok, n1, 1.0), 0.0)
    n = n1 + n0
    return {
        "visits": (n * eff).sum(-1),
        "exposures": (n * dt).sum(-1),
        "dropped_users": np.where(ok, 0.0, n).sum(-1),
    }


def _dim_conv(get):
    cnt, vis, ty, cn, cv, tc = (get(c) for c in ("cnt", "vis", "ty", "cn", "cv", "tc"))
    treated = ty + (cnt - vis - cn)
    control = (vis - ty) + cn
    with np.errstate(invalid="ignore", divide="ignore"):
        return tc / treated, (cv - tc) / control, treated


def incremental(arr, names, est: str, n_strata: int = 0) -> np.ndarray:
    """Estimated incremental outcomes in each set (B, sets), r = 1."""
    get = _get(arr, names)
    if est == "ht":
        return get("hy")
    if est == "ht085":
        return get("hy085")
    if est == "aipw":
        return get("gy_r1")
    if est == "aipw085":
        return get("gy085")
    if est == "ps":
        return ps_parts(arr, names, n_strata)["visits"]
    if est == "dim":
        yt, yc, _, _ = E._dim_parts(get, 1.0)
        return get("cnt") * (yt - yc)
    if est == "htc":
        return get("hyc")
    if est == "aipwc":
        return get("gyc")
    if est == "dimc":
        yt, yc, _ = _dim_conv(get)
        return get("cnt") * (yt - yc)
    raise ValueError(est)


def exposures(arr, names, est: str, n_strata: int = 0) -> np.ndarray:
    """Estimated paid exposures of each set if all its users were treated (B, sets)."""
    get = _get(arr, names)
    if est in ("ht", "htc"):
        return get("hd_v") + get("hd_n")
    if est == "ht085":
        return get("hd085")
    if est in ("aipw", "aipwc"):
        return get("gd_r1")
    if est == "aipw085":
        return get("gd085")
    if est == "ps":
        return ps_parts(arr, names, n_strata)["exposures"]
    if est in ("dim", "dimc"):
        _, _, treated, _ = E._dim_parts(get, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return get("cnt") * (get("d_v") + get("d_n")) / treated
    raise ValueError(est)


def per_user(arr, names, tot, est: str, n_strata: int = 0) -> np.ndarray:
    """Incremental outcomes per 1,000 users of the population (B, sets)."""
    return 1000.0 * incremental(arr, names, est, n_strata) / tot["cnt"][:, None]


def vpe(arr, names, est: str, n_strata: int = 0, lam: float = 0.0) -> np.ndarray:
    """Incremental outcomes per 1,000 units of cost: lam per user plus one per paid
    exposure (lam = 0: per 1,000 paid exposures)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        cost = exposures(arr, names, est, n_strata) + lam * E.col(arr, names, "cnt")
        return 1000.0 * incremental(arr, names, est, n_strata) / cost


def tot_array(tot: dict) -> tuple[np.ndarray, list[str]]:
    names = list(tot)
    return np.stack([tot[k] for k in names], axis=-1)[:, None, :], names


# ---------------------------------------------------------------------------
# Readouts shared by the checks
# ---------------------------------------------------------------------------
def h1_arrays(curve_reach: np.ndarray, curve_itt: np.ndarray, i10: int = 9) -> dict:
    """R(10%), R_Q, their denominators and the paired differences reach − ITT* from two
    (B, 100) value curves (u = 1%, ..., 100%); V(1) is the curves' last point."""
    v1 = curve_itt[:, -1]
    num10, den10 = curve_reach[:, i10] - 0.1 * v1, curve_itt[:, i10] - 0.1 * v1
    qr, qi = E.qini(curve_reach), E.qini(curve_itt)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "R10": {"share": num10 / den10, "den": den10, "diff": num10 - den10},
            "RQ": {"share": qr / qi, "den": qi, "diff": qr - qi},
        }


def summarize_h1(point: dict, boot: dict) -> dict:
    """Readouts with the ratio stability rule (``E.h1_readout``)."""
    out = {}
    for k in point:
        s = {q: E.summary(float(point[k][q][0]), boot[k][q]) for q in ("share", "den", "diff")}
        out[k] = E.h1_readout(s["share"], s["den"], s["diff"])
    return out


def conclusion_signs(readout: dict) -> dict:
    """CI signs of the quantities an H1 readout supports (as in ``E.h1_robustness``)."""
    out = {
        "paired_difference_reach_minus_itt": E.ci_sign(
            readout["paired_difference_reach_minus_itt"]["ci95"]
        )
    }
    if readout["stable"]:
        out["share"] = E.ci_sign(readout["share"]["ci95"])
    return out


def matches_primary(primary: dict, other: dict) -> bool:
    """Same CI sign as the primary for every quantity both report."""
    return all(other[k] == v for k, v in primary.items() if k in other)


# ---------------------------------------------------------------------------
# Composition of a policy's set (R1): why plain HT-design stands apart on some sets
# ---------------------------------------------------------------------------
def set_composition_stats(t, y, d, p_nv, mu0, mu1, clip) -> dict:
    """Arm and visit composition of one set of users (arrays cut to the set).

    ``p_nv`` is the unclipped design propensity, ``mu0`` and ``mu1`` the training outcome
    models. Two odds factors are reported. The set-level factor (1 - v1) / (1 - v0) uses the
    set's released visit rates. R2(c) at r = 1 instead multiplies each user's propensity
    odds by (1 - mu0(x)) / (1 - mu1(x)), and HT-design's sums run over visitors only, so the
    factor that moves R2(c) is that per-user factor averaged over the set's visitors, by arm.
    """
    t, y, d = (np.asarray(v, dtype=np.float64) for v in (t, y, d))
    mu0, mu1 = np.asarray(mu0, dtype=np.float64), np.asarray(mu1, dtype=np.float64)
    p = clip_p(p_nv, clip)
    pc = corrected_propensity(p_nv, mu0, mu1, 1, clip)
    factor = (1.0 - mu0) / (1.0 - mu1)
    nv, tr = y == 0, t == 1
    v1, v0 = y[tr].mean(), y[~tr].mean()
    return {
        "users": int(t.size),
        "treated_share": float(t.mean()),
        "visit_rate_treated": float(v1),
        "visit_rate_control": float(v0),
        "treated_share_among_nonvisitors": float(t[nv].mean()),
        "mean_p_nv_clipped_nonvisitors": float(p[nv].mean()),
        "treated_share_among_visitors": float(t[~nv].mean()),
        "mean_p_nv_clipped_visitors": float(p[~nv].mean()),
        "exposure_rate_treated": float(d[tr].mean()),
        "visit_rate_odds_factor_1mv1_over_1mv0": float((1 - v1) / (1 - v0)),
        "mean_mu0": float(mu0.mean()),
        "mean_mu1": float(mu1.mean()),
        "r2c_r1_factor_mean_treated_visitors": float(factor[~nv & tr].mean()),
        "r2c_r1_factor_mean_control_visitors": float(factor[~nv & ~tr].mean()),
        "r2c_r1_factor_mean_nonvisitors": float(factor[nv].mean()),
        "dim_itt_per_1000_users": float(1000 * (v1 - v0)),
        "ht_itt_per_1000_users": float(1000 * np.mean(t * y / p - (1 - t) * y / (1 - p))),
        "ht_r2c_r1_itt_per_1000_users": float(1000 * np.mean(t * y / pc - (1 - t) * y / (1 - pc))),
    }


# ---------------------------------------------------------------------------
# S4: calibration by decile
# ---------------------------------------------------------------------------
def decile_differences(arr: np.ndarray) -> np.ndarray:
    """Within-decile sums from prefix sums at the ten decile cut points (B, 10, cols)."""
    first = arr[:, :1, :]
    return np.concatenate([first, np.diff(arr, axis=1)], axis=1)


# ---------------------------------------------------------------------------
# R3: the cluster bootstrap over feature-vector groups
# ---------------------------------------------------------------------------
def cluster_poisson_chunk(group: np.ndarray, n_groups: int, reps: int, seed, chunk: int):
    """(rows, reps) uint8 weights: one Poisson(1) draw per group, shared by its rows."""
    rng = np.random.default_rng([*np.atleast_1d(seed).tolist(), chunk])
    wt = np.empty((group.size, reps), dtype=np.uint8)
    for b in range(reps):
        wt[:, b] = rng.poisson(1.0, n_groups).astype(np.uint8)[group]
    return wt


# ---------------------------------------------------------------------------
# R9: policy comparisons on the release-pipeline simulation (exact expectations)
# ---------------------------------------------------------------------------
# Cell order within a stratum: (T, D, Y) as in ceu.pipeline_sim.CELLS
_T1Y1 = (S.CELL_T == 1) & (S.CELL_Y == 1)
_T1Y0 = (S.CELL_T == 1) & (S.CELL_Y == 0)
_T0Y1 = (S.CELL_T == 0) & (S.CELL_Y == 1)
_T0Y0 = (S.CELL_T == 0) & (S.CELL_Y == 0)
_D1Y1 = (S.CELL_D == 1) & (S.CELL_Y == 1)
_D1Y0 = (S.CELL_D == 1) & (S.CELL_Y == 0)
_T1 = S.CELL_T == 1


def prefix_fractions(order: np.ndarray, size: np.ndarray, target: float) -> np.ndarray:
    """Share of each stratum in the shortest prefix (strata taken whole, in ``order``,
    the last one in part) whose total ``size`` reaches ``target``."""
    f = np.zeros(size.size)
    left = target
    for s in order:
        if left <= 0:
            break
        take = min(1.0, left / size[s]) if size[s] > 0 else 1.0
        f[s] = take
        left -= take * size[s]
    return f


def sim_estimates(c: np.ndarray, rw: np.ndarray, clip, r_corr: np.ndarray | None) -> dict:
    """Expected estimates of incremental visits and paid exposures on released counts.

    ``c``: (strata, 6) expected released counts in the set; ``rw``: (strata,) weight of a
    non-visitor (r, by test); ``r_corr``: (strata,) r of the R2(c) correction, or None.
    Estimators use the true strata as their nuisances (the oracle versions).
    """
    nv_t = c[:, _T1Y0].sum(1)
    nv_c = c[:, _T0Y0].sum(1)
    t_all = c[:, _T1].sum(1)
    c_all = c[:, ~_T1].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = clip_p(np.where(nv_t + nv_c > 0, nv_t / (nv_t + nv_c), CONST_P), clip)
        mu1 = np.where(t_all > 0, c[:, _T1Y1].sum(1) / t_all, 0.0)
        mu0 = np.where(c_all > 0, c[:, _T0Y1].sum(1) / c_all, 0.0)
    out = {}
    ty, cy = c[:, _T1Y1].sum(1), c[:, _T0Y1].sum(1)
    dv, dn = c[:, _D1Y1].sum(1), c[:, _D1Y0].sum(1)
    hds = {"ht": p}
    if r_corr is not None:
        hds["htc"] = corrected_propensity(p, mu0, mu1, r_corr, clip)
    for name, pp in hds.items():
        out[name] = {
            "visits": float((ty / pp - cy / (1.0 - pp)).sum()),
            "exposures": float(((dv + rw * dn) / pp).sum()),
        }
    # weighted released population: non-visitors count rw times
    tw = ty + rw * nv_t
    cw = cy + rw * nv_c
    n_w = tw + cw
    dw = dv + rw * dn
    with np.errstate(invalid="ignore", divide="ignore"):
        yt, yc = ty.sum() / tw.sum(), cy.sum() / cw.sum()
        out["dim"] = {
            "visits": float(n_w.sum() * (yt - yc)),
            "exposures": float(n_w.sum() * dw.sum() / tw.sum()),
        }
        m1w = np.where(tw > 0, ty / tw, 0.0)
        m0w = np.where(cw > 0, cy / cw, 0.0)
        ew = np.where(tw > 0, dw / tw, 0.0)
    out["adjusted"] = {
        "visits": float((n_w * (m1w - m0w)).sum()),
        "exposures": float((n_w * ew).sum()),
    }
    return out


def r9_cell(
    design: S.Design,
    par: S.Params,
    q: float,
    n_release: float,
    clip,
    u: float = 0.10,
    b: float = 0.10,
) -> dict:
    """Do the estimators rank two known policies as the truth does?

    Policies rank strata by true original quantities: ITT(x), reach e(x) and incremental
    visits per exposure tau_c(x) = ITT(x)/e(x). Sets are chosen on the expected release:
    user budget u = top u of released rows; exposure budget b planned with the released
    reach (what a reach model fitted on the release learns). The truth evaluates the same
    sets in the original population of the released mix of tests (each test weighted by
    the rows it keeps after re-balancing, before negative sampling, as in
    ``ceu.pipeline_sim.truth``): incremental visits, and incremental visits per exposure
    if every user of the set were treated.
    """
    n_orig = S.n_orig_for_release(design, par, q, n_release)
    ex = S.expected_release(design, par, q, n_orig)
    K, L = design.K, S.LEVELS
    rel = ex["release"].reshape(K * L, 6)
    orig = ex["orig"]
    sp = S.strata_probs(design, par)
    w_s = (
        orig[..., _T1].sum(-1) * ex["rho"][:, None] + orig[..., ~_T1].sum(-1) * ex["sigma"][:, None]
    ).reshape(-1)
    itt = (sp["v1"] - sp["v0"]).reshape(-1)
    e = sp["e"].reshape(-1)
    tau = itt / e
    n_s = rel.sum(1)
    t_s = rel[:, _T1].sum(1)
    e_rel = (rel[:, _D1Y1].sum(1) + rel[:, _D1Y0].sum(1)) / t_s
    q_s = np.repeat(ex["q_k"], L)
    r_true = 1.0 / q_s
    ones = np.ones(K * L)

    def order(score):
        return np.argsort(-score, kind="stable")

    pol = {"itt": order(itt), "reach": order(e), "tau": order(tau)}
    user_sets = {k: prefix_fractions(o, n_s, u * n_s.sum()) for k, o in pol.items()}
    exp_sets = {
        k: prefix_fractions(o, n_s * e_rel, b * (n_s * e_rel).sum())
        for k, o in pol.items()
        if k in ("itt", "tau")
    }

    def truth(f):
        return {"visits": float((f * w_s * itt).sum()), "exposures": float((f * w_s * e).sum())}

    def est(f, rw, rc):
        return sim_estimates(f[:, None] * rel, rw, clip, rc)

    ests = ("ht", "htc", "dim", "adjusted")
    out = {"q": q, "K": K, "release_rows": float(n_s.sum())}
    # H1 analogue: incremental visits at user budget u, ITT ranking minus reach ranking
    tv = {k: truth(f)["visits"] for k, f in user_sets.items()}
    ev = {k: est(f, ones, ones) for k, f in user_sets.items()}
    out["h1"] = {
        "truth_diff_itt_minus_reach": tv["itt"] - tv["reach"],
        "estimated_diff_itt_minus_reach": {
            m: ev["itt"][m]["visits"] - ev["reach"][m]["visits"] for m in ests
        },
    }
    # H2 analogue: incremental visits per 1,000 exposures, tau ranking minus ITT ranking
    tr = {k: truth(f) for k, f in exp_sets.items()}
    vpe_true = {k: 1000 * v["visits"] / v["exposures"] for k, v in tr.items()}
    h2 = {"truth_vpe": vpe_true, "truth_g": vpe_true["tau"] - vpe_true["itt"]}
    for tag, rw, rc in (("r1", ones, ones), ("true_r", r_true, r_true)):
        ee = {k: est(f, rw, rc) for k, f in exp_sets.items()}
        v = {m: {k: 1000 * ee[k][m]["visits"] / ee[k][m]["exposures"] for k in ee} for m in ests}
        h2[tag] = {"vpe": v, "g": {m: v[m]["tau"] - v[m]["itt"] for m in ests}}
    # composition of the ITT ranking's exposure-budget set (released counts, r = 1)
    f = exp_sets["itt"]
    c = f[:, None] * rel
    h2["itt_set"] = {
        "share_of_released_rows": float(c.sum() / n_s.sum()),
        "visit_rate_treated": float(c[:, _T1Y1].sum() / c[:, _T1].sum()),
        "visit_rate_control": float(c[:, _T0Y1].sum() / c[:, ~_T1].sum()),
    }
    out["h2"] = h2
    return out
