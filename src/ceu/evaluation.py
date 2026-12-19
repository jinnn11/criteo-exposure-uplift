"""Evaluation of the targeting policies on the held-out set (PREREGISTRATION.md, sections
3, 6 and 7; Amendment 1, A3 and A5.1).

Every metric here is a smooth function of weighted sums of row quantities over the first
k users of a policy's order, at cut points fixed on the full sample:

- per-user value V(u) under HT-design, the difference in means (DiM) and AIPW-p̂;
- value per paid exposure VPE(b) at exposure budgets b, planned with ê, or with the R2
  cost model e_r;
- the R2 versions at a non-visitor weight r: every non-visitor counts r times in user
  counts, exposure counts and budget totals, HT numerators are unchanged, R2(c) corrects
  the HT-design propensity at r, and AIPW re-calibrates its nuisances to the weighted
  population.

``prefix_sums`` computes the sums for a batch of weight vectors. Unit weights give the
point estimates; Poisson(1) weights, drawn once per replicate and shared by every policy,
give the paired bootstrap. ``derive_*`` turn sums into metrics, so point estimates and
replicates go through one code path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ceu.effects import clip_p, corrected_propensity, downsampled_to_original
from ceu.policy_eval import exposure_prefix, policy_order

PCTS = np.arange(1, 101)  # u = 1%, ..., 100%
MAX_BLOCK = 1 << 16  # rows per matrix product, so a long segment never needs a big temporary
SUPPORTS = ("all", "vis", "exp", "cnv")


def pct_of(frac: float) -> int:
    """A budget fraction given as a decimal (0.1) as an integer percentage (10)."""
    p = round(100 * frac)
    if not math.isclose(p, 100 * frac, abs_tol=1e-9) or not 1 <= p <= 100:
        raise ValueError(f"budget fraction must be a whole percentage in (0, 1]: {frac}")
    return p


# ---------------------------------------------------------------------------
# Row quantities
# ---------------------------------------------------------------------------
@dataclass
class Columns:
    """Named row quantities of the evaluation set, each stored on its support.

    Supports: 'all' (every user), 'vis' (visitors), 'exp' (exposed users, all treated)
    and 'cnv' (control non-visitors). A column is zero outside its support, so its sums
    only need the support's rows.
    """

    n: int
    rows: dict[str, np.ndarray]
    values: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)

    def support_of(self, name: str) -> str:
        for s, cols in self.values.items():
            if name in cols:
                return s
        raise KeyError(name)


def aipw_terms(t, y, d, nuis: dict, r: float, clip) -> tuple[np.ndarray, np.ndarray]:
    """Γ^Y_r and Γ^D_r with evaluation nuisances re-calibrated to non-visitor weight r (A3).

    nuis holds m0, m1 (visit given arm), p_all (treatment), a_hat (exposure among treated
    visitors) and e_minus (exposure among treated non-visitors), cross-fitted on the
    evaluation set. At r = 1 this is AIPW-p̂ with exposure model m1 â + (1 − m1) ê⁻.
    """
    m0, m1 = nuis["m0"], nuis["m1"]
    ph, ah, em = nuis["p_all"], nuis["a_hat"], nuis["e_minus"]
    a1, a0 = m1 + r * (1.0 - m1), m0 + r * (1.0 - m0)
    m0r, m1r = downsampled_to_original(m0, r), downsampled_to_original(m1, r)
    phr = clip_p(ph * a1 / (ph * a1 + (1.0 - ph) * a0), clip)
    er = (m1 * ah + r * (1.0 - m1) * em) / a1
    tf, yf, df = (np.asarray(v, dtype=np.float64) for v in (t, y, d))
    gy = m1r - m0r + tf * (yf - m1r) / phr - (1.0 - tf) * (yf - m0r) / (1.0 - phr)
    gd = er + tf * (df - er) / phr
    return gy, gd


def cost_model(mu1, a_hat, e_minus, r: float) -> np.ndarray:
    """R2 exposure model at weight r from the training models: e_r (section 8, R2(b))."""
    return (mu1 * a_hat + r * (1.0 - mu1) * e_minus) / (mu1 + r * (1.0 - mu1))


def build_columns(
    t,
    y,
    d,
    p_nv,
    p_nv_logit,
    mu0,
    mu1,
    r_grid,
    clip,
    nuis: dict | None = None,
    aipw_r: tuple = (),
) -> Columns:
    """All row quantities the metrics need.

    HT-design (p_nv clipped): 'hy' = h^Y on visitors; 'hd_v', 'hd_n' = h^D of exposed
    visitors and non-visitors (so that Σ ρ h^D = hd_v + r hd_n). The same for the
    logistic propensity ('hy_logit', 'hdl_*') and for R2(c) at each r ('hy_c{r}',
    'hdc{r}_*', with mu0 and mu1 the training outcome models). DiM: 'vis', 'ty' (treated
    visitors), 'cn' (control non-visitors), 'cnt' (users), 'd_v', 'd_n' (exposed visitors
    and non-visitors). AIPW: 'gy_r{r}', 'gd_r{r}' = ρ Γ^Y_r and ρ Γ^D_r on every user, for
    r = 1 and for each r in ``aipw_r``.
    """
    t, y, d = (np.asarray(v, dtype=np.int8) for v in (t, y, d))
    if np.any(d[t == 0] != 0):
        raise ValueError("exposure among controls: one-sided noncompliance is violated")
    n = t.size
    vis = np.flatnonzero(y == 1)
    exp = np.flatnonzero(d == 1)
    cnv = np.flatnonzero((t == 0) & (y == 0))
    cols = Columns(n=n, rows={"all": None, "vis": vis, "exp": exp, "cnv": cnv})
    p, pl = clip_p(p_nv, clip), clip_p(p_nv_logit, clip)

    tv = t[vis].astype(np.float64)
    v = {"vis": np.ones(vis.size), "ty": tv}
    v["hy"] = tv / p[vis] - (1.0 - tv) / (1.0 - p[vis])
    v["hy_logit"] = tv / pl[vis] - (1.0 - tv) / (1.0 - pl[vis])
    for r in r_grid:
        pc = corrected_propensity(p_nv[vis], mu0[vis], mu1[vis], r, clip)
        v[f"hy_c{r:g}"] = tv / pc - (1.0 - tv) / (1.0 - pc)
    cols.values["vis"] = v

    ye = y[exp].astype(np.float64)
    e = {"d_v": ye, "d_n": 1.0 - ye}
    e["hd_v"], e["hd_n"] = ye / p[exp], (1.0 - ye) / p[exp]
    e["hdl_v"], e["hdl_n"] = ye / pl[exp], (1.0 - ye) / pl[exp]
    for r in r_grid:
        pc = corrected_propensity(p_nv[exp], mu0[exp], mu1[exp], r, clip)
        e[f"hdc{r:g}_v"], e[f"hdc{r:g}_n"] = ye / pc, (1.0 - ye) / pc
    cols.values["exp"] = e

    cols.values["cnv"] = {"cn": np.ones(cnv.size)}

    a = {"cnt": np.ones(n)}
    if nuis is not None:
        for r in sorted({1, *aipw_r}):
            gy, gd = aipw_terms(t, y, d, nuis, r, clip)
            rho = np.where(y == 1, 1.0, float(r))
            a[f"gy_r{r:g}"], a[f"gd_r{r:g}"] = rho * gy, rho * gd
    cols.values["all"] = a
    return cols


# ---------------------------------------------------------------------------
# Cut points (prefix lengths of a policy's order), fixed on the full sample
# ---------------------------------------------------------------------------
def user_pct_cuts(n: int) -> np.ndarray:
    """ceil(p n / 100) for p = 1, ..., 100 (exact integer arithmetic)."""
    return -(-(PCTS * n) // 100)


def fl_cuts(n: int) -> np.ndarray:
    """Fernández-Loría et al.'s prefixes: the first max(int(u n), 1) users, u = 1%, ..., 100%.

    Their code (``uplift_curve`` in code/empirical/criteo_common.py) computes
    ``np.maximum((FRACTIONS * n).astype(int), 1)`` with ``FRACTIONS = np.arange(1, 101) / 100``;
    the same float expression is used here so the prefixes match theirs exactly.
    """
    return np.maximum((PCTS / 100 * n).astype(int), 1)


def weighted_user_cut(cum_rho: np.ndarray, n_r: int, pct: int) -> int:
    """Shortest prefix whose weighted user count reaches pct% of n_r (integer weights)."""
    k = int(np.searchsorted(100 * cum_rho, pct * n_r, side="left")) + 1
    return min(k, cum_rho.size)


def policy_cut_groups(
    order: np.ndarray,
    e_hat: np.ndarray,
    rho: dict,
    cost: dict,
    user_fracs,
    exp_fracs,
    r_grid,
    with_pcts: bool = True,
    with_fl: bool = False,
    with_e_hat: bool = True,
) -> dict[str, np.ndarray]:
    """Cut groups of one policy.

    'u': the 100 user percentages (r = 1); 'fl': Fernández-Loría's prefixes; 'be': the
    exposure budgets planned with ê (the primary sets); 'ur{r}': user budgets at weight r
    (shortest prefix with Σ ρ ≥ u Σ_all ρ); 'br{r}': exposure budgets planned with the R2
    cost model (shortest prefix with Σ ρ e_r ≥ b Σ_all ρ e_r). ``rho[r]`` holds integer
    row weights (r for non-visitors, 1 for visitors) and ``cost[r]`` = ρ e_r.
    """
    n = order.size
    g: dict[str, np.ndarray] = {}
    if with_pcts:
        g["u"] = user_pct_cuts(n)
    if with_fl:
        g["fl"] = fl_cuts(n)
    if with_e_hat:
        cum_e = np.cumsum(e_hat[order])
        e_all = float(np.sum(e_hat))
        g["be"] = np.array([exposure_prefix(cum_e, e_all, b) for b in exp_fracs])
    for r in r_grid:
        cum_rho = np.cumsum(rho[r][order])
        n_r = int(cum_rho[-1])
        g[f"ur{r:g}"] = np.array([weighted_user_cut(cum_rho, n_r, pct_of(u)) for u in user_fracs])
        cum_c = np.cumsum(cost[r][order])
        c_all = float(np.sum(cost[r]))
        g[f"br{r:g}"] = np.array([exposure_prefix(cum_c, c_all, b) for b in exp_fracs])
    return g


# ---------------------------------------------------------------------------
# Plans and prefix sums
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    """What to sum for one policy.

    ``cuts``: sorted unique prefix lengths; ``groups``: group -> positions in ``cuts``;
    ``group_cols``: group -> column names; ``support_order``: support -> positions into the
    support's rows in policy order (row IDs for 'all'); ``support_bounds``: support -> how
    many of the support's rows are among the first k users, for each cut k;
    ``support_cols``: support -> the columns summed on it.
    """

    pid: str
    cuts: np.ndarray
    groups: dict[str, np.ndarray]
    group_cols: dict[str, list[str]]
    support_order: dict[str, np.ndarray]
    support_bounds: dict[str, np.ndarray]
    support_cols: dict[str, list[str]]


def make_plan(pid: str, order: np.ndarray, groups: dict, group_cols: dict, cols: Columns) -> Plan:
    for g, c in groups.items():
        c = np.asarray(c)
        if c.min() < 1 or c.max() > cols.n:
            raise ValueError(f"{pid}/{g}: cut points must lie in [1, n]")
    cuts = np.unique(np.concatenate([np.asarray(c, dtype=np.int64) for c in groups.values()]))
    pos = {g: np.searchsorted(cuts, np.asarray(c, dtype=np.int64)) for g, c in groups.items()}
    needed = sorted({c for g in groups for c in group_cols[g]})
    by_support: dict[str, list[str]] = {}
    for c in needed:
        by_support.setdefault(cols.support_of(c), []).append(c)
    if cols.n >= 2**31:
        raise ValueError("row positions are stored as int32")
    rank = np.empty(cols.n, dtype=np.int64)
    rank[order] = np.arange(cols.n)
    s_order, s_bounds = {}, {}
    for s in by_support:
        if s == "all":
            s_order[s] = np.asarray(order, dtype=np.int32)
            s_bounds[s] = cuts.copy()
            continue
        r_s = rank[cols.rows[s]]
        o = np.argsort(r_s, kind="stable")
        s_order[s] = o.astype(np.int32)
        s_bounds[s] = np.searchsorted(r_s[o], cuts, side="left")
    return Plan(
        pid, cuts, pos, {g: list(group_cols[g]) for g in groups}, s_order, s_bounds, by_support
    )


def segment_prefix(w: np.ndarray, v: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    """Running sums at each bound: out[b, i, j] = Σ_{row < bounds[i]} w[row, b] v[row, j].

    ``w`` is (rows, B) in the summation order (uint8 Poisson counts or float weights) and
    ``v`` is (rows, J); ``bounds`` is nondecreasing.
    """
    nb, nj = w.shape[1], v.shape[1]
    out = np.empty((nb, bounds.size, nj))
    acc = np.zeros((nb, nj))
    prev = 0
    for i, z in enumerate(np.asarray(bounds, dtype=np.int64)):
        for a in range(prev, int(z), MAX_BLOCK):
            b = min(a + MAX_BLOCK, int(z))
            acc += w[a:b].T.astype(np.float64) @ v[a:b]
        out[:, i] = acc
        prev = int(z)
    return out


def prefix_sums(plan: Plan, cols: Columns, wt: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted sums over the first k users of the plan's order, per cut group.

    ``wt`` is (n, B): one weight vector per replicate, in row-ID order. Returns
    group -> array (B, cuts in the group, columns of the group).
    """
    per_col: dict[str, np.ndarray] = {}
    for s, names in plan.support_cols.items():
        o = plan.support_order[s]
        w = wt[o] if s == "all" else wt[cols.rows[s][o]]
        v = np.column_stack([cols.values[s][c][o] for c in names])
        sums = segment_prefix(w, v, plan.support_bounds[s])
        for j, c in enumerate(names):
            per_col[c] = sums[:, :, j]
    return {
        g: np.stack([per_col[c][:, plan.groups[g]] for c in plan.group_cols[g]], axis=-1)
        for g in plan.groups
    }


def totals(cols: Columns, wt: np.ndarray) -> dict[str, np.ndarray]:
    """Weighted population sums of every column: name -> (B,)."""
    out = {}
    for s, vals in cols.values.items():
        names = list(vals)
        rows = np.arange(cols.n) if s == "all" else cols.rows[s]
        w = wt[rows]
        v = np.column_stack([vals[c] for c in names])
        sums = segment_prefix(w, v, np.array([rows.size]))[:, 0, :]
        for j, c in enumerate(names):
            out[c] = sums[:, j]
    return out


def poisson_chunk(n: int, reps: int, seed: int, chunk: int) -> np.ndarray:
    """(n, reps) uint8 Poisson(1) weights of one chunk; chunk c uses SeedSequence([seed, c])."""
    rng = np.random.default_rng([seed, chunk])
    wt = np.empty((n, reps), dtype=np.uint8)
    for b in range(reps):
        wt[:, b] = rng.poisson(1.0, n)
    return wt


# ---------------------------------------------------------------------------
# Metrics from sums
# ---------------------------------------------------------------------------
def col(arr: np.ndarray, names: list[str], name: str) -> np.ndarray:
    return arr[..., names.index(name)]


def population_size(tot: dict, r: float) -> np.ndarray:
    """Σ ρ over all users: visitors count once, non-visitors r times."""
    return tot["vis"] + r * (tot["cnt"] - tot["vis"])


def _dim_parts(get, r: float):
    """Arm means and treated count at weight r from the DiM columns of a set."""
    cnt, vis, ty, cn = get("cnt"), get("vis"), get("ty"), get("cn")
    cy = vis - ty
    tn = (cnt - vis) - cn
    treated, control = ty + r * tn, cy + r * cn
    with np.errstate(invalid="ignore", divide="ignore"):
        yt, yc = ty / treated, cy / control
    return yt, yc, treated, vis + r * (cnt - vis)


def value_per_user(arr, names, tot, est: str, r: float) -> np.ndarray:
    """V(u) per 1,000 users of the (re-weighted) population for each set: (B, sets)."""
    n_r = population_size(tot, r)[:, None]

    def get(c):
        return col(arr, names, c)

    if est == "ht":
        return 1000.0 * get("hy") / n_r
    if est == "ht_logit":
        return 1000.0 * get("hy_logit") / n_r
    if est == "htc":
        return 1000.0 * get(f"hy_c{r:g}") / n_r
    if est == "aipw":
        return 1000.0 * get(f"gy_r{r:g}") / n_r
    if est == "dim":
        yt, yc, _, n_s = _dim_parts(get, r)
        return 1000.0 * n_s / n_r * (yt - yc)
    raise ValueError(est)


def population_value(tot, est: str, r: float) -> np.ndarray:
    """V(1) per 1,000 users: the whole population treated, (B,)."""
    arr = np.column_stack(list(tot.values()))[:, None, :]
    return value_per_user(arr, list(tot), tot, est, r)[:, 0]


def per_exposure(arr, names, tot, est: str, r: float) -> dict[str, np.ndarray]:
    """VPE per 1,000 paid exposures, value per 1,000 users, realized exposures and the
    share of users, for each set: name -> (B, sets)."""

    def get(c):
        return col(arr, names, c)

    n_r = population_size(tot, r)[:, None]
    out = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        if est == "dim":
            yt, yc, treated, n_s = _dim_parts(get, r)
            d_t = (get("d_v") + r * get("d_n")) / treated
            out["vpe"] = 1000.0 * (yt - yc) / d_t
            out["value_per_1000_users"] = 1000.0 * n_s / n_r * (yt - yc)
            out["exposed_share_of_treated"] = d_t
        else:
            if est == "ht":
                num, den = get("hy"), get("hd_v") + r * get("hd_n")
            elif est == "ht_logit":
                num, den = get("hy_logit"), get("hdl_v") + r * get("hdl_n")
            elif est == "htc":
                num, den = get(f"hy_c{r:g}"), get(f"hdc{r:g}_v") + r * get(f"hdc{r:g}_n")
            elif est == "aipw":
                num, den = get(f"gy_r{r:g}"), get(f"gd_r{r:g}")
            else:
                raise ValueError(est)
            out["vpe"] = 1000.0 * num / den
            out["value_per_1000_users"] = 1000.0 * num / n_r
            out["realized_exposures"] = den
    if "cnt" in names and "vis" in names:
        out["share_of_users"] = (get("vis") + r * (get("cnt") - get("vis"))) / n_r
    return out


def qini(curve: np.ndarray) -> np.ndarray:
    """Mean over u = 1%, ..., 100% of V(u) − u V(1); ``curve`` is (B, 100)."""
    return np.mean(curve - (PCTS / 100.0)[None, :] * curve[:, -1:], axis=1)


def fl_curve(arr, names) -> np.ndarray:
    """Fernández-Loría et al.'s V(u) per 1,000 users: 1000 u (ȳ_T − ȳ_C) among their prefix.

    As in their ``uplift_curve``, u is the nominal fraction and the control count is
    floored at 1.
    """

    def get(c):
        return col(arr, names, c)

    cnt, vis, ty, cn = get("cnt"), get("vis"), get("ty"), get("cn")
    cy = vis - ty
    n1 = cnt - cn - cy
    n0 = cy + cn
    return 1000.0 * (PCTS / 100.0)[None, :] * (ty / n1 - cy / np.maximum(n0, 1.0))


# ---------------------------------------------------------------------------
# Summaries and decision rules
# ---------------------------------------------------------------------------
def ci95(draws: np.ndarray) -> list[float]:
    """95% percentile interval over replicates (axis 0), ignoring non-finite replicates."""
    d = np.asarray(draws, dtype=np.float64)
    return np.nanpercentile(np.where(np.isfinite(d), d, np.nan), [2.5, 97.5], axis=0).tolist()


def summary(point: float, draws: np.ndarray) -> dict:
    d = np.asarray(draws, dtype=np.float64)
    fin = np.isfinite(d)
    out = {"point": float(point), "ci95": ci95(d), "se": float(np.std(d[fin], ddof=1))}
    if not fin.all():
        out["nonfinite_replicates"] = int((~fin).sum())
    return out


def excludes_zero(ci: list[float]) -> bool:
    return ci[0] > 0 or ci[1] < 0


def h1_readout(r_reach: dict, denom: dict, diff: dict) -> dict:
    """One H1 readout for one reach model under the ratio stability rule.

    r_reach, denom and diff are summaries of R, its denominator and the paired difference
    reach − ITT*. If the denominator's 95% CI includes 0, the paired difference is the
    readout instead of R.
    """
    stable = excludes_zero(denom["ci95"])
    return {
        "stable": stable,
        "share": r_reach,
        "denominator": denom,
        "paired_difference_reach_minus_itt": diff,
        "reported": "share" if stable else "paired_difference_reach_minus_itt",
    }


def h1_quote(readouts: dict) -> dict:
    """The smaller of the ê and ê⁻ values of one readout (PREREGISTRATION.md, H1).

    Only stable readouts are shares; if either is unstable, both paired differences are
    reported and no share is quoted.
    """
    if not all(r["stable"] for r in readouts.values()):
        return {"quoted": None, "reason": "a denominator CI includes 0 (ratio stability rule)"}
    pid = min(readouts, key=lambda k: readouts[k]["share"]["point"])
    return {"quoted": pid, **readouts[pid]["share"]}


def ci_sign(ci: list[float]) -> int:
    """+1 if a 95% CI lies above 0, −1 if below, 0 if it includes 0."""
    return 1 if ci[0] > 0 else -1 if ci[1] < 0 else 0


# The two conclusions an H1 readout supports, each read from a 95% CI against 0.
H1_CONCLUSIONS = {
    "share": "reach reproduces part of ITT*'s value above random (the share against 0)",
    "paired_difference_reach_minus_itt": "reach falls short of, matches or exceeds ITT* "
    "(the paired difference reach − ITT* against 0)",
}


def h1_robustness(readouts: dict, primary: str = "ht") -> dict:
    """The robustness label of PREREGISTRATION.md, section 2, for one H1 readout.

    ``readouts``: estimator -> ``h1_readout`` of one reach model at one budget (or the
    Qini), with the primary estimator under ``primary``. Section 2 labels a conclusion
    "not robust" if its direction or significance flips between HT-design and DiM or
    AIPW-p̂. An H1 readout supports two conclusions (``H1_CONCLUSIONS``): that reach
    reproduces part of ITT*'s value (the share's CI against 0, compared only when every
    estimator's ratio is stable, since an unstable ratio is not reported) and whether reach
    falls short of ITT* (the CI of the paired difference reach − ITT* against 0, always
    compared). The label is "robust" only if both keep their CI sign under every
    estimator. (Corrected after the Step 4 results: the first version compared the share
    alone, which a share between 85% and 100% passes whatever the shortfall does.)
    """
    quantities = ["paired_difference_reach_minus_itt"]
    if all(r["stable"] for r in readouts.values()):
        quantities.insert(0, "share")
    signs = {q: {e: ci_sign(r[q]["ci95"]) for e, r in readouts.items()} for q in quantities}
    flips = [
        {"quantity": q, "estimator": e, "ci_sign": s[e], "primary_ci_sign": s[primary]}
        for q, s in signs.items()
        for e in s
        if e != primary and s[e] != s[primary]
    ]
    return {
        "compared": quantities,
        "ci_sign_by_estimator": signs,
        "flips": flips,
        "label": "not robust" if flips else "robust",
    }


def h2_cell_spec(r_values=(1, 5, 20)) -> dict[str, tuple[str, str, int]]:
    """The ten cells that decide whether G(10%) is robust (Amendment 1, A3).

    Cell name -> (estimator, set group, r). HT-design R2(a) ('ht'), HT-design R2(c) ('htc')
    and AIPW-p̂ ('aipw') at r = 1, 5 and 20, and DiM ('dim') at r = 1 only. The r = 1 cells
    use the primary sets, planned with ê ('be'); the others use the sets planned with the
    R2 cost model e_r ('br{r}').
    """
    spec = {}
    for est in ("ht", "htc", "aipw"):
        for r in r_values:
            spec[f"{est}_r{r}"] = (est, "be" if r == 1 else f"br{r}", r)
    spec["dim_r1"] = ("dim", "be", 1)
    return spec


H2_CELLS = h2_cell_spec()


def outside_clip(p: np.ndarray, clip) -> float:
    """Share of propensities outside the clip interval, i.e. changed by the clip."""
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean((p < clip[0]) | (p > clip[1]))) if p.size else 0.0


def crossing_point(points: dict) -> float | None:
    """The r at which a point estimate first changes sign, linear in log r between
    adjacent grid values (A3); None without a sign change."""
    rs = sorted(points)
    for lo, hi in zip(rs[:-1], rs[1:], strict=True):
        a, b = points[lo], points[hi]
        if a == 0:
            return float(lo)
        if (a > 0) != (b > 0):
            frac = a / (a - b)
            return float(math.exp(math.log(lo) + frac * (math.log(hi) - math.log(lo))))
    return None


def h2_decision(cells: dict, primary: str, ht_by_r: dict) -> dict:
    """The H2 robustness rule and its readings (Amendment 1, A3), in their written order.

    ``cells``: name -> summary of G(10%) in each of the ten rule cells; ``primary``: the
    name of the primary cell (HT-design R2(a), r = 1); ``ht_by_r``: r -> point estimate of
    G(10%) under HT-design R2(a), r = 1 being the primary cell.

    1. Robust if every cell's 95% CI excludes 0 with the same sign.
    2. Otherwise, if every CI includes 0: the null reading (quote the upper end of the
       primary cell's CI).
    3. Otherwise, if the HT-design R2(a) point estimate has a different sign at r = 1 and
       at r = 20: "depends on the unknown sampling rate", with the crossing point.
    4. Otherwise: not robust, naming the cells that fail.

    A failing cell is one whose CI includes 0 or lies on the other side of 0 from the
    primary cell's (from the majority of significant cells if the primary CI includes 0).
    """
    signs = {k: ci_sign(v["ci95"]) for k, v in cells.items()}
    vals = list(signs.values())
    rs = sorted(ht_by_r)
    sign_change = (ht_by_r[rs[0]] > 0) != (ht_by_r[rs[-1]] > 0)
    if all(s == 1 for s in vals) or all(s == -1 for s in vals):
        reading = "robust"
    elif all(s == 0 for s in vals):
        reading = "null"
    elif sign_change:
        reading = "depends_on_r"
    else:
        reading = "not_robust"
    ref = signs[primary]
    if ref == 0:
        nonzero = [s for s in vals if s != 0]
        ref = 1 if nonzero.count(1) >= nonzero.count(-1) else -1
    failing = [] if reading == "robust" else [k for k, s in signs.items() if s != ref]
    return {
        "reading": reading,
        "robust": reading == "robust",
        "cells_ci_sign": signs,
        "failing_cells": failing,
        "primary_cell": primary,
        "primary_ci95_upper": cells[primary]["ci95"][1],
        "ht_r2a_point_by_r": {f"{r:g}": float(ht_by_r[r]) for r in rs},
        "ht_r2a_sign_differs_between_r1_and_r20": sign_change,
        "crossing_r": crossing_point(ht_by_r) if sign_change else None,
    }


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rank correlation with average ranks for ties."""
    from scipy.stats import rankdata

    ra, rb = rankdata(a), rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def top_overlap(order_a: np.ndarray, order_b: np.ndarray, k: int) -> float:
    """Jaccard overlap of two policies' first k users."""
    a, b = set(order_a[:k].tolist()), set(order_b[:k].tolist())
    return len(a & b) / len(a | b)


def log_r2(itt: np.ndarray, e: np.ndarray) -> dict:
    """Share of the variance of log ITT̂ explained by log ê (users with ITT̂ > 0)."""
    m = (itt > 0) & (e > 0)
    x, y = np.log(e[m]), np.log(itt[m])
    r = np.corrcoef(x, y)[0, 1]
    return {
        "r_squared": float(r * r),
        "users_with_positive_itt": int(m.sum()),
        "share": float(m.mean()),
    }


def orders_for(scores: dict, tie_key: np.ndarray) -> dict[str, np.ndarray]:
    return {k: policy_order(v, tie_key) for k, v in scores.items()}
