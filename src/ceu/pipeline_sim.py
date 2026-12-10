"""Simulation of Criteo's documented release pipeline, with a known truth (Result 0).

Original population: K pooled randomized tests with one-sided exposure. A user's
stratum is (test k, activity level a). Within a stratum, a user is a complier
(would be shown an ad if treated) with probability e; the untreated visit probability
is v0, and a complier's treated visit probability is v1c > v0 (an effect on the logit
scale). Never-takers and controls visit with probability v0 (exclusion).

Release steps, as documented by Criteo and read in DATA.md:
1. negative sampling: non-visitors of test k are kept with probability q_k, the same in
   both arms; visitors are all kept;
2. re-balancing: each test is brought to exactly 85% treated by dropping rows uniformly
   at random from its over-represented arm.

Because outcome probabilities depend only on the stratum, the release is sampled
exactly at the cell level (multinomial, binomial thinning, multivariate hypergeometric
re-balancing) without materializing the dropped rows, then expanded to rows. Features:
- ``x_act``: activity, identifies the level a (a + 0.9 U);
- ``x_test``: test-encoding, identifies the test and also rises with activity
  (2 code_k + 0.25 a + 0.2 U), like a feature that carries both mechanisms;
- ``x_noise``: pure noise.

The truth is the original relative visit lift in the released mix of tests: tests are
weighted by the users they keep after re-balancing (before negative sampling),
W_k = N_k (pi_k rho_k + (1 - pi_k) sigma_k), with rho_k, sigma_k the arm retention
factors of re-balancing. No estimator can recover the original test weights, which
are not released.

Two release designs share this code (``Design.rebalance``):
- ``"test"`` (the main grid): every test is re-balanced to exactly 85% treated, so
  design-level imbalance among non-visitors comes only from how re-balancing interacts
  with test-level effects;
- ``"pooled"`` (the second calibration, ``unequal_arms``): tests enter at slightly
  different arm ratios that rise with their baseline visit rate, and only the pooled
  release is brought to 85% treated. The spread of the arm ratios is calibrated so the
  test-encoding feature's expected non-visitor gap matches a target z
  (``calibrate_unequal``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy import optimize

LEVELS = 6
BASE_ACTIVITY = np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04])
# Cell order within a stratum: (T, D, Y)
CELLS = ["T1D1Y1", "T1D1Y0", "T1D0Y1", "T1D0Y0", "T0D0Y1", "T0D0Y0"]
CELL_T = np.array([1, 1, 1, 1, 0, 0])
CELL_D = np.array([1, 1, 0, 0, 0, 0])
CELL_Y = np.array([1, 0, 1, 0, 1, 0])
TARGET_SHARE = 0.85
FEATURES = ["x_act", "x_test", "x_noise"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logit(p):
    return np.log(p / (1.0 - p))


@dataclass(frozen=True)
class Design:
    """Test-level heterogeneity, fixed per scenario seed (the calibration fits the rest)."""

    K: int
    w: np.ndarray  # original test size shares
    pi: np.ndarray  # original treated share of each test
    m: np.ndarray  # sampling-rate multipliers (geometric mean 1), applied on the logit scale
    tilt: np.ndarray  # activity mix of each test
    b_k: np.ndarray  # baseline visit logit shift
    g_k: np.ndarray  # reach logit shift
    d_k: np.ndarray  # effect logit shift
    code: np.ndarray  # position of each test on x_test
    beta_a: float = 0.6  # baseline visit logit per activity level
    delta_a: float = 0.1  # effect logit per activity level
    rebalance: str = "test"  # "test": each test to 85% treated; "pooled": the release only


@dataclass(frozen=True)
class Params:
    """Calibrated so the expected release matches the released file's marginals."""

    beta0: float
    gamma0: float
    delta0: float
    gamma_a: float


def make_design(K: int, seed: int, pi_range=(0.82, 0.88), m_range=(0.5, 2.0)) -> Design:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.full(K, 4.0))
    pi = rng.uniform(*pi_range, K)
    logm = rng.uniform(np.log(m_range[0]), np.log(m_range[1]), K)
    m = np.exp(logm - logm.mean())
    return Design(
        K=K,
        w=w,
        pi=pi,
        m=m,
        tilt=rng.uniform(-0.3, 0.3, K),
        b_k=rng.normal(0, 0.3, K),
        g_k=rng.normal(0, 0.3, K),
        d_k=rng.normal(0, 0.3, K),
        code=rng.permutation(K),
    )


def unequal_arms(design: Design, s: float) -> Design:
    """The second-calibration design: unequal arm ratios by test, pooled re-balancing.

    logit(pi_k) = logit(0.85) + s z_k, with z_k the test's standardized baseline-visit
    shift b_k, so tests whose users visit more often hold more treated users (on the
    released file, treated non-visitors have the higher prognostic score). Tests sit on
    x_test in the order of b_k, so x_test carries the design imbalance with one sign.
    Every other parameter is the main design's.
    """
    z = (design.b_k - design.b_k.mean()) / design.b_k.std()
    pi = _sigmoid(_logit(TARGET_SHARE) + s * z)
    code = np.argsort(np.argsort(design.b_k))
    return replace(design, pi=pi, code=code, rebalance="pooled")


def q_tests(design: Design, q: float) -> np.ndarray:
    """Test-specific non-visitor keep rates: logit(q_k) = logit(q) + log(m_k); 1 when q = 1."""
    if q >= 1.0:
        return np.ones(design.K)
    return _sigmoid(_logit(q) + np.log(design.m))


def strata_probs(design: Design, par: Params) -> dict[str, np.ndarray]:
    """(K, L) arrays: activity mix phi, reach e, baseline v0, complier treated v1c, v1."""
    a = np.arange(LEVELS)
    phi = BASE_ACTIVITY[None, :] * np.exp(design.tilt[:, None] * a[None, :])
    phi /= phi.sum(axis=1, keepdims=True)
    e = _sigmoid(par.gamma0 + par.gamma_a * a[None, :] + design.g_k[:, None])
    v0 = _sigmoid(par.beta0 + design.beta_a * a[None, :] + design.b_k[:, None])
    v1c = _sigmoid(_logit(v0) + par.delta0 + design.delta_a * a[None, :] + design.d_k[:, None])
    return {"phi": phi, "e": e, "v0": v0, "v1c": v1c, "v1": e * v1c + (1 - e) * v0}


def cell_probs(design: Design, par: Params) -> np.ndarray:
    """(K, L, 6) probabilities of the (a, T, D, Y) cells within each test (rows sum to 1)."""
    s = strata_probs(design, par)
    pi = design.pi[:, None]
    e, v0, v1c = s["e"], s["v0"], s["v1c"]
    cells = np.stack(
        [
            pi * e * v1c,
            pi * e * (1 - v1c),
            pi * (1 - e) * v0,
            pi * (1 - e) * (1 - v0),
            (1 - pi) * v0,
            (1 - pi) * (1 - v0),
        ],
        axis=-1,
    )
    return cells * s["phi"][..., None]


def _rebalance_factors(n_t: np.ndarray, n_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    over = n_t > TARGET_SHARE / (1 - TARGET_SHARE) * n_c
    rho = np.where(over, TARGET_SHARE / (1 - TARGET_SHARE) * n_c / n_t, 1.0)
    sigma = np.where(over, 1.0, (1 - TARGET_SHARE) / TARGET_SHARE * n_t / n_c)
    return rho, sigma


def expected_release(
    design: Design, par: Params, q: float, n_orig: float = 1.0, rebalance: bool = True
) -> dict:
    """Expected original cells, released cells and re-balancing factors."""
    orig = cell_probs(design, par) * (n_orig * design.w)[:, None, None]
    qk = q_tests(design, q)
    samp = orig * np.where(CELL_Y == 0, qk[:, None, None], 1.0)
    n_t = samp[..., CELL_T == 1].sum(axis=(1, 2))
    n_c = samp[..., CELL_T == 0].sum(axis=(1, 2))
    if design.rebalance == "pooled":  # one pair of retention factors for every test
        n_t, n_c = np.full(design.K, n_t.sum()), np.full(design.K, n_c.sum())
    rho, sigma = _rebalance_factors(n_t, n_c)
    if not rebalance:
        rho, sigma = np.ones_like(rho), np.ones_like(sigma)
    rel = samp * np.where(CELL_T == 1, rho[:, None, None], sigma[:, None, None])
    return {"orig": orig, "release": rel, "rho": rho, "sigma": sigma, "q_k": qk}


def release_marginals(cells: np.ndarray) -> dict[str, float]:
    """Visit rates by arm, exposure among treated and the exposed visit rate."""
    c = cells.reshape(-1, 6).sum(axis=0)
    n_t = c[:4].sum()
    return {
        "visit_rate_treated": (c[0] + c[2]) / n_t,
        "visit_rate_control": c[4] / (c[4] + c[5]),
        "exposure_rate_treated": (c[0] + c[1]) / n_t,
        "visit_rate_exposed_treated": c[0] / (c[0] + c[1]),
    }


TARGET_KEYS = [
    "visit_rate_treated",
    "visit_rate_control",
    "exposure_rate_treated",
    "visit_rate_exposed_treated",
]


def calibrate(design: Design, q: float, targets: dict[str, float]) -> tuple[Params, dict]:
    """Solve for (beta0, gamma0, delta0, gamma_a) so the expected release hits the targets."""
    tgt = np.array([targets[k] for k in TARGET_KEYS])
    v0_guess = targets["visit_rate_control"] * q / (1 - targets["visit_rate_control"] * (1 - q))

    def resid(z):
        par = Params(*z)
        got = release_marginals(expected_release(design, par, q)["release"])
        return _logit(np.array([got[k] for k in TARGET_KEYS])) - _logit(tgt)

    best = None
    for gamma_a in (0.6, 1.0, 0.3):
        z0 = np.array(
            [_logit(v0_guess) - 1.0, _logit(targets["exposure_rate_treated"]) - 2.0, 1.5, gamma_a]
        )
        sol = optimize.least_squares(resid, z0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
        if best is None or sol.cost < best.cost:
            best = sol
        if sol.cost < 1e-20:
            break
    par = Params(*best.x)
    got = release_marginals(expected_release(design, par, q)["release"])
    return par, {"max_abs_logit_residual": float(np.abs(best.fun).max()), "achieved": got}


def calibrate_unequal(
    base: Design, q: float, targets: dict[str, float], z_target: float, n_release: float
) -> tuple[Design, Params, dict]:
    """Second calibration: the four marginals plus the design imbalance.

    Solves for (beta0, gamma0, delta0, gamma_a, s) of ``unequal_arms(base, s)`` so the
    expected release matches the released marginals and the expected non-visitor z of
    x_test at ``n_release`` rows equals ``z_target``.
    """
    tgt = np.array([targets[k] for k in TARGET_KEYS])
    par0, _ = calibrate(base, q, targets)

    def build(z) -> tuple[Design, Params]:
        return unequal_arms(base, z[4]), Params(*z[:4])

    def z_nonvisitors(d: Design, par: Params) -> float:
        n_orig = n_orig_for_release(d, par, q, n_release)
        return expected_balance(d, par, q, n_orig)["x_test"]["nonvisitors"]["z"]

    def resid(z):
        d, par = build(z)
        got = release_marginals(expected_release(d, par, q)["release"])
        r = _logit(np.array([got[k] for k in TARGET_KEYS])) - _logit(tgt)
        return np.append(r, (z_nonvisitors(d, par) - z_target) / z_target)

    z0 = np.array([par0.beta0, par0.gamma0, par0.delta0, par0.gamma_a, 0.02])
    sol = optimize.least_squares(resid, z0, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=4000)
    d, par = build(sol.x)
    got = release_marginals(expected_release(d, par, q)["release"])
    return (
        d,
        par,
        {
            "max_abs_logit_residual": float(np.abs(sol.fun[:4]).max()),
            "achieved": got,
            "arm_ratio_spread_s": float(sol.x[4]),
            "z_target_x_test_nonvisitors": float(z_target),
            "z_achieved_x_test_nonvisitors": float(z_nonvisitors(d, par)),
            "pi_k": d.pi.tolist(),
        },
    )


def truth(design: Design, par: Params, q: float, n_orig: float) -> dict:
    """Original relative lift in the released mix of tests, and related targets."""
    ex = expected_release(design, par, q, n_orig)
    s = strata_probs(design, par)
    v1_k = (s["phi"] * s["v1"]).sum(axis=1)
    v0_k = (s["phi"] * s["v0"]).sum(axis=1)
    n_k = n_orig * design.w
    w_k = n_k * (design.pi * ex["rho"] + (1 - design.pi) * ex["sigma"])
    n_rel = ex["release"].sum()
    rel = ex["release"]
    # HT-design with the true stratum propensity among non-visitors (its analytic target)
    nv_t = rel[..., 1] + rel[..., 3]
    p = nv_t / (nv_t + rel[..., 5])
    s_t = ((rel[..., 0] + rel[..., 2]) / p).sum()
    s_c = (rel[..., 4] / (1 - p)).sum()
    marg = release_marginals(rel)
    # Pooled-X functional on the released scale (what covariate adjustment targets when
    # its models are the true released-file conditionals of the strata)
    n_s = rel.sum(axis=-1)
    mu1_s = (rel[..., 0] + rel[..., 2]) / rel[..., :4].sum(axis=-1)
    mu0_s = rel[..., 4] / rel[..., 4:].sum(axis=-1)
    adj1, adj0 = (n_s * mu1_s).sum() / n_rel, (n_s * mu0_s).sum() / n_rel
    return {
        "rel_lift": float((w_k * v1_k).sum() / (w_k * v0_k).sum() - 1),
        "itt_per_released_row": float((w_k * (v1_k - v0_k)).sum() / n_rel),
        "rel_lift_unweighted_original": float((n_k * v1_k).sum() / (n_k * v0_k).sum() - 1),
        "odds_ratio_released_mix": float(
            ((w_k * v1_k).sum() / (w_k * (1 - v1_k)).sum())
            / ((w_k * v0_k).sum() / (w_k * (1 - v0_k)).sum())
            - 1
        ),
        "expected_ht_design_oracle_rel": float(s_t / s_c - 1),
        "expected_ht_design_oracle_itt": float((s_t - s_c) / n_rel),
        "expected_dim_rel": float(marg["visit_rate_treated"] / marg["visit_rate_control"] - 1),
        "expected_dim_itt": float(marg["visit_rate_treated"] - marg["visit_rate_control"]),
        "expected_adjusted_oracle_rel": float(adj1 / adj0 - 1),
        "expected_adjusted_oracle_itt": float(adj1 - adj0),
        "expected_release_rows": float(n_rel),
        "original_visit_rate_treated": float((n_k * v1_k).sum() / n_k.sum()),
        "original_visit_rate_control": float((n_k * v0_k).sum() / n_k.sum()),
        "rho": ex["rho"].tolist(),
        "sigma": ex["sigma"].tolist(),
        "q_k": ex["q_k"].tolist(),
    }


def expected_balance(design: Design, par: Params, q: float, n_orig: float) -> dict:
    """Expected arm balance of x_act and x_test by population, at the release's size.

    Means and variances follow from the expected released cells and the features'
    construction (``sample_release``): x_act = a + 0.9 U and x_test = 2 code_k + 0.25 a
    + 0.2 U with U uniform on [0, 1). z is the expected mean difference (treated minus
    control) over its standard error at the expected arm sizes; it is the z a release
    would show without sampling noise. x_noise is balanced by construction.
    """
    rel = expected_release(design, par, q, n_orig)["release"]
    a = np.arange(LEVELS)[None, :]
    feats = {
        "x_act": (np.broadcast_to(a + 0.45, rel.shape[:2]), 0.81 / 12),
        "x_test": (2.0 * design.code[:, None] + 0.25 * a + 0.1, 0.04 / 12),
    }
    pops = {"all_rows": CELL_Y >= 0, "nonvisitors": CELL_Y == 0, "visitors": CELL_Y == 1}
    out: dict = {}
    for f, (mean_s, var_w) in feats.items():
        out[f] = {}
        for pop, ymask in pops.items():
            st = {}
            for arm in (1, 0):
                n_s = rel[..., (arm == CELL_T) & ymask].sum(axis=-1)
                n = n_s.sum()
                m = (n_s * mean_s).sum() / n
                v = (n_s * (var_w + mean_s**2)).sum() / n - m**2
                st[arm] = (n, m, v)
            (n1, m1, v1), (n0, m0, v0) = st[1], st[0]
            out[f][pop] = {
                "smd": float((m1 - m0) / np.sqrt((v1 + v0) / 2)),
                "z": float((m1 - m0) / np.sqrt(v1 / n1 + v0 / n0)),
            }
    return out


def n_orig_for_release(design: Design, par: Params, q: float, n_release: int) -> float:
    per_unit = expected_release(design, par, q, 1.0)["release"].sum()
    return n_release / per_unit


def _rebalance_pooled(counts: np.ndarray, rng: np.random.Generator) -> None:
    """Bring the whole release to 85% treated by dropping rows uniformly from one arm."""
    tr = counts[..., CELL_T == 1]
    co = counts[..., CELL_T == 0]
    n_t, n_c = tr.sum(), co.sum()
    if n_t > TARGET_SHARE / (1 - TARGET_SHARE) * n_c:
        keep = int(round(TARGET_SHARE / (1 - TARGET_SHARE) * n_c))
        kept = rng.multivariate_hypergeometric(tr.ravel(), keep, method="marginals")
        counts[..., CELL_T == 1] = kept.reshape(tr.shape)
    else:
        keep = int(round((1 - TARGET_SHARE) / TARGET_SHARE * n_t))
        kept = rng.multivariate_hypergeometric(co.ravel(), keep, method="marginals")
        counts[..., CELL_T == 0] = kept.reshape(co.shape)


@dataclass
class Release:
    k: np.ndarray  # test (int8)
    a: np.ndarray  # activity level (int8)
    t: np.ndarray
    d: np.ndarray
    y: np.ndarray
    x: np.ndarray | None  # (n, 3) float32 features, or None
    keys: np.ndarray  # uint64 random keys (folds, buckets)
    q_k: np.ndarray  # true sampling rate of each test
    counts: np.ndarray  # (K, L, 6) released cell counts


def sample_release(
    design: Design,
    par: Params,
    q: float,
    n_orig: float,
    rng: np.random.Generator,
    features: bool = True,
    rebalance: bool = True,
) -> Release:
    """Sample one release exactly at the cell level, then expand to rows."""
    probs = cell_probs(design, par)
    qk = q_tests(design, q)
    n_k = np.round(n_orig * design.w).astype(np.int64)
    counts = np.empty((design.K, LEVELS, 6), dtype=np.int64)
    for k in range(design.K):
        pk = probs[k].ravel()
        counts[k] = rng.multinomial(n_k[k], pk / pk.sum()).reshape(LEVELS, 6)
    y0 = CELL_Y == 0
    counts[..., y0] = rng.binomial(counts[..., y0], qk[:, None, None])
    if rebalance and design.rebalance == "pooled":
        _rebalance_pooled(counts, rng)
    for k in range(design.K if rebalance and design.rebalance == "test" else 0):
        tr = counts[k][:, CELL_T == 1]
        co = counts[k][:, CELL_T == 0]
        n_t, n_c = tr.sum(), co.sum()
        if n_t > TARGET_SHARE / (1 - TARGET_SHARE) * n_c:
            keep = int(round(TARGET_SHARE / (1 - TARGET_SHARE) * n_c))
            kept = rng.multivariate_hypergeometric(tr.ravel(), keep, method="marginals")
            counts[k][:, CELL_T == 1] = kept.reshape(tr.shape)
        else:
            keep = int(round((1 - TARGET_SHARE) / TARGET_SHARE * n_t))
            kept = rng.multivariate_hypergeometric(co.ravel(), keep, method="marginals")
            counts[k][:, CELL_T == 0] = kept.reshape(co.shape)
    code = np.repeat(np.arange(counts.size, dtype=np.int32), counts.ravel())
    code = code[rng.permutation(code.size)]
    cell = code % 6
    a = ((code // 6) % LEVELS).astype(np.int8)
    k = (code // (6 * LEVELS)).astype(np.int8)
    del code
    t, d, y = (
        CELL_T[cell].astype(np.int8),
        CELL_D[cell].astype(np.int8),
        CELL_Y[cell].astype(np.int8),
    )
    n = t.size
    x = None
    if features:
        x = np.empty((n, 3), dtype=np.float32)
        x[:, 0] = a + 0.9 * rng.random(n, dtype=np.float32)
        x[:, 1] = 2.0 * design.code[k] + 0.25 * a + 0.2 * rng.random(n, dtype=np.float32)
        x[:, 2] = rng.standard_normal(n, dtype=np.float32)
    keys = rng.integers(0, np.iinfo(np.uint64).max, size=n, dtype=np.uint64)
    return Release(k=k, a=a, t=t, d=d, y=y, x=x, keys=keys, q_k=qk, counts=counts)


def oracle_nuisances(rel: Release) -> dict[str, np.ndarray]:
    """Cell means on the true strata (test x activity), mapped back to rows."""
    s = rel.k.astype(np.int64) * LEVELS + rel.a
    n_s = int(s.max()) + 1
    t, y, d = rel.t.astype(bool), rel.y.astype(bool), rel.d.astype(bool)

    def cnt(m):
        return np.bincount(s[m], minlength=n_s).astype(np.float64)

    n_all, n_t = cnt(np.ones(t.size, bool)), cnt(t)
    with np.errstate(invalid="ignore", divide="ignore"):
        p_nv = cnt(t & ~y) / cnt(~y)
        mu1 = cnt(t & y) / n_t
        mu0 = cnt(~t & y) / cnt(~t)
        g = cnt(y) / n_all
        p_all = n_t / n_all
        a_hat = cnt(t & y & d) / cnt(t & y)
        e_minus = cnt(t & ~y & d) / cnt(t & ~y)
        e_obs = cnt(t & d) / n_t
    return {
        "p_nv": p_nv[s],
        "mu1": mu1[s],
        "mu0": mu0[s],
        "g": g[s],
        "p_all": p_all[s],
        "a_hat": a_hat[s],
        "e_minus": e_minus[s],
        "e_released": e_obs[s],
        "stratum": s,
    }
