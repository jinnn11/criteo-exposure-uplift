"""Row-level effect estimators, the bucketed Poisson bootstrap and the F reading rules."""

import numpy as np
import pytest

from ceu import effects as E
from ceu import result0 as R
from ceu.simulate import simulate_rct


def _sums(comps_fn, n):
    return E.total_sums(E.bucket_sums(comps_fn, n, np.zeros(n, np.int64), 1))


def _rct(n, seed):
    sim = simulate_rct(n, seed=seed)
    mu0 = sim.mu0
    mu1 = mu0 + sim.e * sim.tau_c
    return sim, mu0, mu1


def test_adjusted_estimators_are_unbiased_under_clean_randomization():
    est = {k: [] for k in ("dim", "cupac", "lin", "aipw_085", "aipw_phat")}
    truth = []
    for r in range(40):
        sim, mu0, mu1 = _rct(40_000, 100 + r)
        g = 0.85 * mu1 + 0.15 * mu0
        inp = R.Inputs(
            y=sim.y,
            t=sim.t,
            x_lin=sim.x,
            mu0=mu0,
            mu1=mu1,
            g=g,
            p_all=np.full(sim.y.size, 0.85),
            p_nv={},
            strata=np.zeros(sim.y.size, np.int64),
            n_strata=1,
            clip=(0.01, 0.99),
        )
        res = R.estimates(_sums(R.make_comp_fn(inp), sim.y.size), list(est))
        for k in est:
            est[k].append(res[k]["itt"])
        truth.append(sim.itt)
    t = np.mean(truth)
    for k, v in est.items():
        v = np.asarray(v)
        assert abs(v.mean() - t) < 3 * v.std(ddof=1) / np.sqrt(v.size), k


def test_cupac_variance_falls_when_the_covariate_is_predictive():
    dim, cupac = [], []
    for r in range(60):
        sim = simulate_rct(20_000, seed=500 + r, base_intercept=-2.0, base_on_activity=2.5)
        g = sim.mu0 + 0.85 * sim.e * sim.tau_c
        s = _sums(
            lambda sl, sim=sim, g=g: (
                E.comp_dim(sim.y[sl], sim.t[sl])
                | E.comp_cupac(sim.y[sl], sim.t[sl], g[sl])
                | {"n": np.ones(sl.stop - sl.start)}
            ),
            sim.y.size,
        )
        dim.append(E.itt_rel(E.means_dim(s))["itt"])
        cupac.append(E.itt_rel(E.means_cupac(s))["itt"])
    assert np.std(cupac) < 0.9 * np.std(dim)


def test_lin_matches_statsmodels_hc1_and_the_sums_version():
    sm = pytest.importorskip("statsmodels.api")
    sim, *_ = _rct(20_000, 7)
    x = sim.x
    xc = x - x.mean(0)
    t = sim.t.astype(float)
    design = sm.add_constant(np.column_stack([t, xc, t[:, None] * xc]))
    fit = sm.OLS(sim.y.astype(float), design).fit(cov_type="HC1")
    ours = E.lin_hc1(sim.y, sim.t, x, chunk=7_000)
    assert ours["itt"] == pytest.approx(fit.params[1], rel=1e-9)
    assert ours["se_hc1"] == pytest.approx(fit.bse[1], rel=1e-9)
    s = _sums(lambda sl: E.comp_lin(sim.y[sl], sim.t[sl], x[sl], np.zeros(x.shape[1])), sim.y.size)
    m1, m0 = E.means_lin(s)
    assert m1 - m0 == pytest.approx(fit.params[1], rel=1e-9)


def test_poststrat_drops_strata_with_an_empty_arm():
    y = np.array([1, 0, 1, 0, 1, 1], dtype=float)
    t = np.array([1, 0, 1, 0, 1, 1])
    strata = np.array([0, 0, 1, 1, 2, 2])  # stratum 2 has no control row
    s = _sums(lambda sl: E.comp_poststrat(y[sl], t[sl], strata[sl], 3), y.size)
    m1, m0 = E.means_poststrat(s)
    assert m1 == pytest.approx(1.0) and m0 == pytest.approx(0.0)


def test_bucket_bootstrap_se_matches_the_analytic_se_of_the_difference_in_means():
    rng = np.random.default_rng(5)
    n = 400_000
    t = (rng.random(n) < 0.85).astype(np.int8)
    y = (rng.random(n) < np.where(t == 1, 0.05, 0.04)).astype(np.int8)
    bucket = rng.integers(0, 5_000, n)
    b = E.bucket_sums(lambda sl: E.comp_dim(y[sl], t[sl]), n, bucket, 5_000)
    boot = E.boot_sums(b, E.poisson_weights(1_000, 5_000, seed=1))
    itt = E.itt_rel(E.means_dim(boot))["itt"]
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    se = np.sqrt(p1 * (1 - p1) / (t == 1).sum() + p0 * (1 - p0) / (t == 0).sum())
    assert np.std(itt, ddof=1) == pytest.approx(se, rel=0.1)


def test_corrected_propensity_leaves_p_unchanged_without_an_effect():
    p = np.array([0.8, 0.85, 0.9])
    mu = np.array([0.1, 0.3, 0.02])
    assert np.allclose(E.corrected_propensity(p, mu, mu, 5.0, (0.0, 1.0)), p)
    # Non-visitors under-represent treated users where the ad works; the correction
    # multiplies the odds by (1 - mu0) / (1 - mu1) > 1, so the propensity rises.
    assert np.all(E.corrected_propensity(p, mu, mu * 1.5, 1.0, (0.0, 1.0)) > p)


@pytest.mark.parametrize(
    "f, ci, den, passed, f_null, expected",
    [
        (1.2, [1.05, 1.4], [0.001, 0.003], True, None, "entirely footprint"),
        (0.9, [0.6, 1.2], [0.001, 0.003], True, None, "mostly footprint"),
        (1.1, [0.7, 1.5], [0.001, 0.003], False, 1.6, "inconclusive"),
        (0.4, [0.2, 0.7], [0.001, 0.003], True, None, "both footprint and design-level imbalance"),
        (0.1, [-0.1, 0.3], [0.001, 0.003], True, None, "near 0%"),
        (0.5, [-0.2, 1.1], [0.001, 0.003], True, None, "inconclusive"),
        (0.5, [0.3, 0.7], [-0.001, 0.003], True, None, "not reported"),
        (1.3, [0.8, 1.6], [0.001, 0.003], False, 1.0, "mostly footprint (lower bound)"),
        (0.2, [0.1, 0.4], [0.001, 0.003], False, 1.0, "near 0% (upper bound)"),
        # The file's pre-registered quote: a negative share whose CI excludes 0 reads as near 0%
        (-0.26, [-0.34, -0.19], [0.001, 0.003], True, None, "near 0%"),
    ],
)
def test_reading_rules_for_f(f, ci, den, passed, f_null, expected):
    out = R.read_f(f, ci, den, passed, f_null)
    assert out["reading"].startswith(expected)
