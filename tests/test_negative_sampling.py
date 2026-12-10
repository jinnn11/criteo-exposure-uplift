"""Negative sampling of non-visitors plus per-test re-balancing: what each estimator targets.

The release pipeline of ``ceu.pipeline_sim`` is sampled exactly at the cell level, so
expected values can be checked exactly and sampled releases against them.
"""

from dataclasses import replace

import numpy as np
import pytest

from ceu import effects as E
from ceu import pipeline_sim as S
from ceu import result0 as R

TARGETS = {
    "visit_rate_treated": 0.04854,
    "visit_rate_control": 0.03820,
    "exposure_rate_treated": 0.03604,
    "visit_rate_exposed_treated": 0.4145,
}
NO_CLIP = (1e-12, 1 - 1e-12)


def _scenario(K=3, q=0.1, seed=7):
    d = S.make_design(K, seed)
    par, info = S.calibrate(d, q, TARGETS)
    return d, par, info


def _ht(rel, p) -> float:
    t, y = rel.t.astype(float), rel.y.astype(float)
    return (t * y / p).sum() / ((1 - t) * y / (1 - p)).sum() - 1


def _mc(values, target):
    v = np.asarray(values)
    return abs(v.mean() - target), v.std(ddof=1) / np.sqrt(v.size)


def _expected_strata(ex, q_k):
    """Released cell means per stratum from expected cells."""
    rel = ex["release"]
    mu1 = (rel[..., 0] + rel[..., 2]) / rel[..., :4].sum(-1)
    mu0 = rel[..., 4] / rel[..., 4:].sum(-1)
    nv_t = rel[..., 1] + rel[..., 3]
    p_nv = nv_t / (nv_t + rel[..., 5])
    a_hat = rel[..., 0] / (rel[..., 0] + rel[..., 2])
    e_minus = rel[..., 1] / (rel[..., 1] + rel[..., 3])
    r = (1 / q_k)[:, None]
    return rel, mu1, mu0, p_nv, a_hat, e_minus, r


def test_calibration_hits_the_released_marginals_and_rebalancing_is_exact():
    d, par, info = _scenario(K=8, q=0.05)
    assert info["max_abs_logit_residual"] < 1e-8
    for k, v in TARGETS.items():
        assert info["achieved"][k] == pytest.approx(v, rel=1e-8)
    rel = S.sample_release(
        d,
        par,
        0.05,
        S.n_orig_for_release(d, par, 0.05, 400_000),
        np.random.default_rng(0),
        features=False,
    )
    for k in range(d.K):
        m = rel.k == k
        assert abs(rel.t[m].sum() - 0.85 * m.sum()) <= 1.0  # exactly 85% treated, up to rounding


def test_without_sampling_dim_is_the_truth_and_adjustment_changes_nothing():
    d, par, _ = _scenario(q=1.0)
    tr = S.truth(d, par, 1.0, 1e6)
    assert tr["expected_dim_rel"] == pytest.approx(tr["rel_lift"], abs=1e-12)
    assert tr["expected_adjusted_oracle_rel"] == pytest.approx(tr["rel_lift"], abs=1e-12)


@pytest.mark.parametrize("q", [0.05, 0.3, 1.0])
def test_ht_design_target_and_the_exact_r2c_correction(q):
    d, par, _ = _scenario(q=q)
    ex = S.expected_release(d, par, q, 1e6)
    tr = S.truth(d, par, q, 1e6)
    rel, mu1, mu0, p_nv, _, _, r = _expected_strata(ex, ex["q_k"])
    # Plain HT-design (true strata propensity among non-visitors) reads the per-stratum
    # odds ratio: above the truth, and below it times the squared largest factor
    # (1 - v0) / (1 - v1) (once for each arm's weights).
    s = S.strata_probs(d, par)
    factor = ((1 - s["v0"]) / (1 - s["v1"])).max()
    target = tr["expected_ht_design_oracle_rel"]
    assert tr["rel_lift"] <= target <= (1 + tr["rel_lift"]) * factor**2 - 1
    # R2(c) at the true rate recovers the original lift exactly, tests weighted by
    # their re-balancing retention.
    pc = E.corrected_propensity(p_nv, mu0, mu1, r, NO_CLIP)
    s_t = ((rel[..., 0] + rel[..., 2]) / pc).sum()
    s_c = (rel[..., 4] / (1 - pc)).sum()
    assert s_t / s_c - 1 == pytest.approx(tr["rel_lift"], abs=1e-10)
    assert (s_t - s_c) / rel.sum() == pytest.approx(tr["itt_per_released_row"], abs=1e-12)


def test_odds_ratio_gap_for_a_homogeneous_population():
    # One stratum, 85% treated, visit rates 4% vs 5% and 2% vs 2.5%, every 10th non-visitor
    # kept in both arms. HT-design with the true non-visitor propensity reads the odds
    # ratio; the R2(c) correction at r = 1/q = 10 recovers the risk ratio.
    q, n_t, n_c = 0.1, 850_000, 150_000
    for v0, v1, gap in ((0.04, 0.05, 0.0132), (0.02, 0.025, 0.0064)):
        t = np.r_[np.ones(n_t), np.zeros(n_c)].astype(np.int8)
        y = np.r_[np.arange(n_t) < v1 * n_t, np.arange(n_c) < v0 * n_c].astype(np.int8)
        keep = (y == 1) | (np.arange(t.size) % 10 == 0)
        t, y = t[keep], y[keep]
        assert (y[t == 0] == 0).sum() == q * (1 - v0) * n_c  # exactly 1 in 10 kept
        p_nv = np.full(t.size, t[y == 0].mean())
        w = R.ht_weights(t, p_nv)
        ratio = (w * t * y).sum() / (w * (1 - t) * y).sum()
        assert ratio - v1 / v0 == pytest.approx(gap, abs=5e-5)
        mu1, mu0 = np.full(t.size, y[t == 1].mean()), np.full(t.size, y[t == 0].mean())
        w = R.ht_weights(t, E.corrected_propensity(p_nv, mu0, mu1, 1 / q, NO_CLIP))
        assert (w * t * y).sum() / (w * (1 - t) * y).sum() == pytest.approx(v1 / v0, rel=1e-9)


def test_sampled_ht_design_matches_its_analytic_target_and_the_correction_the_truth():
    d, par, _ = _scenario(q=0.1)
    n_orig = S.n_orig_for_release(d, par, 0.1, 300_000)
    tr = S.truth(d, par, 0.1, n_orig)
    rng = np.random.default_rng(1)
    plain, corrected = [], []
    for _ in range(25):
        rel = S.sample_release(d, par, 0.1, n_orig, rng, features=False)
        o = S.oracle_nuisances(rel)
        plain.append(_ht(rel, o["p_nv"]))
        pc = E.corrected_propensity(o["p_nv"], o["mu0"], o["mu1"], 1 / rel.q_k[rel.k], NO_CLIP)
        corrected.append(_ht(rel, pc))
    gap, se = _mc(plain, tr["expected_ht_design_oracle_rel"])
    assert gap < 3 * se
    gap, se = _mc(corrected, tr["rel_lift"])
    assert gap < 3 * se


def test_uniform_sampling_without_rebalancing_keeps_the_marginal_odds_ratio():
    d, par, _ = _scenario(q=0.1)
    d = replace(d, m=np.ones(d.K))  # the same keep rate in every test
    ex = S.expected_release(d, par, 0.1, 1e6, rebalance=False)
    c = ex["release"].reshape(-1, 6).sum(0)
    o = ex["orig"].reshape(-1, 6).sum(0)

    def marginal_or(c):
        return ((c[0] + c[2]) / (c[1] + c[3])) / (c[4] / c[5])

    assert marginal_or(c) == pytest.approx(marginal_or(o), rel=1e-12)
    rng = np.random.default_rng(2)
    n_orig = S.n_orig_for_release(d, par, 0.1, 300_000)
    vals = []
    for _ in range(25):
        rel = S.sample_release(d, par, 0.1, n_orig, rng, features=False, rebalance=False)
        t, y = rel.t.astype(bool), rel.y.astype(bool)
        vals.append((y[t].sum() / (~y[t]).sum()) / (y[~t].sum() / (~y[~t]).sum()))
    gap, se = _mc(vals, marginal_or(o))
    assert gap < 3 * se


def test_expected_balance_shows_the_footprint_only_under_outcome_sampling():
    # No outcome sampling, every test re-balanced to 85%: the pooled arms are balanced
    # on all rows exactly, and only the persuaded users missing from the treated
    # non-visitors leave a gap among non-visitors (negative for activity).
    d, par, _ = _scenario(K=8, q=1.0)
    eb = S.expected_balance(d, par, 1.0, S.n_orig_for_release(d, par, 1.0, 14_000_000))
    for f in ("x_act", "x_test"):
        assert eb[f]["all_rows"]["z"] == pytest.approx(0.0, abs=1e-6)
    assert eb["x_act"]["nonvisitors"]["z"] < -5
    # Heavy sampling: the treated arm looks more active on all rows (the footprint),
    # and the non-visitor gap is far smaller than the all-rows gap.
    d, par, _ = _scenario(K=8, q=0.05)
    eb = S.expected_balance(d, par, 0.05, S.n_orig_for_release(d, par, 0.05, 14_000_000))
    assert eb["x_act"]["all_rows"]["z"] > 20
    assert abs(eb["x_act"]["nonvisitors"]["z"]) < 0.25 * eb["x_act"]["all_rows"]["z"]


def test_expected_balance_matches_a_sampled_release():
    d, par, _ = _scenario(K=3, q=0.1)
    n_orig = S.n_orig_for_release(d, par, 0.1, 3_000_000)
    eb = S.expected_balance(d, par, 0.1, n_orig)
    rel = S.sample_release(d, par, 0.1, n_orig, np.random.default_rng(5))
    t = rel.t.astype(bool)
    pops = {"all_rows": np.ones(t.size, bool), "nonvisitors": rel.y == 0, "visitors": rel.y == 1}
    for j, f in enumerate(("x_act", "x_test")):
        x = rel.x[:, j].astype(np.float64)
        for pop, m in pops.items():
            z = R.weighted_balance(x[m], t[m], np.ones(m.sum()))["z"]
            assert abs(z - eb[f][pop]["z"]) < 4.5, (f, pop)  # z has unit sampling noise


def test_covariate_adjustment_is_biased_toward_zero_under_outcome_sampling():
    d, par, _ = _scenario(q=0.1)
    n_orig = S.n_orig_for_release(d, par, 0.1, 800_000)
    tr = S.truth(d, par, 0.1, n_orig)
    assert tr["expected_adjusted_oracle_rel"] < tr["expected_dim_rel"] < tr["rel_lift"]
    rng = np.random.default_rng(3)
    est = {k: [] for k in ("aipw_phat", "aipw_085", "cupac", "lin", "dim")}
    for _ in range(10):
        rel = S.sample_release(d, par, 0.1, n_orig, rng)
        o = S.oracle_nuisances(rel)
        inp = R.Inputs(
            y=rel.y,
            t=rel.t,
            x_lin=rel.x,
            mu0=o["mu0"],
            mu1=o["mu1"],
            g=o["g"],
            p_all=o["p_all"],
            p_nv={"oracle": o["p_nv"]},
            strata=o["stratum"],
            n_strata=int(o["stratum"].max()) + 1,
            clip=NO_CLIP,
        )
        sums = E.total_sums(
            E.bucket_sums(R.make_comp_fn(inp), rel.y.size, np.zeros(rel.y.size, np.int64), 1)
        )
        res = R.estimates(sums, list(est))
        for k in est:
            est[k].append(res[k]["rel"])
    for k in ("aipw_phat", "aipw_085", "cupac", "lin"):
        v = np.asarray(est[k])
        assert v.mean() < tr["rel_lift"] - 3 * v.std(ddof=1) / np.sqrt(v.size), k
        assert v.mean() < np.mean(est["dim"]), k


def test_r2_rescoring_recovers_the_original_visit_rates_and_reach():
    d, par, _ = _scenario(q=0.05)
    ex = S.expected_release(d, par, 0.05, 1e6)
    _, mu1, mu0, _, a_hat, e_minus, r = _expected_strata(ex, ex["q_k"])
    s = S.strata_probs(d, par)
    assert np.allclose(E.downsampled_to_original(mu1, r), s["v1"], rtol=1e-10)
    assert np.allclose(E.downsampled_to_original(mu0, r), s["v0"], rtol=1e-10)
    e_r = (mu1 * a_hat + r * (1 - mu1) * e_minus) / (mu1 + r * (1 - mu1))
    assert np.allclose(e_r, s["e"], rtol=1e-10)
    # On a sampled release, with cell means on the true strata.
    rel = S.sample_release(
        d,
        par,
        0.05,
        S.n_orig_for_release(d, par, 0.05, 2_000_000),
        np.random.default_rng(4),
        features=False,
    )
    o = S.oracle_nuisances(rel)
    rr = 1 / rel.q_k[rel.k]
    e_hat = (o["mu1"] * o["a_hat"] + rr * (1 - o["mu1"]) * o["e_minus"]) / (
        o["mu1"] + rr * (1 - o["mu1"])
    )
    true_e = s["e"][rel.k, rel.a]
    assert np.abs(e_hat - true_e).sum() / true_e.sum() < 0.05
    assert e_hat.mean() == pytest.approx(true_e.mean(), rel=0.02)


def _unequal(q=0.1, K=3, seed=7, z=31.7):
    return S.calibrate_unequal(S.make_design(K, seed), q, TARGETS, z, 13_979_592)


def test_unequal_arms_calibration_hits_the_marginals_and_the_z_target():
    d, par, info = _unequal()
    assert info["max_abs_logit_residual"] < 1e-6
    assert info["z_achieved_x_test_nonvisitors"] == pytest.approx(31.7, rel=1e-4)
    assert d.rebalance == "pooled"
    assert np.ptp(d.pi) > 0.005  # tests enter at different arm ratios
    ex = S.expected_release(d, par, 0.1, S.n_orig_for_release(d, par, 0.1, 13_979_592))
    marg = S.release_marginals(ex["release"])
    for k, v in TARGETS.items():
        assert marg[k] == pytest.approx(v, rel=1e-6), k


def test_pooled_rebalancing_sets_the_overall_share_but_not_each_test():
    d, par, _ = _unequal()
    n_orig = S.n_orig_for_release(d, par, 0.1, 300_000)
    rel = S.sample_release(d, par, 0.1, n_orig, np.random.default_rng(3), features=False)
    assert rel.t.mean() == pytest.approx(0.85, abs=1e-5)
    shares = [rel.t[rel.k == k].mean() for k in range(d.K)]
    assert max(shares) - min(shares) > 0.005


def test_unequal_arms_correction_at_the_true_rate_recovers_the_truth():
    d, par, _ = _unequal()
    n_orig = S.n_orig_for_release(d, par, 0.1, 300_000)
    tr = S.truth(d, par, 0.1, n_orig)
    rng = np.random.default_rng(5)
    plain, corrected = [], []
    for _ in range(25):
        rel = S.sample_release(d, par, 0.1, n_orig, rng, features=False)
        o = S.oracle_nuisances(rel)
        plain.append(_ht(rel, o["p_nv"]))
        pc = E.corrected_propensity(o["p_nv"], o["mu0"], o["mu1"], 1 / rel.q_k[rel.k], NO_CLIP)
        corrected.append(_ht(rel, pc))
    gap, se = _mc(plain, tr["expected_ht_design_oracle_rel"])
    assert gap < 3 * se
    gap, se = _mc(corrected, tr["rel_lift"])
    assert gap < 3 * se
