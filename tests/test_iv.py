"""S1 estimators on simulated experiments with one-sided noncompliance."""

import numpy as np
import pytest

from ceu import effects as E
from ceu.contract import cell_counts
from ceu.simulate import simulate_rct


def _cells(sim):
    c = np.zeros_like(sim.y)  # conversions unused here
    return E.cells_vector(cell_counts(sim.t, sim.d, sim.y, c))


def test_wald_recovers_the_true_cace():
    sim = simulate_rct(1_000_000, seed=11)
    n = _cells(sim)
    s = E.iv_stats(n)
    se = E.iv_delta_se(n)
    assert abs(s["wald"] - sim.cace) < 4 * se["wald"]
    assert abs(s["itt"] - sim.itt) < 4 * se["itt"]


def test_naive_gap_is_biased_when_exposure_follows_activity():
    sim = simulate_rct(1_000_000, seed=12, reach_on_activity=1.0)
    n = _cells(sim)
    s = E.iv_stats(n)
    se = E.iv_delta_se(n)
    # Exposed users are more active, so the naive gap overstates the effect.
    assert s["naive_exposed_vs_unexposed"] - sim.cace > 10 * se["naive_exposed_vs_unexposed"]
    assert s["naive_over_wald"] > 1.1


def test_naive_gap_is_unbiased_when_exposure_is_random():
    sim = simulate_rct(1_000_000, seed=13, reach_on_activity=0.0, tau_slope=0.0)
    n = _cells(sim)
    s = E.iv_stats(n)
    se = E.iv_delta_se(n)
    assert abs(s["naive_exposed_vs_unexposed"] - sim.cace) < 4 * se["naive_exposed_vs_unexposed"]


def test_delta_method_wald_ci_covers_the_truth():
    hits = 0
    reps = 200
    for r in range(reps):
        sim = simulate_rct(40_000, seed=1000 + r)
        n = _cells(sim)
        s, se = E.iv_stats(n), E.iv_delta_se(n)
        hits += abs(s["wald"] - sim.cace) < 1.96 * se["wald"]
    assert 0.90 <= hits / reps <= 0.99


def test_cell_poisson_bootstrap_se_matches_delta_se():
    sim = simulate_rct(300_000, seed=14)
    n = _cells(sim)
    boot = E.poisson_cell_bootstrap(n, reps=2000, seed=0)
    bs = E.iv_stats(boot)
    se = E.iv_delta_se(n)
    for k in ("itt", "wald", "naive_exposed_vs_unexposed"):
        assert np.std(bs[k], ddof=1) == pytest.approx(se[k], rel=0.1)


def test_reweighting_nonvisitors_changes_levels_not_the_naive_to_wald_ratio_much():
    sim = simulate_rct(500_000, seed=15)
    n = _cells(sim)
    s1 = E.iv_stats(n)
    s10 = E.iv_stats(E.reweight_nonvisitors(n, 10.0))
    assert s10["wald"] < s1["wald"]
    assert s10["exposure_rate_treated"] < s1["exposure_rate_treated"]
    assert s10["naive_over_wald"] == pytest.approx(s1["naive_over_wald"], rel=0.05)
    assert E.reweight_nonvisitors(n, 10.0)[[k.endswith("Y1C0") for k in E.CELL_KEYS]].sum() == (
        n[[k.endswith("Y1C0") for k in E.CELL_KEYS]].sum()
    )
