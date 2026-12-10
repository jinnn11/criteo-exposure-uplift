"""Robustness helpers (ceu.robustness) and the figures' text-overlap check on small toys."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ceu import robustness as RB  # noqa: E402
from ceu.plotting import text_overlaps  # noqa: E402


def test_cluster_weights_are_shared_within_a_group_and_reproducible():
    group = np.array([0, 0, 1, 2, 2, 2, 1])
    w = RB.cluster_poisson_chunk(group, 3, 200, 7, 0)
    assert w.shape == (7, 200)
    for g in range(3):
        rows = w[group == g]
        assert (rows == rows[0]).all()
    assert np.array_equal(w, RB.cluster_poisson_chunk(group, 3, 200, 7, 0))
    assert not np.array_equal(w, RB.cluster_poisson_chunk(group, 3, 200, 7, 1))
    assert abs(w.mean() - 1.0) < 0.15


def test_post_stratified_parts_match_a_hand_computation():
    # two strata; stratum 1 has no control user in the set and is dropped
    names = RB.ps_names(2)
    vals = {
        "psn1_0": 8,
        "psn1_1": 5,
        "psn0_0": 2,
        "psn0_1": 0,
        "psy1_0": 4,
        "psy1_1": 3,
        "psy0_0": 0.5,
        "psy0_1": 0,
        "psd1_0": 2,
        "psd1_1": 1,
    }
    arr = np.array([[[vals[c] for c in names]]], dtype=float)  # (B=1, sets=1, columns)
    out = RB.ps_parts(arr, names, 2)
    assert np.isclose(out["visits"][0, 0], 10 * (4 / 8 - 0.5 / 2))
    assert np.isclose(out["exposures"][0, 0], 10 * (2 / 8))
    assert np.isclose(out["dropped_users"][0, 0], 5)


def test_decile_differences_undo_prefix_sums():
    x = np.arange(1.0, 11.0)
    cum = np.cumsum(x)[None, :, None]  # (B, 10 cut points, columns)
    assert np.allclose(RB.decile_differences(cum), x[None, :, None])


def test_text_overlap_check_finds_overlaps_only():
    fig, ax = plt.subplots()
    ax.text(0.5, 0.5, "first label", transform=ax.transAxes)
    ax.text(0.52, 0.5, "second label", transform=ax.transAxes)
    assert any("first" in a or "first" in b for a, b in text_overlaps(fig))
    plt.close(fig)
    fig, ax = plt.subplots()
    ax.text(0.1, 0.9, "first label", transform=ax.transAxes)
    ax.text(0.1, 0.1, "second label", transform=ax.transAxes)
    assert text_overlaps(fig) == []
    plt.close(fig)


def test_set_composition_reports_the_set_and_the_visitor_weighted_factor():
    # four treated users (two visitors, one exposed) and two controls (one visitor)
    t = np.array([1, 1, 1, 1, 0, 0])
    y = np.array([1, 1, 0, 0, 1, 0])
    d = np.array([1, 0, 0, 0, 0, 0])
    p_nv = np.full(6, 0.8)
    mu0 = np.array([0.5, 0.2, 0.1, 0.1, 0.6, 0.1])
    mu1 = np.array([0.75, 0.6, 0.1, 0.1, 0.8, 0.1])
    s = RB.set_composition_stats(t, y, d, p_nv, mu0, mu1, (0.75, 0.95))
    assert s["users"] == 6
    assert np.isclose(s["treated_share"], 4 / 6)
    assert np.isclose(s["visit_rate_treated"], 0.5)
    assert np.isclose(s["visit_rate_control"], 0.5)
    assert np.isclose(s["visit_rate_odds_factor_1mv1_over_1mv0"], 1.0)
    assert np.isclose(s["exposure_rate_treated"], 0.25)
    # per-user factor (1 - mu0) / (1 - mu1): 2 and 2 for the treated visitors, 2 for the
    # control visitor, 1 for every non-visitor; the set-level factor above is 1
    assert np.isclose(s["r2c_r1_factor_mean_treated_visitors"], 2.0)
    assert np.isclose(s["r2c_r1_factor_mean_control_visitors"], 2.0)
    assert np.isclose(s["r2c_r1_factor_mean_nonvisitors"], 1.0)
    assert np.isclose(s["dim_itt_per_1000_users"], 0.0)
    ht = 1000 * (2 / 0.8 - 1 / 0.2) / 6
    assert np.isclose(s["ht_itt_per_1000_users"], ht)
    # R2(c) at r = 1: odds 4 x 2 = 8, propensity 8/9, clipped to 0.95 is not reached
    pc = 8 / 9
    assert np.isclose(s["ht_r2c_r1_itt_per_1000_users"], 1000 * (2 / pc - 1 / (1 - pc)) / 6)
