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
