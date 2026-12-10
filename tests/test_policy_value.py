"""Policy-value metrics (ceu.policy_eval) on hand-computed toys: orders and ties, V(u),
the Qini, exposure-budget prefixes and value per paid exposure."""

import numpy as np
import pytest

from ceu import policy_eval as P


def test_ht_terms_by_hand_and_one_sided_noncompliance():
    t = np.array([1, 1, 0, 0])
    y = np.array([1, 0, 1, 0])
    d = np.array([1, 1, 0, 0])
    p = np.array([0.8, 0.8, 0.5, 0.99])  # the last is clipped to 0.95
    hy, hd = P.ht_terms(t, y, d, p, (0.75, 0.95))
    assert np.allclose(hy, [1 / 0.8, 0.0, -1 / (1 - 0.75), 0.0])  # 0.5 clipped to 0.75
    assert np.allclose(hd, [1 / 0.8, 1 / 0.8, 0.0, 0.0])
    with pytest.raises(ValueError):
        P.ht_terms(t, y, np.array([1, 1, 1, 0]), p, (0.75, 0.95))


def test_user_cut_is_exact_ceil():
    assert P.user_cut(1_955_303, 0.1) == 195_531
    assert P.user_cut(10, 0.5) == 5
    assert P.user_cut(3, 0.01) == 1
    with pytest.raises(ValueError):
        P.user_cut(10, 0.0)


def test_ties_are_broken_by_the_shared_key_for_every_policy():
    key = np.array([0.9, 0.1, 0.5, 0.3])
    a = np.array([1.0, 1.0, 1.0, 0.0])  # three-way tie
    b = np.array([2.0, 2.0, 2.0, 5.0])
    assert P.policy_order(a, key).tolist() == [1, 2, 0, 3]
    assert P.policy_order(b, key).tolist() == [3, 1, 2, 0]
    assert np.array_equal(P.tie_break_key(5, 1729), P.tie_break_key(5, 1729))
    with pytest.raises(ValueError):
        P.policy_order(np.array([1.0, np.nan, 0.0, 0.0]), key)


def test_value_curve_and_qini_match_a_hand_computed_toy():
    # Four users; the score order is 2, 0, 3, 1.
    score = np.array([0.3, 0.1, 0.9, 0.2])
    hy = np.array([2.0, -1.0, 4.0, 0.5])
    key = np.zeros(4)
    curve = P.value_curve(P.policy_order(score, key), hy)
    c = np.cumsum(hy[[2, 0, 3, 1]])  # 4, 6, 6.5, 5.5
    # ceil(u * 4): u <= 25% -> 1 user, <= 50% -> 2, <= 75% -> 3, else 4
    assert curve[0] == pytest.approx(250 * c[0])
    assert curve[24] == pytest.approx(250 * c[0]) and curve[25] == pytest.approx(250 * c[1])
    assert curve[74] == pytest.approx(250 * c[2]) and curve[99] == pytest.approx(250 * c[3])
    v1 = 250 * c[3]
    by_hand = (250 * 25 * c.sum() - v1 * sum(j / 100 for j in range(1, 101))) / 100
    assert P.qini(curve) == pytest.approx(by_hand)
    # A random-like order that ends where it starts has Qini zero when h is constant.
    flat = P.value_curve(np.arange(100), np.ones(100))
    assert P.qini(flat) == pytest.approx(0.0, abs=1e-12)


def test_exposure_prefix_is_the_shortest_prefix_reaching_the_budget():
    cum_e = np.cumsum([0.5, 0.25, 0.25])  # dyadic, so the sums are exact
    assert P.exposure_prefix(cum_e, 1.0, 0.5) == 1
    assert P.exposure_prefix(cum_e, 1.0, 0.51) == 2
    assert P.exposure_prefix(cum_e, 1.0, 0.75) == 2
    assert P.exposure_prefix(cum_e, 1.0, 1.0) == 3
    assert P.exposure_prefix(cum_e, 1.0 + 1e-12, 1.0) == 3  # never past the last user


def test_policy_metrics_vpe_by_hand():
    score = np.array([3.0, 2.0, 1.0, 0.0])
    key = np.zeros(4)
    hy = np.array([1.0, 0.5, -0.2, 0.1])
    hd = np.array([2.0, 1.0, 1.0, 0.0])
    e_hat = np.array([0.375, 0.25, 0.25, 0.125])  # dyadic: cumulative 0.375, 0.625, 0.875, 1
    m = P.policy_metrics(score, key, hy, hd, e_hat, [0.5], [0.5, 0.625])
    assert m["per_user_budget"]["0.5"]["value_per_1000_users"] == pytest.approx(1000 * 1.5 / 4)
    v1 = 1000 * 1.4 / 4
    assert m["per_user_budget"]["0.5"]["value_above_random"] == pytest.approx(
        1000 * 1.5 / 4 - 0.5 * v1
    )
    b5 = m["per_exposure_budget"]["0.5"]  # 0.375 < 0.5 <= 0.625: two users
    assert b5["k"] == 2
    assert b5["vpe_per_1000_exposures"] == pytest.approx(1000 * 1.5 / 3.0)
    assert b5["planned_exposures"] == pytest.approx(0.625)
    assert b5["realized_exposures_ht"] == pytest.approx(3.0)
    assert m["per_exposure_budget"]["0.625"]["k"] == 2  # reached exactly at two users
    assert m["v_all_per_1000_users"] == pytest.approx(v1)
