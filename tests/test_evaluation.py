"""The evaluation engine (ceu.evaluation) against direct computations on small toys:
prefix sums, cut points, HT-design metrics against ceu.policy_eval, the non-visitor
weight r against duplicating rows, AIPW-p̂ terms, Fernández-Loría et al.'s estimator, and
the pre-registered decision rules: the ten H2 cells of A3, the H2 readings and the H1
robustness label of section 2."""

import math

import numpy as np
import pytest

from ceu import evaluation as E
from ceu import policy_eval as P
from ceu.effects import clip_p, downsampled_to_original

CLIP = (0.75, 0.95)
NUIS = ("m0", "m1", "p_all", "a_hat", "e_minus")


def toy(n: int = 3000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    t = (rng.random(n) < 0.85).astype(np.int8)
    mu0 = rng.uniform(0.02, 0.2, n)
    mu1 = np.clip(mu0 + rng.uniform(0.0, 0.1, n), 0.0, 0.99)
    y = (rng.random(n) < np.where(t == 1, mu1, mu0)).astype(np.int8)
    d = ((t == 1) & (rng.random(n) < np.where(y == 1, 0.5, 0.05))).astype(np.int8)
    p_nv = np.clip(0.85 + 0.08 * rng.standard_normal(n), 0.6, 0.99)  # some rows clipped
    out = {
        "t": t,
        "y": y,
        "d": d,
        "p_nv": p_nv,
        "p_nv_logit": np.clip(p_nv + 0.02 * rng.standard_normal(n), 0.5, 0.99),
        "mu0": mu0,
        "mu1": mu1,
        "e_hat": rng.uniform(0.005, 0.1, n),
        "m0": rng.uniform(0.02, 0.3, n),
        "m1": rng.uniform(0.03, 0.35, n),
        "p_all": rng.uniform(0.7, 0.95, n),
        "a_hat": rng.uniform(0.2, 0.8, n),
        "e_minus": rng.uniform(0.01, 0.1, n),
    }
    return out


def columns(a: dict, r_grid=(1, 5), aipw_r=(5,)) -> E.Columns:
    return E.build_columns(
        a["t"],
        a["y"],
        a["d"],
        a["p_nv"],
        a["p_nv_logit"],
        a["mu0"],
        a["mu1"],
        list(r_grid),
        CLIP,
        {k: a[k] for k in NUIS},
        aipw_r=tuple(aipw_r),
    )


def full(cols: E.Columns, name: str) -> np.ndarray:
    """A column on every row (zero outside its support)."""
    s = cols.support_of(name)
    out = np.zeros(cols.n)
    if s == "all":
        out[:] = cols.values[s][name]
    else:
        out[cols.rows[s]] = cols.values[s][name]
    return out


def test_prefix_sums_and_totals_match_brute_force():
    a = toy(800, seed=1)
    cols = columns(a)
    n = cols.n
    order = np.random.default_rng(2).permutation(n)
    groups = {"u": E.user_pct_cuts(n), "x": np.array([1, 7, 7, 400, n])}
    gcols = {
        "u": ["hy", "cnt", "vis", "ty", "cn", "gy_r1"],
        "x": ["hd_v", "hd_n", "hy_c5", "gy_r5", "gd_r5", "cn", "d_n"],
    }
    plan = E.make_plan("toy", order, groups, gcols, cols)
    wt = E.poisson_chunk(n, 6, seed=11, chunk=3)
    sums = E.prefix_sums(plan, cols, wt)
    for g, names in gcols.items():
        assert sums[g].shape == (6, groups[g].size, len(names))
        for j, c in enumerate(names):
            cum = np.cumsum(wt[order].astype(float) * full(cols, c)[order][:, None], axis=0)
            assert np.allclose(sums[g][:, :, j], cum[groups[g] - 1].T), (g, c)
    tot = E.totals(cols, wt)
    for c in ("hy", "hd_n", "cnt", "cn", "gy_r5"):
        assert np.allclose(tot[c], (wt.astype(float) * full(cols, c)[:, None]).sum(axis=0))


def test_segments_longer_than_a_block_are_summed_in_pieces(monkeypatch):
    monkeypatch.setattr(E, "MAX_BLOCK", 7)
    rng = np.random.default_rng(0)
    w = rng.poisson(1.0, (100, 3)).astype(np.uint8)
    v = rng.standard_normal((100, 2))
    bounds = np.array([0, 5, 5, 60, 100])
    out = E.segment_prefix(w, v, bounds)
    for i, z in enumerate(bounds):
        assert np.allclose(out[:, i], w[:z].T.astype(float) @ v[:z])


def test_cuts_user_percentages_weighted_users_and_fl_prefixes():
    n = 1_955_303
    assert np.array_equal(E.user_pct_cuts(n), [P.user_cut(n, p / 100) for p in range(1, 101)])
    assert E.fl_cuts(150)[0] == 1 and E.fl_cuts(150)[-1] == 150
    assert np.array_equal(
        E.fl_cuts(250), np.maximum((np.arange(1, 101) / 100 * 250).astype(int), 1)
    )
    rng = np.random.default_rng(4)
    rho = rng.choice([1, 5], 997)
    cum = np.cumsum(rho)
    for pct in (1, 2, 5, 10, 20, 50, 100):
        k = E.weighted_user_cut(cum, int(cum[-1]), pct)
        assert 100 * cum[k - 1] >= pct * cum[-1]
        assert k == 1 or 100 * cum[k - 2] < pct * cum[-1]
    ones = np.arange(1, 998)
    assert [E.weighted_user_cut(ones, 997, p) for p in (1, 10, 100)] == [10, 100, 997]
    with pytest.raises(ValueError):
        E.pct_of(0.105)


def test_cut_groups_match_their_definitions():
    a = toy(1000, seed=5)
    n = 1000
    order = np.random.default_rng(6).permutation(n)
    rho = {r: np.where(a["y"] == 1, 1, r) for r in (1, 5)}
    cost = {r: rho[r] * E.cost_model(a["mu1"], a["a_hat"], a["e_minus"], r) for r in (1, 5)}
    ufr, efr = [0.01, 0.1, 0.5], [0.02, 0.1, 0.5]
    g = E.policy_cut_groups(order, a["e_hat"], rho, cost, ufr, efr, [1, 5], with_fl=True)
    assert set(g) == {"u", "fl", "be", "ur1", "br1", "ur5", "br5"}
    cum_e = np.cumsum(a["e_hat"][order])
    assert list(g["be"]) == [P.exposure_prefix(cum_e, float(np.sum(a["e_hat"])), b) for b in efr]
    assert np.array_equal(g["ur1"], [P.user_cut(n, u) for u in ufr])
    for r in (1, 5):
        cum_c = np.cumsum(cost[r][order])
        for k, b in zip(g[f"br{r}"], efr, strict=True):
            assert cum_c[k - 1] >= b * cost[r].sum()
            assert k == 1 or cum_c[k - 2] < b * cost[r].sum()
    # e_1 is the exposure model m1 a_hat + (1 - m1) e_minus
    assert np.allclose(
        E.cost_model(a["mu1"], a["a_hat"], a["e_minus"], 1),
        a["mu1"] * a["a_hat"] + (1 - a["mu1"]) * a["e_minus"],
    )


def test_ht_metrics_equal_policy_eval_at_unit_weights():
    a = toy(2500, seed=7)
    n = 2500
    score = np.round(np.random.default_rng(8).random(n), 2)  # many ties
    tie_key = P.tie_break_key(n, 1729)
    ufr, efr = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5], [0.01, 0.02, 0.05, 0.1, 0.2, 0.5]
    hy, hd = P.ht_terms(a["t"], a["y"], a["d"], a["p_nv"], CLIP)
    ref = P.policy_metrics(score, tie_key, hy, hd, a["e_hat"], ufr, efr)

    cols = columns(a)
    order = P.policy_order(score, tie_key)
    rho = {1: np.ones(n, dtype=np.int64)}
    cost = {1: E.cost_model(a["mu1"], a["a_hat"], a["e_minus"], 1)}
    groups = E.policy_cut_groups(order, a["e_hat"], rho, cost, ufr, efr, [1])
    names = {"u": ["hy", "cnt", "vis"], "be": ["hy", "hd_v", "hd_n", "cnt", "vis"]}
    gcols = {g: names.get(g, ["hy"]) for g in groups}
    plan = E.make_plan("p", order, groups, gcols, cols)
    ones = np.ones((n, 1), dtype=np.uint8)
    sums = E.prefix_sums(plan, cols, ones)
    tot = E.totals(cols, ones)

    curve = E.value_per_user(sums["u"], names["u"], tot, "ht", 1)
    assert np.allclose(curve[0], ref["curve_value_per_1000_users"])
    assert np.isclose(E.qini(curve)[0], ref["qini"])
    assert np.isclose(E.population_value(tot, "ht", 1)[0], ref["v_all_per_1000_users"])
    for u in ufr:
        assert np.isclose(
            curve[0, E.pct_of(u) - 1], ref["per_user_budget"][f"{u:g}"]["value_per_1000_users"]
        )
    m = E.per_exposure(sums["be"], names["be"], tot, "ht", 1)
    for i, b in enumerate(efr):
        rb = ref["per_exposure_budget"][f"{b:g}"]
        assert groups["be"][i] == rb["k"]
        assert np.isclose(m["vpe"][0, i], rb["vpe_per_1000_exposures"])
        assert np.isclose(m["value_per_1000_users"][0, i], rb["value_per_1000_users"])
        assert np.isclose(m["realized_exposures"][0, i], rb["realized_exposures_ht"])
        assert np.isclose(m["share_of_users"][0, i], rb["share_of_users"])


def test_dim_within_the_set_by_hand():
    a = toy(1500, seed=9)
    cols = columns(a)
    n = 1500
    order = np.random.default_rng(10).permutation(n)
    ks = np.array([150, 700])
    names = ["cnt", "vis", "ty", "cn", "d_v", "d_n"]
    plan = E.make_plan("p", order, {"k": ks}, {"k": names}, cols)
    ones = np.ones((n, 1), dtype=np.uint8)
    sums, tot = E.prefix_sums(plan, cols, ones)["k"], E.totals(cols, ones)
    v = E.value_per_user(sums, names, tot, "dim", 1)
    m = E.per_exposure(sums, names, tot, "dim", 1)
    for i, k in enumerate(ks):
        s = order[:k]
        t, y, d = a["t"][s], a["y"][s], a["d"][s]
        gap = y[t == 1].mean() - y[t == 0].mean()
        assert np.isclose(v[0, i], 1000 * k / n * gap)
        assert np.isclose(m["vpe"][0, i], 1000 * gap / d[t == 1].mean())
        assert np.isclose(m["exposed_share_of_treated"][0, i], d[t == 1].mean())
    pop = E.population_value(tot, "dim", 1)[0]
    gap_all = a["y"][a["t"] == 1].mean() - a["y"][a["t"] == 0].mean()
    assert np.isclose(pop, 1000 * gap_all)


def test_aipw_terms_at_r1_by_hand_and_exposure_among_controls_is_refused():
    a = toy(500, seed=12)
    gy, gd = E.aipw_terms(a["t"], a["y"], a["d"], {k: a[k] for k in NUIS}, 1, CLIP)
    m0, m1, ph = a["m0"], a["m1"], clip_p(a["p_all"], CLIP)
    t, y, d = (a[k].astype(float) for k in ("t", "y", "d"))
    e1 = m1 * a["a_hat"] + (1 - m1) * a["e_minus"]
    assert np.allclose(gy, m1 - m0 + t * (y - m1) / ph - (1 - t) * (y - m0) / (1 - ph))
    assert np.allclose(gd, e1 + t * (d - e1) / ph)
    cols = columns(a)
    assert np.allclose(full(cols, "gy_r1"), gy) and np.allclose(full(cols, "gd_r1"), gd)
    bad = a["d"].copy()
    bad[np.flatnonzero(a["t"] == 0)[0]] = 1
    with pytest.raises(ValueError):
        E.build_columns(
            a["t"], a["y"], bad, a["p_nv"], a["p_nv_logit"], a["mu0"], a["mu1"], [1], CLIP
        )


def test_non_visitor_weight_r_equals_duplicating_non_visitors():
    """Weighting non-visitors by r gives the same HT-design, DiM and AIPW-p̂ numbers as
    repeating each non-visitor r times (with the AIPW nuisances of the repeated data)."""
    r = 3
    n = 1200
    a = toy(n, seed=13)
    order = np.random.default_rng(14).permutation(n)
    a = {k: v[order] for k, v in a.items()}  # policy order = row order
    cols = columns(a, r_grid=(1, r), aipw_r=(r,))
    rho = np.where(a["y"] == 1, 1, r)
    rep = np.repeat(np.arange(n), rho)
    ad = {k: v[rep] for k, v in a.items()}
    a1 = a["m1"] + r * (1 - a["m1"])
    a0 = a["m0"] + r * (1 - a["m0"])
    ad["m0"] = downsampled_to_original(a["m0"], r)[rep]
    ad["m1"] = downsampled_to_original(a["m1"], r)[rep]
    ad["p_all"] = (a["p_all"] * a1 / (a["p_all"] * a1 + (1 - a["p_all"]) * a0))[rep]
    cols_d = columns(ad, r_grid=(1,), aipw_r=())

    ks = np.array([1, 17, 500, n - 1, n])
    kd = np.cumsum(rho)[ks - 1]
    base = ["hy", "hd_v", "hd_n", "cnt", "vis", "ty", "cn", "d_v", "d_n"]
    names, names_d = base + [f"gy_r{r}", f"gd_r{r}"], base + ["gy_r1", "gd_r1"]
    one, one_d = np.ones((n, 1), np.uint8), np.ones((rep.size, 1), np.uint8)
    s = E.prefix_sums(E.make_plan("o", np.arange(n), {"k": ks}, {"k": names}, cols), cols, one)
    sd = E.prefix_sums(
        E.make_plan("d", np.arange(rep.size), {"k": kd}, {"k": names_d}, cols_d), cols_d, one_d
    )
    tot, tot_d = E.totals(cols, one), E.totals(cols_d, one_d)
    assert np.isclose(E.population_size(tot, r)[0], rep.size)
    for est in ("ht", "dim", "aipw"):
        assert np.allclose(
            E.value_per_user(s["k"], names, tot, est, r),
            E.value_per_user(sd["k"], names_d, tot_d, est, 1),
            equal_nan=True,
        ), est
        assert np.allclose(E.population_value(tot, est, r), E.population_value(tot_d, est, 1))
        m, md = (
            E.per_exposure(s["k"], names, tot, est, r),
            E.per_exposure(sd["k"], names_d, tot_d, est, 1),
        )
        for key in m:
            assert np.allclose(m[key], md[key], equal_nan=True), (est, key)


def test_fl_curve_matches_their_estimator():
    """Their uplift_curve: the first max(int(u n), 1) users, u (treated rate − control
    rate) with the control count floored at 1."""
    a = toy(1234, seed=15)
    n = 1234
    order = np.random.default_rng(16).permutation(n)
    cols = columns(a)
    names = ["cnt", "vis", "ty", "cn"]
    plan = E.make_plan("p", order, {"fl": E.fl_cuts(n)}, {"fl": names}, cols)
    ones = np.ones((n, 1), dtype=np.uint8)
    got = E.fl_curve(E.prefix_sums(plan, cols, ones)["fl"], names)[0]
    t, y = a["t"][order], a["y"][order]
    ref = []
    for f in np.arange(1, 101) / 100:
        k = max(int(f * n), 1)
        tt, yy = t[:k], y[:k]
        n1, n0 = tt.sum(), max((1 - tt).sum(), 1)
        ref.append(1000 * f * (yy[tt == 1].sum() / n1 - yy[tt == 0].sum() / n0))
    assert np.allclose(got, ref)


def test_crossing_point_is_linear_in_log_r():
    pts = {1: 2.0, 2: 1.0, 5: -1.0, 10: -2.0, 20: -3.0}
    assert math.isclose(E.crossing_point(pts), math.sqrt(10))
    assert E.crossing_point({1: 1.0, 5: 2.0, 20: 0.5}) is None


def _cell(lo, hi, point=None):
    return {"point": (lo + hi) / 2 if point is None else point, "ci95": [lo, hi]}


CELLS = [
    "ht_r1",
    "ht_r5",
    "ht_r20",
    "htc_r1",
    "htc_r5",
    "htc_r20",
    "aipw_r1",
    "aipw_r5",
    "aipw_r20",
    "dim_r1",
]


def test_h2_rule_readings_in_their_written_order():
    pos = {k: _cell(0.1, 0.5) for k in CELLS}
    d = E.h2_decision(pos, "ht_r1", {1: 0.3, 2: 0.3, 5: 0.3, 10: 0.3, 20: 0.3})
    assert d["reading"] == "robust" and d["robust"] and d["failing_cells"] == []

    null = {k: _cell(-0.2, 0.3) for k in CELLS}
    d = E.h2_decision(null, "ht_r1", {1: 0.05, 5: 0.02, 20: -0.01})
    assert d["reading"] == "null" and d["primary_ci95_upper"] == 0.3

    flip = dict(pos, ht_r20=_cell(-0.6, -0.1), htc_r20=_cell(-0.5, 0.1))
    d = E.h2_decision(flip, "ht_r1", {1: 0.3, 2: 0.2, 5: 0.1, 10: -0.1, 20: -0.35})
    assert d["reading"] == "depends_on_r"
    assert d["ht_r2a_sign_differs_between_r1_and_r20"]
    assert math.isclose(d["crossing_r"], math.exp(0.5 * (math.log(5) + math.log(10))))
    assert set(d["failing_cells"]) == {"ht_r20", "htc_r20"}

    weak = dict(pos, aipw_r5=_cell(-0.05, 0.4))
    d = E.h2_decision(weak, "ht_r1", {1: 0.3, 5: 0.2, 20: 0.1})
    assert d["reading"] == "not_robust" and d["failing_cells"] == ["aipw_r5"]
    assert d["crossing_r"] is None


def test_h2_cell_spec_is_the_list_of_amendment_1_a3():
    # A3: HT-design R2(a), HT-design R2(c) and AIPW-p̂ at r = 1, 5 and 20, and DiM at r = 1;
    # the r = 1 cells use the primary sets (planned with ê), the others the e_r sets.
    assert E.H2_CELLS == {
        "ht_r1": ("ht", "be", 1),
        "ht_r5": ("ht", "br5", 5),
        "ht_r20": ("ht", "br20", 20),
        "htc_r1": ("htc", "be", 1),
        "htc_r5": ("htc", "br5", 5),
        "htc_r20": ("htc", "br20", 20),
        "aipw_r1": ("aipw", "be", 1),
        "aipw_r5": ("aipw", "br5", 5),
        "aipw_r20": ("aipw", "br20", 20),
        "dim_r1": ("dim", "be", 1),
    }
    assert list(E.H2_CELLS) == CELLS  # the order the report prints
    for name, (est, group, r) in E.H2_CELLS.items():
        assert name == f"{est}_r{r}"
        assert group == ("be" if r == 1 else f"br{r}")
    assert [r for est, _, r in E.H2_CELLS.values() if est == "dim"] == [1]


def _readout(share, diff, stable=True):
    denom = _cell(1.0, 2.0) if stable else _cell(-0.5, 2.0)
    return E.h1_readout(share, denom, diff)


def test_h1_label_is_not_robust_when_the_shortfall_flips():
    # Every share is stable and lies above 0, but reach − ITT* lies below 0 under HT-design
    # and AIPW-p̂ and includes 0 under DiM: the shortfall flips, so the label must fail.
    readouts = {
        "ht": _readout(_cell(0.81, 0.87), _cell(-1.48, -0.98)),
        "dim": _readout(_cell(0.96, 1.06), _cell(-0.23, 0.29)),
        "aipw": _readout(_cell(0.83, 0.90), _cell(-0.90, -0.50)),
    }
    lab = E.h1_robustness(readouts)
    assert lab["label"] == "not robust"
    assert lab["compared"] == ["share", "paired_difference_reach_minus_itt"]
    assert lab["ci_sign_by_estimator"]["share"] == {"ht": 1, "dim": 1, "aipw": 1}
    assert lab["flips"] == [
        {
            "quantity": "paired_difference_reach_minus_itt",
            "estimator": "dim",
            "ci_sign": 0,
            "primary_ci_sign": -1,
        }
    ]
    # The first version compared the share alone and would have called this robust.
    assert len(set(lab["ci_sign_by_estimator"]["share"].values())) == 1


def test_h1_label_is_robust_when_both_conclusions_hold_everywhere():
    same = {e: _readout(_cell(0.9, 1.1), _cell(-0.1, 0.1)) for e in ("ht", "dim", "aipw")}
    assert E.h1_robustness(same)["label"] == "robust"
    short = {e: _readout(_cell(0.6, 0.8), _cell(-0.9, -0.2)) for e in ("ht", "dim", "aipw")}
    lab = E.h1_robustness(short)
    assert lab["label"] == "robust" and lab["flips"] == []
    # A share that loses significance under one estimator also fails the label.
    weak = dict(short, aipw=_readout(_cell(-0.1, 0.8), _cell(-0.9, -0.2)))
    lab = E.h1_robustness(weak)
    assert lab["label"] == "not robust" and lab["flips"][0]["quantity"] == "share"


def test_h1_label_compares_only_the_difference_when_a_ratio_is_unstable():
    readouts = {
        "ht": _readout(_cell(0.6, 0.8), _cell(-0.9, -0.2)),
        "dim": _readout(_cell(-3.0, 4.0), _cell(-0.8, -0.1), stable=False),
        "aipw": _readout(_cell(0.5, 0.9), _cell(-0.7, -0.3)),
    }
    lab = E.h1_robustness(readouts)
    assert lab["compared"] == ["paired_difference_reach_minus_itt"]
    assert lab["label"] == "robust"


def test_outside_clip_counts_both_ends():
    p = np.array([0.70, 0.75, 0.80, 0.95, 0.96, 0.99])
    assert E.outside_clip(p, CLIP) == 0.5
    assert E.outside_clip(np.array([]), CLIP) == 0.0


def test_h1_ratio_stability_and_smaller_share_quote():
    share_e, share_em = _cell(0.5, 0.9, 0.7), _cell(0.4, 0.8, 0.6)
    stable, unstable = _cell(1.0, 2.0), _cell(-0.5, 2.0)
    diff = _cell(-1.0, -0.2)
    r1 = E.h1_readout(share_e, stable, diff)
    r2 = E.h1_readout(share_em, stable, diff)
    assert r1["reported"] == "share"
    q = E.h1_quote({"P4": r1, "P4b": r2})
    assert q["quoted"] == "P4b" and q["point"] == 0.6
    r3 = E.h1_readout(share_e, unstable, diff)
    assert r3["reported"] == "paired_difference_reach_minus_itt"
    assert E.h1_quote({"P4": r3, "P4b": r2})["quoted"] is None


def test_poisson_chunks_are_reproducible_and_distinct():
    w1 = E.poisson_chunk(5000, 4, seed=20261215, chunk=0)
    assert w1.dtype == np.uint8 and w1.shape == (5000, 4)
    assert np.array_equal(w1, E.poisson_chunk(5000, 4, seed=20261215, chunk=0))
    assert not np.array_equal(w1, E.poisson_chunk(5000, 4, seed=20261215, chunk=1))
    assert abs(w1.mean() - 1.0) < 0.03


def test_summary_ignores_nonfinite_replicates():
    s = E.summary(1.0, np.array([0.0, 1.0, 2.0, np.inf, np.nan]))
    assert s["nonfinite_replicates"] == 2
    assert np.allclose(s["ci95"], np.percentile([0.0, 1.0, 2.0], [2.5, 97.5]))
    assert E.ci_sign([0.1, 0.2]) == 1 and E.ci_sign([-0.2, -0.1]) == -1
    assert E.ci_sign([-0.1, 0.1]) == 0
