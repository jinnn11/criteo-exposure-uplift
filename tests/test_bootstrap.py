"""The paired Poisson bootstrap of ceu.evaluation on simulated data with a known answer:
its standard errors against the delta method, the coverage of its 95% percentile
intervals, and the gain from pairing two policies on the same weight draw."""

import numpy as np

from ceu import evaluation as E

CLIP = (0.75, 0.95)


def simulate(n: int, rng) -> dict:
    """Randomized test with treated share 0.85, one-sided exposure, and a known lift:
    visit probability 0.05 + 0.1 x (controls) and 0.05 + 0.15 x (treated)."""
    x = rng.random(n)
    t = (rng.random(n) < 0.85).astype(np.int8)
    mu0 = 0.05 + 0.1 * x
    mu1 = mu0 + 0.05 * x
    y = (rng.random(n) < np.where(t == 1, mu1, mu0)).astype(np.int8)
    d = ((t == 1) & (rng.random(n) < np.where(y == 1, 0.6, 0.05))).astype(np.int8)
    p = np.full(n, 0.85)
    return {"x": x, "t": t, "y": y, "d": d, "p": p, "mu0": mu0, "mu1": mu1}


def cols_of(s: dict) -> E.Columns:
    return E.build_columns(s["t"], s["y"], s["d"], s["p"], s["p"], s["mu0"], s["mu1"], [1], CLIP)


def test_bootstrap_se_matches_the_delta_method():
    rng = np.random.default_rng(20261215)
    n = 20_000
    s = simulate(n, rng)
    cols = cols_of(s)
    order = np.argsort(-s["x"], kind="stable")
    k = 4_000
    names = ["hy", "hd_v", "hd_n", "cnt", "vis"]
    plan = E.make_plan("p", order, {"k": np.array([k])}, {"k": names}, cols)
    wt = E.poisson_chunk(n, 1_000, seed=1, chunk=0)
    sums, tot = E.prefix_sums(plan, cols, wt)["k"], E.totals(cols, wt)
    v = E.value_per_user(sums, names, tot, "ht", 1)[:, 0]
    vpe = E.per_exposure(sums, names, tot, "ht", 1)["vpe"][:, 0]

    hy = s["t"] * s["y"] / 0.85 - (1 - s["t"]) * s["y"] / 0.15
    hd = s["t"] * s["d"] / 0.85
    in_s = np.zeros(n)
    in_s[order[:k]] = 1.0
    a, b = hy * in_s, hd * in_s
    se_v = 1000 * np.sqrt(np.sum((a - a.mean()) ** 2)) / n  # ratio Σwa / Σw
    theta = a.sum() / b.sum()
    se_vpe = 1000 * np.sqrt(np.sum((a - theta * b) ** 2)) / b.sum()
    assert abs(np.std(v, ddof=1) / se_v - 1) < 0.10
    assert abs(np.std(vpe, ddof=1) / se_vpe - 1) < 0.10


def test_percentile_interval_coverage_is_near_95_percent():
    rng = np.random.default_rng(7)
    n, sims, reps = 4_000, 300, 200
    c = 0.8  # the set: users with x > c, fixed on each sample
    truth = 1000 * 0.05 * (1 - c**2) / 2  # 1000 E[(mu1 - mu0) 1{x > c}]
    names = ["hy", "cnt", "vis"]
    hits = 0
    for i in range(sims):
        s = simulate(n, rng)
        cols = cols_of(s)
        order = np.argsort(-s["x"], kind="stable")
        k = int((s["x"] > c).sum())
        plan = E.make_plan("p", order, {"k": np.array([k])}, {"k": names}, cols)
        wt = E.poisson_chunk(n, reps, seed=100, chunk=i)
        v = E.value_per_user(E.prefix_sums(plan, cols, wt)["k"], names, E.totals(cols, wt), "ht", 1)
        lo, hi = E.ci95(v[:, 0])
        hits += lo <= truth <= hi
    assert 0.90 <= hits / sims <= 0.99


def test_pairing_shrinks_the_se_of_a_difference_between_policies():
    rng = np.random.default_rng(3)
    n = 20_000
    s = simulate(n, rng)
    cols = cols_of(s)
    noisy = s["x"] + 0.05 * rng.standard_normal(n)
    names = ["hy", "cnt", "vis"]
    k = np.array([n // 5])
    plans = [
        E.make_plan(name, np.argsort(-score, kind="stable"), {"k": k}, {"k": names}, cols)
        for name, score in (("a", s["x"]), ("b", noisy))
    ]

    def values(plan, wt):
        return E.value_per_user(
            E.prefix_sums(plan, cols, wt)["k"], names, E.totals(cols, wt), "ht", 1
        )[:, 0]

    w1 = E.poisson_chunk(n, 400, seed=5, chunk=0)
    w2 = E.poisson_chunk(n, 400, seed=5, chunk=1)
    paired = values(plans[0], w1) - values(plans[1], w1)
    unpaired = values(plans[0], w1) - values(plans[1], w2)
    assert np.std(paired, ddof=1) < 0.5 * np.std(unpaired, ddof=1)
