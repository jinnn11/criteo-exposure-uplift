"""Learners P5-P11 and their pseudo-outcomes on simulated randomized tests with known
reach e(x), baseline mu0(x) and complier effect tau_c(x) (ceu.simulate)."""

import numpy as np
import pytest

from ceu import learners as L
from ceu.simulate import simulate_rct

# Small LightGBM settings so the suite stays fast; the pipeline uses configs/default.yaml.
BIN = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 15,
    "min_data_in_leaf": 100,
    "max_rounds": 400,
    "early_stopping_rounds": 20,
}
REG = {**BIN, "objective": "regression"}
THREADS = 2
NAMES = ["x0", "x1", "x2", "x3"]


def _sim(n, seed):
    # A stronger, heterogeneous effect than the defaults, so learners can rank users.
    return simulate_rct(n, seed, tau_intercept=0.25, tau_slope=0.08)


@pytest.fixture(scope="module")
def fitted():
    """Every ITT learner fit on one simulated training set, scored on a fresh test set."""
    from ceu.nuisance import fit_lgb

    tr, es, te = _sim(120_000, 1), _sim(40_000, 2), _sim(60_000, 3)
    xf, xe, xt = (s.x.astype(np.float32) for s in (tr, es, te))
    out = {"test": te}

    def arm(model_t):
        f, e = tr.t == model_t, es.t == model_t
        return fit_lgb(xf[f], tr.y[f], xe[e], es.y[e], BIN, THREADS, 7, NAMES)

    mu0, mu1 = arm(0), arm(1)
    out["P6"] = L.predict(mu1, xt) - L.predict(mu0, xt)
    s = L.fit_s_learner(xf, tr.t, tr.y, xe, es.t, es.y, BIN, THREADS, 7, NAMES)
    out["s_booster"], out["P5"] = s, L.s_learner_effect(s, xt)
    tau0, tau1 = L.fit_x_learner(
        xf, tr.t, tr.y, L.predict(mu0, xf), L.predict(mu1, xf),
        xe, es.t, es.y, L.predict(mu0, xe), L.predict(mu1, xe),
        REG, THREADS, 7, NAMES,
    )  # fmt: skip
    g = float(tr.t.mean())
    out["P7"] = L.x_combine(L.predict(tau0, xt), L.predict(tau1, xt), g)
    # DR-learner: 2-fold cross-fitted outcome models, the design propensity 0.85
    fold = L.two_folds(np.arange(tr.t.size, dtype=np.uint64), 11)
    m = {}
    for t_arm in (0, 1):
        oof, new, _, _ = L.crossfit_two_fold(
            xf, tr.y, fold, tr.t == t_arm, xe[es.t == t_arm], es.y[es.t == t_arm],
            BIN, THREADS, 7, x_new=xe, feature_names=NAMES,
        )  # fmt: skip
        m[t_arm] = (oof, new)
    p = 0.85
    gam_f = L.aipw_pseudo_outcome(tr.y, tr.t, m[0][0], m[1][0], p)
    gam_e = L.aipw_pseudo_outcome(es.y, es.t, m[0][1], m[1][1], p)
    dr = fit_lgb(xf, gam_f, xe, gam_e, REG, THREADS, 7, NAMES)
    out["P8"] = L.predict(dr, xt)
    return out


def _oracle_value(score, te, frac):
    """True incremental visits per user among the top frac of users by score."""
    k = int(np.ceil(frac * score.size))
    top = np.argsort(-score, kind="stable")[:k]
    return float((te.e * te.tau_c)[top].sum() / score.size)


@pytest.mark.parametrize("pid", ["P5", "P6", "P7", "P8"])
def test_itt_learners_rank_users_by_the_true_effect(fitted, pid):
    te = fitted["test"]
    itt = te.e * te.tau_c
    pred = fitted[pid]
    assert np.isfinite(pred).all()
    assert np.corrcoef(pred, itt)[0, 1] > 0.5
    assert abs(pred.mean() - itt.mean()) < 0.01
    # Targeting the top 20% recovers most of what the true ITT ranking gets, and far
    # more than random targeting (0.2 of the total).
    v, v_oracle, v_random = (
        _oracle_value(pred, te, 0.2),
        _oracle_value(itt, te, 0.2),
        0.2 * itt.mean(),
    )
    assert v > v_random + 0.5 * (v_oracle - v_random)


def test_s_learner_takes_t_as_its_last_input_and_differences_the_two_arms(fitted):
    s, te = fitted["s_booster"], fitted["test"]
    assert s.feature_name() == [*NAMES, "treatment"]
    x = te.x[:500].astype(np.float32)
    direct = L.predict(s, np.column_stack([x, np.ones(500, np.float32)])) - L.predict(
        s, np.column_stack([x, np.zeros(500, np.float32)])
    )
    assert np.allclose(L.s_learner_effect(s, x, chunk=128), direct)


def test_x_learner_imputes_effects_from_the_other_arms_model_and_weights_by_g():
    y = np.array([1, 0, 1, 0])
    t = np.array([1, 1, 0, 0])
    mu0 = np.array([0.2, 0.1, 0.3, 0.4])
    mu1 = np.array([0.5, 0.6, 0.7, 0.8])
    assert np.allclose(L.x_imputed_effects(y, t, mu0, mu1), [0.8, -0.1, -0.3, 0.8])
    assert np.allclose(
        L.x_combine(np.array([0.1]), np.array([0.3]), 0.85), [0.85 * 0.1 + 0.15 * 0.3]
    )


def _true_nuisances(s, p_treat=0.85):
    m0 = s.mu0
    m1 = s.mu0 + s.e * s.tau_c
    return m0, m1, np.full(s.t.size, p_treat)


def test_aipw_pseudo_outcome_is_doubly_robust_for_the_itt():
    s = simulate_rct(400_000, 5)
    itt = s.e * s.tau_c
    m0, m1, p = _true_nuisances(s)
    rng = np.random.default_rng(0)
    wrong_m0 = np.clip(m0 + rng.normal(0, 0.05, m0.size), 0, 1)
    wrong_m1 = np.clip(m1 * 1.5, 0, 1)
    for mm0, mm1, pp in ((m0, m1, p), (wrong_m0, wrong_m1, p), (m0, m1, np.full(p.size, 0.7))):
        gam = L.aipw_pseudo_outcome(s.y, s.t, mm0, mm1, pp)
        diff = gam - itt
        assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(diff.size)


def test_dr_wald_pseudo_outcome_has_conditional_mean_tau_c():
    s = simulate_rct(600_000, 6)
    m0, m1, p = _true_nuisances(s)
    floor = 1e-3
    assert (s.e > floor).all()
    gd = L.exposure_pseudo_outcome(s.d, s.t, s.e, p)
    gy = L.aipw_pseudo_outcome(s.y, s.t, m0, m1, p)
    # Right exposure model, a wrong preliminary effect (zero, and a scrambled one).
    for theta in (np.zeros(s.t.size), np.random.default_rng(1).permutation(s.tau_c)):
        psi = L.dr_wald_pseudo_outcome(gy, gd, theta, s.e, floor)
        bins = np.digitize(s.x[:, 1], np.quantile(s.x[:, 1], [0.2, 0.4, 0.6, 0.8]))
        for b in range(5):
            diff = (psi - s.tau_c)[bins == b]
            assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(diff.size)
    # Right preliminary effect, a wrong exposure model (the design propensity is right).
    e_wrong = np.clip(1.3 * s.e, floor, 1.0)
    psi = L.dr_wald_pseudo_outcome(
        gy, L.exposure_pseudo_outcome(s.d, s.t, e_wrong, p), s.tau_c, e_wrong, floor
    )
    diff = psi - s.tau_c
    assert abs(diff.mean()) < 4 * diff.std() / np.sqrt(diff.size)


def test_ratio_and_mixed_scores_bracket_the_two_budget_rules():
    itt = np.array([0.02, 0.01, 0.004, 0.0])
    e = np.array([0.5, 0.01, 0.1, 0.0])
    assert np.allclose(L.ratio_score(itt, e, 0.05), [0.04, 0.2, 0.04, 0.0])
    assert np.allclose(L.mixed_score(itt, e, 0.1), itt / (0.1 + e))
    with pytest.raises(ValueError):
        L.ratio_score(itt, e, 0.0)
    # lambda -> infinity ranks like ITT; lambda -> 0 ranks like the ratio with a tiny floor
    assert np.array_equal(np.argsort(-L.mixed_score(itt, e, 1e9)), np.argsort(-itt))
    assert np.array_equal(
        np.argsort(-L.mixed_score(itt[:3], e[:3], 1e-12)),
        np.argsort(-L.ratio_score(itt[:3], e[:3], 1e-12)),
    )
    # With the true ITT and reach, the ratio is exactly the complier effect
    s = simulate_rct(10_000, 8)
    assert np.allclose(L.ratio_score(s.e * s.tau_c, s.e, 1e-6), s.tau_c)


def test_threshold_and_floors():
    assert np.allclose(L.threshold_score(np.array([0.1, 0.5, 0.9])), [-0.4, 0.0, -0.4])
    e = np.linspace(0, 1, 1001)
    fl = L.floors_from_validation(e, [0.1, 1.0, 5.0])
    assert fl == pytest.approx({"f0.1": 0.001, "f1": 0.01, "f5": 0.05})


def test_two_folds_are_grouped_by_key_and_balanced():
    rng = np.random.default_rng(3)
    keys = rng.integers(0, 2**63, 100_000, dtype=np.uint64)
    keys = np.concatenate([keys, keys[:30_000]])
    fold = L.two_folds(keys, 20261211)
    assert np.array_equal(fold[:30_000], fold[100_000:])
    assert fold[:100_000].mean() == pytest.approx(0.5, abs=0.01)


def test_crossfit_predicts_each_fold_with_the_other_folds_model():
    rng = np.random.default_rng(4)
    n = 20_000
    fold = (rng.random(n) < 0.5).astype(np.int8)
    x = rng.normal(size=(n, 3)).astype(np.float32)
    label = 10.0 * fold + rng.normal(size=n)  # each fold's label sits at its own level
    x_es = rng.normal(size=(2_000, 3)).astype(np.float32)
    label_es = 5.0 + rng.normal(size=2_000)
    oof, new, models, info = L.crossfit_two_fold(
        x, label, fold, np.ones(n, bool), x_es, label_es, REG, THREADS, 1, x_new=x_es
    )
    # fold-0 rows are predicted by the model fit on fold 1 (labels near 10), and so on
    assert oof[fold == 0].mean() == pytest.approx(10.0, abs=0.5)
    assert oof[fold == 1].mean() == pytest.approx(0.0, abs=0.5)
    assert new.mean() == pytest.approx(5.0, abs=0.5)
    assert [r["fit_rows"] for r in info] == [int((fold == 1).sum()), int((fold == 0).sum())]


def test_select_best_takes_the_highest_and_breaks_exact_ties_by_order():
    assert L.select_best({"P5": 1.0, "P6": 3.0, "P7": 2.0}) == "P6"
    assert L.select_best({"P5": 2.0, "P6": 2.0}) == "P5"
    assert L.select_best({"P5": float("nan"), "P6": -1.0}) == "P6"
    with pytest.raises(ValueError):
        L.select_best({"P5": float("nan")})


def test_policy_registry_covers_the_preregistered_policies():
    ids = set(L.POLICY_COLUMNS)
    assert {"P0", "P1", "P2", "P3", "P4", "P4b", "P5", "P6", "P7", "P8", "P10"} <= ids
    assert {f"P9_f{p:g}" for p in (0.1, 1.0, 5.0)} <= ids
    assert {f"P11_l{lam:g}" for lam in (0.01, 0.03, 0.1)} <= ids
    assert set(L.POLICY_NAMES) == ids
    assert len(set(L.POLICY_COLUMNS.values())) == len(ids)
