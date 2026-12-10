#!/usr/bin/env python
"""Robustness checks (PREREGISTRATION.md, section 8) on the evaluation set, the R9
simulation, and the one-table summary.

R2 is in results/r2.json (scripts/05_evaluate.py), R6 in scripts/06b_split_seeds.py and
R10 is S3 (results/replication_fl.json). Parts (``--part``):

- ``nuisances``: conversion outcome models for AIPW-p̂ on conversions (R7), 3-fold
  cross-fitted on the evaluation set in the same folds as the visit nuisances.
- ``sums --pass full|cluster|dedup``: weighted prefix sums along each policy's order
  (``ceu.evaluation``), point estimates and 500 bootstrap replicates, resumable by chunk.
  ``full``: R1 (extra estimators), R7 (conversions), R8 (mixed-cost budgets) and S4
  (deciles) with the first 500 replicates of the headline draw. ``cluster``: R3's cluster
  bootstrap (one Poisson weight per feature-vector group). ``dedup``: R3's population
  without any duplicated feature vector, with the headline draw's weights on its rows.
  ``demo``: HT-design, DiM, AIPW-p̂ and R2(c) sums at the demo's 200 budgets
  (scripts/09_export_demo.py).
- ``aggregate``: results/robustness/r1_estimators.json, r3_duplicates.json,
  r7_conversions.json, r8_lambda_sweep.json, s4_calibration.json.
- ``r9``: results/robustness/r9_policy_simulation.json (exact expected cell counts).
- ``summary``: results/robustness/r5_tau_learners.json and summary.json, which conclusions
  hold under every check.

Every part refuses to run unless its code is committed, and verifies the evaluation
inputs from their recorded hashes (scripts/05_evaluate.py, ``verify_inputs``).
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import hashlib
import importlib.util
import inspect
import json
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from ceu import audit as A
from ceu import evaluation as E
from ceu import learners as L
from ceu import robustness as RB
from ceu.config import RESULTS, ROOT, load_config, path, set_thread_caps
from ceu.data import FEATURES, features_f64_path, parquet_path
from ceu.io import read_json, write_json
from ceu.nuisance import crossfit_lgb
from ceu.policy_eval import exposure_prefix, policy_order
from ceu.provenance import require_committed
from ceu.splits import EVAL

OUT = RESULTS / "robustness"
CACHE = path("data/robust_cache")
CODE_PATHS = [
    "scripts/06_robustness.py",
    "scripts/05_evaluate.py",
    "src/ceu/robustness.py",
    "src/ceu/evaluation.py",
    "src/ceu/policy_eval.py",
    "src/ceu/effects.py",
    "src/ceu/nuisance.py",
    "src/ceu/audit.py",
    "src/ceu/learners.py",
    "src/ceu/pipeline_sim.py",
    "src/ceu/sim_run.py",
]
LIGHT = ["hy", "hd_v", "hd_n", "cnt", "vis", "ty", "cn", "d_v", "d_n", "gy_r1", "gd_r1"]
U_LIGHT = ["hy", "cnt", "vis", "ty", "cn", "gy_r1"]
H_EST = ("ht", "dim", "aipw")
R1_EST = ("ht", "dim", "aipw", "ht085", "aipw085", "ps")
CONV_EST = ("htc", "dimc", "aipwc")
EST_NAMES = {
    "ht": "HT-design (primary; p_nv clipped)",
    "dim": "difference in means within the set",
    "aipw": "AIPW-p̂ (3-fold evaluation nuisances, all-rows propensity)",
    "ht085": "HT with the constant propensity 0.85",
    "aipw085": "AIPW with p = 0.85 (same outcome and exposure nuisances as AIPW-p̂)",
    "ps": "post-stratification on f6 x f7 bins within each set",
    "htc": "HT-design, conversions",
    "dimc": "difference in means, conversions",
    "aipwc": "AIPW-p̂, conversions (conversion nuisances 3-fold cross-fitted)",
}


def _load_evaluate():
    spec = importlib.util.spec_from_file_location("evaluate05", ROOT / "scripts/05_evaluate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = _load_evaluate()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def start() -> dict:
    git = require_committed(CODE_PATHS)
    facts = EV.verify_inputs()
    return {**git, "inputs_verified": facts}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def eval_f64(columns: list[str]) -> dict[str, np.ndarray]:
    rows = np.load(path("data/splits/split.npy")) == EVAL
    table = pq.read_table(features_f64_path(), columns=columns)
    return {c: table.column(c).to_numpy()[rows] for c in columns}


def strata_f6_f7() -> tuple[np.ndarray, int, dict]:
    """f6 x f7 bins of A5.3 on the whole evaluation set (point masses in their own bin)."""
    f = eval_f64(["f6", "f7"])
    codes = {k: np.unique(A.quantile_bins(v), return_inverse=True)[1] for k, v in f.items()}
    cell = codes["f6"] * (int(codes["f7"].max()) + 1) + codes["f7"]
    _, cell = np.unique(cell, return_inverse=True)
    return cell, int(cell.max()) + 1, {k: int(v.max()) + 1 for k, v in codes.items()}


def conv_nuisances() -> dict[str, np.ndarray]:
    out = {}
    for name in ("m0c", "m1c"):
        f = CACHE / "nuisances" / f"oof_{name}.npy"
        if not f.exists():
            sys.exit(f"missing {f}; run --part nuisances first")
        out[name] = np.load(f)
    return out


def part_nuisances(cfg) -> None:
    prov = start()
    ec = cfg["evaluation"]
    d = EV.eval_rows(["row_id", "treatment", "conversion", "fv_key", *FEATURES])
    x = np.column_stack([d[f] for f in FEATURES])
    t, c, keys = d["treatment"], d["conversion"], d["fv_key"]
    spec = cfg["lightgbm"]["default"]
    (CACHE / "nuisances").mkdir(parents=True, exist_ok=True)
    out = {"models": {}}
    for name, pop in (("m0c", t == 0), ("m1c", t == 1)):
        oof, info = crossfit_lgb(
            x,
            np.asarray(c, dtype=np.float64),
            keys,
            pop,
            spec,
            ec["crossfit_folds"],
            ec["crossfit_inner_val_share"],
            ec["crossfit_salt"],
            cfg["threads"],
            cache_dir=CACHE / "nuisances",
            tag=name,
            log=log,
        )
        np.save(CACHE / "nuisances" / f"oof_{name}.npy", oof)
        lab = np.asarray(c[pop], dtype=np.float64)
        out["models"][name] = {
            "population_rows": int(pop.sum()),
            "label_rate": float(lab.mean()),
            "oof_auc": A.auc_delong(lab, oof[pop])["auc"],
            "folds": info,
        }
        log(f"{name}: AUC {out['models'][name]['oof_auc']:.4f}")
    out["provenance"] = prov
    write_json(out, CACHE / "nuisances" / "conversion_nuisances.json")


# ---------------------------------------------------------------------------
# Passes: row quantities, plans and weights
# ---------------------------------------------------------------------------
def mixed_cuts(order, e_hat, lam: float, fracs) -> np.ndarray:
    """Shortest prefixes whose planned cost Σ (λ + ê) reaches b of the total (R8)."""
    cost = lam + e_hat
    cum = np.cumsum(cost[order])
    total = float(cost.sum())
    return np.array([exposure_prefix(cum, total, b) for b in fracs])


def exposure_cuts(order, e_hat, fracs) -> np.ndarray:
    cum = np.cumsum(e_hat[order])
    return np.array([exposure_prefix(cum, float(e_hat.sum()), b) for b in fracs])


def full_columns(n_strata: int) -> tuple[list[str], list[str]]:
    ps = RB.ps_names(n_strata)
    u = ["hy", "hy085", "cnt", "vis", "ty", "cn", "gy_r1", "gy085", "hyc", "cv", "tc", "gyc"]
    be = [*LIGHT, "hy085", "hd085", "gy085", "gd085", "hyc", "cv", "tc", "gyc"]
    return u + ps, be + ps


def policy_ids(cfg) -> dict:
    sel = read_json(RESULTS / "selection.json")
    lams = [f"P11_{L.lambda_key(x)}" for x in cfg["lambda_grid"]]
    return {"itt": sel["itt"]["selected"], "tau": sel["tau"]["selected"], "mixed": lams}


def build_pass(cfg, which: str):
    """Columns, plans, weight function and facts of one pass."""
    b = cfg["budgets"]
    clip = tuple(cfg["propensity_clip"])
    pid = policy_ids(cfg)
    itt, tau = pid["itt"], pid["tau"]
    sc = EV.read_scores()
    d = EV.eval_rows(["row_id", "treatment", "exposure", "visit", "conversion", "fv_key"])
    if not np.array_equal(d["row_id"], sc["row_id"]):
        raise RuntimeError("scores and outcomes are not aligned")
    nuis = EV.load_nuisances()
    n_full = d["row_id"].size
    seed = int(cfg["evaluation"]["bootstrap_seed"])
    chunk = int(cfg["bootstrap"]["chunk_reps"])
    facts: dict = {"pass": which}
    keep = np.ones(n_full, dtype=bool)
    if which == "dedup":
        keys_all = pq.read_table(parquet_path(), columns=["fv_key"]).column("fv_key").to_numpy()
        _, inv, counts = np.unique(keys_all, return_inverse=True, return_counts=True)
        dup_file = counts[inv] > 1
        keep = ~dup_file[np.load(path("data/splits/split.npy")) == EVAL]
        y = d["visit"]
        facts["population"] = {
            "users_kept": int(keep.sum()),
            "share_of_users_kept": float(keep.mean()),
            "share_of_visitors_kept": float(keep[y == 1].mean()),
            "share_of_nonvisitors_kept": float(keep[y == 0].mean()),
            "share_of_exposed_kept": float(keep[d["exposure"] == 1].mean()),
        }
    if which == "demo":
        return build_demo(cfg, sc, d, nuis, pid, seed, chunk, facts)
    sub = {k: v[keep] for k, v in sc.items()}
    dd = {k: v[keep] for k, v in d.items()}
    nn = {k: v[keep] for k, v in nuis.items()}
    t, y, ex = dd["treatment"], dd["visit"], dd["exposure"]
    cols = E.build_columns(
        t, y, ex, sub["p_nv"], sub["p_nv_logit"], sub["mu0"], sub["mu1"], [], clip, nn
    )
    n = cols.n
    if which == "full":
        strata, n_strata, bins = strata_f6_f7()
        facts["poststrat_bins"] = {**bins, "cells": n_strata}
        cn = conv_nuisances()
        cn["p_all"] = nuis["p_all"]
        RB.add_extra_columns(
            cols, t, y, ex, sub["p_nv"], clip, nn, strata, n_strata, dd["conversion"], cn
        )
        u_cols, be_cols = full_columns(n_strata)
        facts["n_strata"] = n_strata
    else:
        u_cols, be_cols = U_LIGHT, LIGHT
    plans = {}
    tie = sub["tie_key"]
    upct = E.user_pct_cuts(n)
    pols = ["P4", "P4b", itt, tau] + (pid["mixed"] if which == "full" else [])
    for p in pols:
        order = policy_order(sub[L.POLICY_COLUMNS[p]], tie)
        groups = {"be": exposure_cuts(order, sub["e"], b["exposure_fractions"])}
        gcols = {"be": be_cols if p in ("P4", "P4b", itt, tau) else LIGHT}
        if p in ("P4", "P4b", itt):
            groups["u"], gcols["u"] = upct, u_cols
        if which == "full" and p in (itt, tau, *pid["mixed"]):
            for lam in cfg["lambda_grid"]:
                groups[f"bl{lam:g}"] = mixed_cuts(order, sub["e"], lam, b["exposure_fractions"])
                gcols[f"bl{lam:g}"] = LIGHT
            groups["uu"] = upct[[E.pct_of(u) - 1 for u in b["user_fractions"]]]
            gcols["uu"] = LIGHT
            if p in (itt, tau):
                groups["dec"], gcols["dec"] = upct[9::10], LIGHT
        plans[p] = E.make_plan(p, order, groups, gcols, cols)
    if which == "cluster":
        _, grp = np.unique(dd["fv_key"], return_inverse=True)
        n_groups = int(grp.max()) + 1
        cseed = int(cfg["robustness"]["r3_cluster_seed"])
        facts["feature_vector_groups"] = n_groups

        def weights(c):
            return RB.cluster_poisson_chunk(grp, n_groups, chunk, cseed, c)

    elif which == "dedup":

        def weights(c):
            return E.poisson_chunk(n_full, chunk, seed, c)[keep]

    else:

        def weights(c):
            return E.poisson_chunk(n_full, chunk, seed, c)

    facts["n_users"] = n
    facts["cuts"] = {
        p: {g: pl.cuts[pos].tolist() for g, pos in pl.groups.items()} for p, pl in plans.items()
    }
    facts["group_cols"] = {p: pl.group_cols for p, pl in plans.items()}
    return cols, plans, weights, facts


# The demo's curves (scripts/09_export_demo.py): 200 budgets, 0.25% to 50% in steps of 0.25%,
# for the non-visitor weights r of the demo's selector, three pricing modes, and the columns
# of four estimators: HT-design, DiM, AIPW-p̂ and HT-design R2(c), each at the group's r.
DEMO_GRID = np.round(np.arange(1, 201) * 0.0025, 6)  # 0.25%, 0.5%, ..., 50%
DEMO_R = (1, 5, 20)
DEMO_COLS = ["hy", "hd_v", "hd_n", "cnt", "vis"]
DEMO_POLICIES = ["P0", "P1", "P3", "P4", "P4b"]


def demo_columns(r: int) -> list[str]:
    """HT-design, DiM, AIPW-p̂ and R2(c) columns of a demo group at weight r."""
    rc = f"{r:g}"
    return [
        *DEMO_COLS,
        "ty",
        "cn",
        "d_v",
        "d_n",
        f"hy_c{rc}",
        f"hdc{rc}_v",
        f"hdc{rc}_n",
        f"gy_r{rc}",
        f"gd_r{rc}",
    ]


def frac_cuts(cum: np.ndarray, fracs) -> np.ndarray:
    """Shortest prefixes whose running total reaches each fraction of the total."""
    k = np.searchsorted(cum, np.asarray(fracs) * cum[-1], side="left") + 1
    return np.minimum(k, cum.size)


def build_demo(cfg, sc, d, nuis, pid, seed, chunk, facts):
    """Sums along each policy's order at the demo's budgets, for HT-design, DiM, AIPW-p̂
    (evaluation nuisances re-calibrated to r) and HT-design R2(c) at each r. Modes: 'u' (user
    budget: share of users, non-visitors weighted r), 'b' (exposure budget: planned with ê
    at r = 1 and with the R2 cost model e_r otherwise, as in the H2 rule) and 'm{λ}'
    (mixed cost: λ per user plus planned exposures)."""
    clip = tuple(cfg["propensity_clip"])
    t, y, ex = d["treatment"], d["visit"], d["exposure"]
    cols = E.build_columns(
        t, y, ex, sc["p_nv"], sc["p_nv"], sc["mu0"], sc["mu1"], DEMO_R, clip, nuis, DEMO_R
    )
    n = cols.n
    itt, tau = pid["itt"], pid["tau"]
    lams = [float(x) for x in cfg["lambda_grid"]]
    plans = {}
    for p in [*DEMO_POLICIES, itt, tau, *pid["mixed"]]:
        order = policy_order(sc[L.POLICY_COLUMNS[p]], sc["tie_key"])
        groups = {}
        for r in DEMO_R:
            rho = np.where(y[order] == 1, 1.0, float(r))
            plan_e = sc["e"] if r == 1 else E.cost_model(sc["mu1"], sc["a_hat"], sc["e_minus"], r)
            pe = plan_e[order]
            if p in (*DEMO_POLICIES, itt, tau):
                groups[f"u_r{r}"] = frac_cuts(np.cumsum(rho), DEMO_GRID)
                groups[f"b_r{r}"] = frac_cuts(np.cumsum(rho * pe), DEMO_GRID)
            for lam in lams:
                if p in ("P0", itt, tau, f"P11_{L.lambda_key(lam)}"):
                    groups[f"m{lam:g}_r{r}"] = frac_cuts(np.cumsum(rho * (lam + pe)), DEMO_GRID)
        gcols = {g: demo_columns(int(g.rsplit("_r", 1)[1])) for g in groups}
        plans[p] = E.make_plan(p, order, groups, gcols, cols)
    facts["n_users"] = n
    facts["grid"] = DEMO_GRID.tolist()
    facts["r"] = list(DEMO_R)
    facts["lambdas"] = lams
    facts["cuts"] = {
        p: {g: pl.cuts[pos].tolist() for g, pos in pl.groups.items()} for p, pl in plans.items()
    }
    facts["group_cols"] = {p: pl.group_cols for p, pl in plans.items()}
    n_full = n

    def weights(c):
        return E.poisson_chunk(n_full, chunk, seed, c)

    return cols, plans, weights, facts


SUMS_CODE = [
    eval_f64,
    strata_f6_f7,
    mixed_cuts,
    exposure_cuts,
    full_columns,
    policy_ids,
    build_pass,
    RB.add_extra_columns,
    RB.ps_names,
    RB.cluster_poisson_chunk,
    frac_cuts,
    demo_columns,
    build_demo,
    E.build_columns,
    E.cost_model,
    E.aipw_terms,
    E.make_plan,
    E.prefix_sums,
    E.segment_prefix,
    E.totals,
    E.poisson_chunk,
    E.user_pct_cuts,
    exposure_prefix,
    policy_order,
]


def fingerprint(cfg, which: str) -> dict:
    src = "".join(inspect.getsource(f) for f in SUMS_CODE)
    src += json.dumps([LIGHT, U_LIGHT, DEMO_GRID.tolist(), DEMO_R, DEMO_COLS, DEMO_POLICIES])
    return {
        "pass": which,
        "eval_scores_sha256": read_json(RESULTS / "manifest.json")["evaluation_scores"]["sha256"],
        "reps": int(cfg["robustness"]["reps"]),
        "chunk_reps": int(cfg["bootstrap"]["chunk_reps"]),
        "seed": int(cfg["evaluation"]["bootstrap_seed"]),
        "cluster_seed": int(cfg["robustness"]["r3_cluster_seed"]),
        "budgets": cfg["budgets"],
        "lambda_grid": cfg["lambda_grid"],
        "clip": cfg["propensity_clip"],
        "code_sha256": hashlib.sha256(src.encode()).hexdigest(),
    }


def part_sums(cfg, which: str) -> None:
    prov = start()
    fp = fingerprint(cfg, which)
    d = CACHE / which
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cols, plans, weights, facts = build_pass(cfg, which)
    log(f"{which}: {len(plans)} plans, {cols.n} users ({time.time() - t0:.0f} s)")
    pf = d / "point.npz"
    if not EV.chunk_ok(pf, fp):
        wt = np.ones((cols.n, 1))
        sums = {p: E.prefix_sums(pl, cols, wt) for p, pl in plans.items()}
        EV.save_sums(pf, sums, E.totals(cols, wt), fp)
    n_chunks = fp["reps"] // fp["chunk_reps"]
    for c in range(n_chunks):
        f = d / f"chunk_{c:03d}.npz"
        if EV.chunk_ok(f, fp):
            continue
        wt = weights(c)
        sums = {p: E.prefix_sums(pl, cols, wt) for p, pl in plans.items()}
        EV.save_sums(f, sums, E.totals(cols, wt), fp)
        log(f"{which}: chunk {c + 1}/{n_chunks} ({time.time() - t0:.0f} s)")
    write_json({"fingerprint": fp, "facts": facts, "provenance": prov}, d / "meta.json")
    log(f"{which}: done ({time.time() - t0:.0f} s)")


def load_pass(cfg, which: str) -> tuple[dict, dict, dict, dict, dict]:
    fp = fingerprint(cfg, which)
    d = CACHE / which
    n_chunks = fp["reps"] // fp["chunk_reps"]
    files = [d / "point.npz", *(d / f"chunk_{c:03d}.npz" for c in range(n_chunks))]
    bad = [f.name for f in files if not EV.chunk_ok(f, fp)]
    if bad:
        sys.exit(f"{which}: sums missing or computed with other settings: {bad[:4]}")
    with np.load(files[0]) as z:
        point = {k: z[k] for k in z.files if k != "meta"}
    parts: dict = {}
    for f in files[1:]:
        with np.load(f) as z:
            for k in z.files:
                if k != "meta":
                    parts.setdefault(k, []).append(z[k])
    boot = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    meta = read_json(d / "meta.json")
    gp, tp = EV.split_sums(point)
    gb, tb = EV.split_sums(boot)
    return gp, tp, gb, tb, meta


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def summ(point, draws) -> dict:
    return E.summary(float(np.asarray(point).reshape(-1)[0]), np.asarray(draws))


def h1_block(G, gcols, tot, ests, itt, n_strata) -> tuple[dict, dict]:
    """H1 readouts per estimator and reach model, and their CI signs."""
    out, signs = {}, {}
    for reach in ("P4", "P4b"):
        out[reach], signs[reach] = {}, {}
        for e in ests:
            ar = {}
            for k, (g, gt) in G.items():
                cr = RB.per_user(g[reach]["u"], gcols[reach]["u"], gt, e, n_strata)
                ci = RB.per_user(g[itt]["u"], gcols[itt]["u"], gt, e, n_strata)
                ar[k] = RB.h1_arrays(cr, ci)
            rd = RB.summarize_h1(ar["point"], ar["boot"])
            out[reach][e] = rd
            signs[reach][e] = {k: RB.conclusion_signs(v) for k, v in rd.items()}
    return out, signs


def h2_block(G, gcols, tot, ests, itt, tau, i10, n_strata) -> dict:
    out = {}
    for e in ests:
        v = {}
        for k, (g, _gt) in G.items():
            vi = RB.vpe(g[itt]["be"], gcols[itt]["be"], e, n_strata)[:, i10]
            vt = RB.vpe(g[tau]["be"], gcols[tau]["be"], e, n_strata)[:, i10]
            v[k] = {"g10": vt - vi, "vpe_itt": vi, "vpe_tau": vt}
        out[e] = {q: summ(v["point"][q], v["boot"][q]) for q in ("g10", "vpe_itt", "vpe_tau")}
        out[e]["g10_ci_sign"] = E.ci_sign(out[e]["g10"]["ci95"])
    return out


def pop_value(G, ests, n_strata) -> dict:
    out = {}
    for e in ests:
        v = {}
        for k, (_, gt) in G.items():
            arr, names = RB.tot_array(gt)
            v[k] = RB.per_user(arr, names, gt, e, n_strata)[:, 0]
        out[e] = summ(v["point"], v["boot"])
    return out


def agreement(signs: dict, primary: str) -> dict:
    return {
        reach: {k: {e: RB.matches_primary(s[primary][k], s[e][k]) for e in s} for k in s[primary]}
        for reach, s in signs.items()
    }


def set_composition(cfg, plans_cuts: dict, itt: str, tau: str) -> dict:
    """Arm and visit composition of the b = 10% sets of ITT* and τc*, and of all users
    (point values from the rows; no outcome enters a policy)."""
    clip = tuple(cfg["propensity_clip"])
    sc = EV.read_scores()
    d = EV.eval_rows(["treatment", "exposure", "visit"])
    t, y, dx = (d[k].astype(np.float64) for k in ("treatment", "visit", "exposure"))
    i10 = cfg["budgets"]["exposure_fractions"].index(cfg["budgets"]["primary_exposure_fraction"])
    out = {}
    for name, pid in (("itt_star", itt), ("tau_star", tau), ("all_users", None)):
        if pid is None:
            idx = np.arange(t.size)
        else:
            order = policy_order(sc[L.POLICY_COLUMNS[pid]], sc["tie_key"])
            idx = order[: plans_cuts[pid]["be"][i10]]
        out[name] = RB.set_composition_stats(
            t[idx], y[idx], dx[idx], sc["p_nv"][idx], sc["mu0"][idx], sc["mu1"][idx], clip
        )
    return out


def part_aggregate(cfg) -> None:
    prov = start()
    pid = policy_ids(cfg)
    itt, tau = pid["itt"], pid["tau"]
    b = cfg["budgets"]
    i10 = b["exposure_fractions"].index(b["primary_exposure_fraction"])
    reps = int(cfg["robustness"]["reps"])
    passes = {w: load_pass(cfg, w) for w in ("full", "cluster", "dedup")}
    OUT.mkdir(parents=True, exist_ok=True)
    head = read_json(RESULTS / "headline.json")
    common = {
        "replicates": reps,
        "itt_star": itt,
        "tau_star": tau,
        "evaluation_users": passes["full"][4]["facts"]["n_users"],
        "provenance": prov,
    }

    def gview(which):
        gp, tp, gb, tb, meta = passes[which]
        return {"point": (gp, tp), "boot": (gb, tb)}, meta["facts"]["group_cols"], meta

    # R1 and R7 (full pass)
    G, gc, meta = gview("full")
    J = meta["facts"]["n_strata"]
    h1, s1 = h1_block(G, gc, None, R1_EST, itt, J)
    h2 = h2_block(G, gc, None, R1_EST, itt, tau, i10, J)
    for e in R1_EST:
        h2[e]["same_ci_sign_as_ht"] = h2[e]["g10_ci_sign"] == h2["ht"]["g10_ci_sign"]
    check = {}
    for e in H_EST:
        hp = head["h1"]["by_estimator"][e]
        check[e] = max(
            abs(h1[r][e][k]["share"]["point"] - hp[hk][r]["share"]["point"])
            for r in ("P4", "P4b")
            for k, hk in (("R10", "R_10"), ("RQ", "R_Q"))
        )
    write_json(
        {
            "description": "R1: the H1 and H2 readouts under six estimators of policy value on "
            "the evaluation set. HT-design, DiM and AIPW-p̂ are the pre-registered three (their "
            "point estimates equal results/headline.json; intervals here use the first "
            f"{reps} replicates of the headline draw); HT with p = 0.85, AIPW with p = 0.85 and "
            "post-stratification on f6 x f7 bins are report-only. h1: P4 = ê, P4b = ê⁻; R10 = "
            "R(10%), RQ = R_Q, each with the ratio stability rule; h2: G(10%) and the two VPEs "
            "per 1,000 paid exposures at an exposure budget of 10% (sets planned with ê). "
            "set_composition: the arm and visit composition of the b = 10% sets (point values), "
            "with the set-level odds factor (1 - v1)/(1 - v0) and the per-user factor "
            "(1 - mu0)/(1 - mu1) that R2(c) applies at r = 1, averaged over the set's treated "
            "visitors, control visitors and non-visitors (ceu.robustness.set_composition_stats).",
            "estimators": {e: EST_NAMES[e] for e in R1_EST},
            **common,
            "poststrat_bins": meta["facts"]["poststrat_bins"],
            "h1": h1,
            "h1_ci_signs": s1,
            "h1_same_conclusions_as_ht": agreement(s1, "ht"),
            "h1_max_abs_share_difference_from_headline_point": check,
            "h2": h2,
            "population_value_per_1000_users": pop_value(G, R1_EST, J),
            "set_composition": set_composition(cfg, meta["facts"]["cuts"], itt, tau),
        },
        OUT / "r1_estimators.json",
    )
    h1c, s1c = h1_block(G, gc, None, CONV_EST, itt, J)
    h2c = h2_block(G, gc, None, CONV_EST, itt, tau, i10, J)
    write_json(
        {
            "description": "R7: conversion as the outcome. The policies are the ones trained "
            "for visits; incremental conversions per 1,000 users (h1) and per 1,000 paid "
            "exposures (h2, exposures as for visits). HT-design (htc), DiM (dimc) and AIPW-p̂ "
            "with conversion outcome models 3-fold cross-fitted on the evaluation set (aipwc).",
            "estimators": {e: EST_NAMES[e] for e in CONV_EST},
            **common,
            "conversion_nuisances": read_json(CACHE / "nuisances" / "conversion_nuisances.json")[
                "models"
            ],
            "h1": h1c,
            "h1_ci_signs": s1c,
            "h1_same_conclusions_as_htc": agreement(s1c, "htc"),
            "h2": h2c,
            "population_value_per_1000_users": pop_value(G, CONV_EST, J),
        },
        OUT / "r7_conversions.json",
    )

    # R8: mixed cost, lam per user plus one per paid exposure
    rankings = [itt, *pid["mixed"], tau]
    cost_models = {}
    for lam in cfg["lambda_grid"]:
        g = f"bl{lam:g}"
        cm = {}
        for p in rankings:
            cm[p] = {}
            for e in H_EST:
                v = {k: RB.vpe(gg[p][g], gc[p][g], e, 0, lam) for k, (gg, _) in G.items()}
                cm[p][e] = {
                    f"{bb:g}": summ(v["point"][:, j], v["boot"][:, j])
                    for j, bb in enumerate(b["exposure_fractions"])
                }
                d10 = {
                    k: v[k][:, i10] - RB.vpe(gg[itt][g], gc[itt][g], e, 0, lam)[:, i10]
                    for k, (gg, _) in G.items()
                }
                cm[p][e]["paired_minus_itt_star_at_primary"] = summ(d10["point"], d10["boot"])
        best = max(
            rankings, key=lambda p: cm[p]["ht"][f"{b['primary_exposure_fraction']:g}"]["point"]
        )
        cost_models[f"{lam:g}"] = {"by_ranking": cm, "best_ranking_ht_point": best}
    write_json(
        {
            "description": "R8 (report-only): the λ sweep under mixed pricing. A cost model λ "
            "charges λ per targeted user plus 1 per paid exposure (λ = c_user/c_exp, in "
            "exposures). For each λ of the grid, budgets are the shortest prefix of a ranking "
            "whose planned cost Σ (λ + ê) reaches b of the total over the evaluation set; the "
            "value is incremental visits per 1,000 units of realized cost (λ per user plus the "
            "estimator's paid exposures). Rankings: ITT*, the mixed rankings ITT̂*/(λ' + ê) "
            "(P11) and τc*. Not part of any pre-registered rule; no multiplicity adjustment.",
            **common,
            "rankings": rankings,
            "cost_models": cost_models,
        },
        OUT / "r8_lambda_sweep.json",
    )

    # S4: calibration by decile of τ̂c (and of ITT̂*, report-only)
    sc = EV.read_scores()
    s4 = {}
    for name, p in (("tau_star", tau), ("itt_star", itt)):
        order = policy_order(sc[L.POLICY_COLUMNS[p]], sc["tie_key"])
        cuts = np.asarray(meta["facts"]["cuts"][p]["dec"])
        score = sc[L.POLICY_COLUMNS[p]][order]
        bounds = np.concatenate([[0], cuts])
        mean_pred = [float(score[a:z].mean()) for a, z in zip(bounds[:-1], bounds[1:], strict=True)]
        dec = {}
        for e in H_EST:
            v = {}
            for k, (gg, _gt) in G.items():
                arr = RB.decile_differences(gg[p]["dec"])
                if name == "tau_star":
                    v[k] = RB.vpe(arr, gc[p]["dec"], e)
                else:
                    v[k] = (
                        1000.0
                        * RB.incremental(arr, gc[p]["dec"], e)
                        / E.col(arr, gc[p]["dec"], "cnt")
                    )
            dec[e] = [summ(v["point"][:, j], v["boot"][:, j]) for j in range(10)]
        s4[name] = {
            "users_per_decile": np.diff(bounds).tolist(),
            "mean_prediction_x1000": [1000 * m for m in mean_pred],
            "within_decile": dec,
        }
    s4["tau_star"]["unit"] = (
        "incremental visits per 1,000 paid exposures: prediction "
        "1000 ITT̂*/max(ê, f), observed 1000 Σh^Y/Σh^D within the decile "
        "(HT-design), the within-decile Wald estimate (DiM) and "
        "1000 ΣΓ^Y/ΣΓ^D (AIPW-p̂)"
    )
    s4["itt_star"]["unit"] = (
        "incremental visits per 1,000 users: prediction 1000 ITT̂*, "
        "observed per 1,000 users of the decile (report-only)"
    )
    write_json(
        {
            "description": "S4: calibration of τ̂c by decile of the τc* score (highest first), "
            "against the within-decile ratio of HT-design sums; DiM and AIPW-p̂ beside it. The "
            "same for ITT̂* (report-only).",
            **common,
            **s4,
        },
        OUT / "s4_calibration.json",
    )

    # R3: drop duplicated feature vectors; cluster bootstrap
    r3 = {}
    for which in ("dedup", "cluster"):
        Gw, gcw, metaw = gview(which)
        r3[which] = {
            "facts": {k: v for k, v in metaw["facts"].items() if k not in ("cuts", "group_cols")},
            "h1": h1_block(Gw, gcw, None, H_EST, itt, 0)[0],
            "h2": h2_block(Gw, gcw, None, H_EST, itt, tau, i10, 0),
            "population_value_per_1000_users": pop_value(Gw, H_EST, 0),
        }
    width = {}
    for e in H_EST:
        rows = {}
        for reach in ("P4", "P4b"):
            for k in ("R10", "RQ"):
                for q in ("share", "paired_difference_reach_minus_itt"):
                    a = r3["cluster"]["h1"][reach][e][k][q]["ci95"]
                    z = h1[reach][e][k][q]["ci95"]
                    rows[f"{reach}_{k}_{q}"] = (a[1] - a[0]) / (z[1] - z[0])
        a, z = r3["cluster"]["h2"][e]["g10"]["ci95"], h2[e]["g10"]["ci95"]
        rows["g10"] = (a[1] - a[0]) / (z[1] - z[0])
        width[e] = rows
    write_json(
        {
            "description": "R3. dedup: every user whose float64 feature vector occurs more than "
            "once in the file is dropped (both arms, never keep-first); budgets and cut points "
            "are recomputed on the remaining users; weights are the headline draw's on their "
            "rows (paired). Read as a change of population next to R2 (Amendment 1, A6): it "
            "removes far more non-visitors than visitors. cluster: the full evaluation set with "
            "one Poisson(1) weight per feature-vector group; ci_width_ratio compares its 95% "
            "interval widths with the row-level intervals of the same 500-replicate size (R1).",
            **common,
            "dedup": r3["dedup"],
            "cluster": r3["cluster"],
            "ci_width_ratio_cluster_over_row": width,
        },
        OUT / "r3_duplicates.json",
    )
    log("aggregate: wrote r1, r3, r7, r8, s4")


# ---------------------------------------------------------------------------
# R9: the pipeline simulation applied to policy comparisons
# ---------------------------------------------------------------------------
def part_r9(cfg) -> None:
    from ceu import sim_run as SR

    prov = {**require_committed(CODE_PATHS)}
    sim = _load_sim_helpers()
    n_release = read_json(RESULTS / "contract.json")["counts"]["rows"]
    targets = sim.targets_from_contract()
    z_target = sim.z_target_from_audit()
    clip = tuple(cfg["propensity_clip"])
    sim_cfg = read_json(RESULTS / "pipeline_sim.json")["design"]
    out = {}
    for variant in ("per_test", "unequal_arms"):
        cells = []
        for K in sim_cfg["K_grid"]:
            for q in sim_cfg["q_grid"]:
                design, par, _ = SR.cell_design(
                    variant,
                    K,
                    q,
                    targets,
                    z_target if variant == "unequal_arms" else None,
                    n_release,
                )
                cells.append(RB.r9_cell(design, par, q, n_release, clip))
        out[variant] = cells
    write_json(
        {
            "description": "R9: does each estimator rank two known policies as the truth "
            "does, on the calibrated release-pipeline simulation? Exact expected cell counts "
            "of one release per grid cell (no Monte Carlo noise, no fitted models: every "
            "estimator uses the true strata as its nuisances, the oracle versions of the "
            "Result 0 grid). Policies rank strata by true ITT(x), reach e(x) or incremental "
            "visits per exposure ITT(x)/e(x). h1: incremental visits at a 10% user budget, "
            "ITT ranking minus reach ranking. h2: incremental visits per 1,000 exposures at a "
            "10% exposure budget (planned with the released reach), per-exposure ranking minus "
            "ITT ranking; 'r1' as on the file, 'true_r' with non-visitors re-weighted (and "
            "R2(c) corrected) at each test's true rate. The truth evaluates the same sets in "
            "the original population of the released mix of tests. Estimators: ht = HT-design "
            "(true strata propensity among non-visitors), htc = HT-design R2(c) at r = 1 "
            "('r1') or at the true rate ('true_r'), dim = difference in means, adjusted = "
            "covariate adjustment with the true strata conditionals (what AIPW-p̂, Lin and "
            "post-stratification target).",
            "variants": {
                "per_test": "main grid: every test re-balanced to 85% treated",
                "unequal_arms": "second calibration: tests enter at unequal arm ratios, only "
                "the pooled release is re-balanced",
            },
            "release_rows": n_release,
            "cells": out,
            "provenance": prov,
        },
        OUT / "r9_policy_simulation.json",
    )
    log("r9: wrote results/robustness/r9_policy_simulation.json")


def _load_sim_helpers():
    spec = importlib.util.spec_from_file_location("sim02b", ROOT / "scripts/02b_pipeline_sim.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# summary: R5 from the headline bootstrap and the one-table summary
# ---------------------------------------------------------------------------
SIGN_WORD = {1: "above 0", 0: "includes 0", -1: "below 0"}
H1_ROWS = [  # (row id, policy, readout key in headline/R1, readout key in R3/R6/R7, label)
    ("h1_P4b_R10", "P4b", "R_10", "R10", "H1: reach ê⁻ vs ITT* at u = 10%"),
    ("h1_P4_R10", "P4", "R_10", "R10", "H1: reach ê vs ITT* at u = 10%"),
    ("h1_P4b_RQ", "P4b", "R_Q", "RQ", "H1: reach ê⁻ vs ITT*, whole curve (R_Q)"),
    ("h1_P4_RQ", "P4", "R_Q", "RQ", "H1: reach ê vs ITT*, whole curve (R_Q)"),
]
H1_Q = ("share", "paired_difference_reach_minus_itt")


def ci_sign(s: dict) -> int:
    lo, hi = s["ci95"]
    return 1 if lo > 0 else (-1 if hi < 0 else 0)


def h1_signs(readout: dict) -> dict:
    return {q: ci_sign(readout[q]) for q in H1_Q if q in readout}


def compare(primary: dict, other: dict | None) -> dict:
    """'holds' when every compared CI sign equals the primary's."""
    if other is None:
        return {"holds": None, "note": "not applicable"}
    diff = [q for q in other if other[q] != primary[q]]
    if not diff:
        only = "" if set(other) == set(primary) else " (share only)"
        return {"holds": True, "note": "holds" + only}
    words = {
        "share": "share",
        "paired_difference_reach_minus_itt": "reach minus ITT*",
        "g10": "G(10%)",
    }
    return {
        "holds": False,
        "note": "; ".join(
            f"{words[q]} CI {SIGN_WORD[other[q]]} (primary: {SIGN_WORD[primary[q]]})" for q in diff
        ),
    }


def part_summary(cfg) -> None:
    """R5 from the headline bootstrap, then the one-table summary of which conclusions hold."""
    prov = start()
    rob = RESULTS / "robustness"
    head = read_json(RESULTS / "headline.json")
    boot = read_json(RESULTS / "bootstrap_ci.json")
    r2 = read_json(RESULTS / "r2.json")
    r1 = read_json(rob / "r1_estimators.json")
    r3 = read_json(rob / "r3_duplicates.json")
    r7 = read_json(rob / "r7_conversions.json")
    r8 = read_json(rob / "r8_lambda_sweep.json")
    r9 = read_json(rob / "r9_policy_simulation.json")
    seeds = sorted(rob.glob("r6_split_seed*.json"))
    itt, tau = head["h2"]["itt_star"], head["h2"]["tau_star"]

    # R5: the other per-exposure learners against ITT* (headline bootstrap, 2,000 replicates)
    diffs = boot["paired_minus_itt_star"]["differences"]
    r5 = {
        "description": "R5. VPE at the 10% exposure budget of every per-exposure ranking (ratio "
        "with floors at the 0.1th, 1st and 5th percentiles of e on validation, and the DR-Wald "
        "learner), and its paired difference from ITT* (G(10%) for that ranking), from the "
        "2,000-replicate headline bootstrap (results/bootstrap_ci.json). EconML DRIV was not run "
        "(cut for time).",
        "itt_star": itt,
        "tau_star": tau,
        "replicates": boot["replicates"],
        "by_learner": {},
    }
    for p in ["P9_f0.1", "P9_f1", "P9_f5", "P10"]:
        pe = boot["policies"][p]["per_exposure_budget"]
        r5["by_learner"][p] = {
            "name": L.POLICY_NAMES[p],
            "vpe_10": {e: pe[e]["0.1"]["vpe"] for e in ("ht", "dim", "aipw") if e in pe},
            "g10_minus_itt_star": {e: diffs[p][e]["vpe_0.1"] for e in diffs[p]},
            "g10_ci_sign": {e: ci_sign(diffs[p][e]["vpe_0.1"]) for e in diffs[p]},
        }
    r5["provenance"] = prov
    write_json(r5, rob / "r5_tau_learners.json")

    # primary conclusions
    rbh = head["h1"]["robustness"]
    primary = {}
    for rid, p, hk, _k, _lab in H1_ROWS:
        cs = rbh[hk][p]["ci_sign_by_estimator"]
        primary[rid] = {q: cs[q]["ht"] for q in H1_Q}
    primary["h2_G10"] = {"g10": ci_sign(head["h2"]["primary"]["G"])}
    dec = r2["h2_decision"]

    cols: dict[str, dict] = {}
    names = {
        "dim": "DiM",
        "aipw": "AIPW-p̂",
        "ht085": "HT, p = 0.85",
        "aipw085": "AIPW, p = 0.85",
        "ps": "post-stratified (f6 x f7)",
    }
    for e, nm in names.items():
        c = {}
        for rid, p, _hk, k, _lab in H1_ROWS:
            c[rid] = compare(primary[rid], r1["h1_ci_signs"][p][e][k])
        c["h2_G10"] = compare(primary["h2_G10"], {"g10": r1["h2"][e]["g10_ci_sign"]})
        cols[f"R1 {nm}"] = c
    for r in ("5", "20"):
        c = {}
        rs = r2["by_r"][r]["R_reach_share_at_primary_user_budget"]["ht"]
        for rid, p, _hk, k, _lab in H1_ROWS:
            c[rid] = (
                compare(primary[rid], {"share": ci_sign(rs[p])})
                if k == "R10"
                else compare(primary[rid], None)
            )
        c["h2_G10"] = compare(primary["h2_G10"], {"g10": dec["cells_ci_sign"][f"ht_r{r}"]})
        cols[f"R2 HT-design, r = {r}"] = c
    c = {}
    for rid, p, _hk, k, _lab in H1_ROWS:
        if k != "R10":
            c[rid] = compare(primary[rid], None)
            continue
        res = [
            compare(
                primary[rid],
                {"share": ci_sign(r2["by_r"][r]["R_reach_share_at_primary_user_budget"]["htc"][p])},
            )
            for r in ("1", "5", "20")
        ]
        c[rid] = res[0] if all(x["holds"] for x in res) else next(x for x in res if not x["holds"])
    res = [
        compare(primary["h2_G10"], {"g10": dec["cells_ci_sign"][f"htc_r{r}"]}) for r in (1, 5, 20)
    ]
    c["h2_G10"] = res[0] if all(x["holds"] for x in res) else next(x for x in res if not x["holds"])
    cols["R2(c) corrected HT-design, r = 1, 5, 20"] = c
    res = [compare(primary["h2_G10"], {"g10": dec["cells_ci_sign"][f"aipw_r{r}"]}) for r in (5, 20)]
    cols["R2 AIPW-p̂, r = 5, 20"] = {
        **{rid: compare(primary[rid], None) for rid, *_ in H1_ROWS},
        "h2_G10": res[0]
        if all(x["holds"] for x in res)
        else next(x for x in res if not x["holds"]),
    }
    for ps, nm in (("dedup", "R3 duplicates dropped"), ("cluster", "R3 cluster bootstrap")):
        c = {}
        for rid, p, _hk, k, _lab in H1_ROWS:
            c[rid] = compare(primary[rid], h1_signs(r3[ps]["h1"][p]["ht"][k]))
        c["h2_G10"] = compare(primary["h2_G10"], {"g10": r3[ps]["h2"]["ht"]["g10_ci_sign"]})
        cols[nm] = c
    # The floors and DR-Wald are separate columns: when the floors select the same sets as
    # τc* at every exposure budget (results/validation.json → diagnostics), their check
    # cannot differ from the primary reading, and the label says so.
    r5_g = {
        p: compare(primary["h2_G10"], {"g10": r5["by_learner"][p]["g10_ci_sign"]["ht"]})
        for p in ("P9_f1", "P9_f5", "P10")
    }
    floors = [r5_g["P9_f1"], r5_g["P9_f5"]]
    same = read_json(RESULTS / "validation.json")["diagnostics"].get(
        "p9_floors_select_identical_sets_at_every_exposure_budget"
    )
    no_h1 = {rid: compare(primary[rid], None) for rid, *_ in H1_ROWS}
    cols["R5 floors 1% and 5%" + (" (identical sets)" if same else "")] = {
        **no_h1,
        "h2_G10": next((x for x in floors if not x["holds"]), floors[0]),
    }
    cols["R5 DR-Wald"] = {**no_h1, "h2_G10": r5_g["P10"]}
    for f in seeds:
        s = read_json(f)
        c = {}
        for rid, p, _hk, k, _lab in H1_ROWS:
            c[rid] = compare(primary[rid], h1_signs(s["estimates"]["ht"]["h1"][p][k]))
        c["h2_G10"] = compare(
            primary["h2_G10"], {"g10": ci_sign(s["estimates"]["ht"]["h2"]["g10"])}
        )
        cols[f"R6 split seed {s['seed_index']}"] = c
    c = {}
    for rid, p, _hk, k, _lab in H1_ROWS:
        c[rid] = compare(primary[rid], h1_signs(r7["h1"][p]["htc"][k]))
    c["h2_G10"] = compare(primary["h2_G10"], {"g10": r7["h2"]["htc"]["g10_ci_sign"]})
    cols["R7 conversions"] = c

    rows = []
    labels = {rid: lab for rid, _p, _hk, _k, lab in H1_ROWS}
    labels["h2_G10"] = "H2: G(10%) = VPE(τc*) − VPE(ITT*)"
    for rid in [*labels]:
        cells = {col: v[rid] for col, v in cols.items()}
        applicable = [x for x in cells.values() if x["holds"] is not None]
        prim = "; ".join(
            f"{'share' if q == 'share' else 'reach minus ITT*' if q.startswith('paired') else 'G(10%)'}"
            f" CI {SIGN_WORD[s]}"
            for q, s in primary[rid].items()
        )
        rows.append(
            {
                "id": rid,
                "conclusion": labels[rid],
                "primary_ht_design": prim,
                "cells": cells,
                "checks_applicable": len(applicable),
                "checks_holding": sum(bool(x["holds"]) for x in applicable),
                "holds_everywhere": all(x["holds"] for x in applicable),
            }
        )

    # R9: does each estimator get the sign of a known policy difference right?
    r9_counts: dict = {}
    for cells in r9["cells"].values():
        for cell in cells:
            t1 = np.sign(cell["h1"]["truth_diff_itt_minus_reach"])
            tg = np.sign(cell["h2"]["truth_g"])
            for e, val in cell["h1"]["estimated_diff_itt_minus_reach"].items():
                d = r9_counts.setdefault(e, {"h1": 0, "h2_r1": 0, "h2_true_r": 0, "cells": 0})
                d["cells"] += 1
                d["h1"] += int(np.sign(val) == t1)
                d["h2_r1"] += int(np.sign(cell["h2"]["r1"]["g"][e]) == tg)
                d["h2_true_r"] += int(np.sign(cell["h2"]["true_r"]["g"][e]) == tg)
    info = {
        "R4": "The reach rows use both reach models (ê from all treated users' exposure "
        "labels, ê⁻ from treated non-visitors only); ê⁻ is also the cost "
        "model inside R2.",
        "R8": {lam: cm["best_ranking_ht_point"] for lam, cm in r8["cost_models"].items()},
        "R8_note": "best ranking at the primary budget by HT-design point estimate, per lambda "
        "(results/robustness/r8_lambda_sweep.json); report-only.",
        "R9_correct_sign_counts": r9_counts,
        "R9_note": "exact expectations on the calibrated release simulation (both calibrations, "
        "K in {3, 8}, q in {0.02, 0.05, 0.1, 0.3, 1}); h1: sign of ITT ranking minus reach "
        "ranking at u = 10%; h2: sign of G at b = 10% with every non-visitor weighted 1 (r1) or "
        "weighted by the true 1/q (true_r).",
        "R10": "correctness anchor: the replication of Fernandez-Loria et al. (results/"
        "replication_fl.json, RESULTS.md S3); it does not re-estimate H1 or H2.",
    }
    out = {
        "description": "Which conclusions hold under every robustness check. A check holds when "
        "every 95% CI sign it reports (share and reach-minus-ITT* difference for H1; G(10%) for "
        "H2) equals the primary HT-design sign on the headline split. R2 reports only the share "
        "at u = 10% for H1. 'not applicable' marks checks that do not re-estimate that quantity.",
        "primary": primary,
        "columns": list(cols),
        "rows": rows,
        "info": info,
        "provenance": prov,
    }
    write_json(out, rob / "summary.json")
    (rob / "summary.md").write_text(summary_markdown(out))
    log("summary: wrote r5_tau_learners.json, summary.json and summary.md")


def summary_markdown(s: dict) -> str:
    short = {True: "holds", False: "differs", None: "n/a"}
    lines = [
        "| Conclusion (primary, HT-design) | " + " | ".join(s["columns"]) + " | Holds everywhere |",
        "|---" * (len(s["columns"]) + 2) + "|",
    ]
    for r in s["rows"]:
        cells = [short[r["cells"][c]["holds"]] for c in s["columns"]]
        lines.append(
            f"| {r['conclusion']} ({r['primary_ht_design']}) | "
            + " | ".join(cells)
            + f" | {'yes' if r['holds_everywhere'] else 'no'} ({r['checks_holding']} of "
            f"{r['checks_applicable']}) |"
        )
    lines.append("")
    lines.append("Where a check differs:")
    lines.append("")
    for r in s["rows"]:
        for c in s["columns"]:
            x = r["cells"][c]
            if x["holds"] is False:
                lines.append(f"- {r['conclusion']}, {c}: {x['note']}.")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--part", required=True, choices=["nuisances", "sums", "aggregate", "r9", "summary"]
    )
    ap.add_argument("--pass", dest="which", choices=["full", "cluster", "dedup", "demo"])
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    if args.part == "nuisances":
        part_nuisances(cfg)
    elif args.part == "sums":
        if not args.which:
            ap.error("--part sums needs --pass")
        part_sums(cfg, args.which)
    elif args.part == "aggregate":
        part_aggregate(cfg)
    elif args.part == "r9":
        part_r9(cfg)
    else:
        part_summary(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
