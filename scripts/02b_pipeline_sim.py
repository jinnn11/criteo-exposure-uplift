#!/usr/bin/env python
"""Result 0 pipeline simulation with a known truth (writes results/pipeline_sim.json).

Grid: q in {0.02, 0.05, 0.1, 0.3, 1} (median non-visitor keep rate; test-specific rates
around it, equal across arms) x K in {3, 8} pooled tests. Each cell is calibrated so the
expected release matches the released file's marginals (results/contract.json), then
releases with the real file's row count are sampled. On each release every Result 0
estimator is computed twice:
- with nuisances fitted as on the real file: the design propensity p_nv with the
  pre-registered LightGBM settings, 5-fold cross-fitted with early stopping on an inner
  10% split (PREREGISTRATION.md, Amendment 1, A1.8), and LightGBM outcome models and
  all-rows propensity with the default settings;
- with oracle nuisances: cell means on the true strata (test x activity).
Each replication is cached under data/sim_cache/ so the grid resumes after a stop.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import sys
import time
import zlib

import numpy as np
from scipy import stats

from ceu import pipeline_sim as S
from ceu import result0 as R
from ceu.audit import auc_delong, quantile_bins
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.effects import bucket_sums, total_sums
from ceu.io import read_json, update_json, write_json
from ceu.nuisance import crossfit_lgb

OUT = RESULTS / "pipeline_sim.json"
CACHE = path("data/sim_cache")
Q_GRID = [0.02, 0.05, 0.1, 0.3, 1.0]
K_GRID = [3, 8]
DESIGN_SEED = {3: 103, 8: 108}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def targets_from_contract() -> dict[str, float]:
    d = read_json(RESULTS / "contract.json")["derived_released_file"]
    return {
        "visit_rate_treated": d["visit_rate_treated_pct"] / 100,
        "visit_rate_control": d["visit_rate_control_pct"] / 100,
        "exposure_rate_treated": d["exposure_rate_treated_pct"] / 100,
        "visit_rate_exposed_treated": d["visit_rate_exposed_treated_pct"] / 100,
    }


def post_strata(x: np.ndarray) -> tuple[np.ndarray, int]:
    """x_test x x_act decile cells (the simulation's analogue of f6 x f7)."""
    codes = []
    for j in (1, 0):
        _, inv = np.unique(quantile_bins(x[:, j].astype(np.float64)), return_inverse=True)
        codes.append(inv)
    cell = codes[0] * (codes[1].max() + 1) + codes[1]
    _, cell = np.unique(cell, return_inverse=True)
    return cell, int(cell.max()) + 1


def evaluate(rel: S.Release, nuis: dict, p_nv: dict, strata, n_strata, clip, r_grid) -> dict:
    y, t = rel.y, rel.t
    inp = R.Inputs(
        y=y,
        t=t,
        x_lin=rel.x,
        mu0=nuis["mu0"],
        mu1=nuis["mu1"],
        g=nuis["g"],
        p_all=nuis["p_all"],
        p_nv=p_nv,
        strata=strata,
        n_strata=n_strata,
        clip=clip,
        r_grid=r_grid,
        r_rows=1.0 / rel.q_k[rel.k],
    )
    sums = total_sums(bucket_sums(R.make_comp_fn(inp), y.size, np.zeros(y.size, np.int64), 1))
    names = R.estimator_names(inp)
    est = R.estimates(sums, names)
    return {n: {"rel": float(v["rel"]), "itt": float(v["itt"])} for n, v in est.items()}


def balance_check(rel: S.Release, g: np.ndarray, p: np.ndarray, clip, max_z: float) -> dict:
    nv = rel.y == 0
    w = R.ht_weights(rel.t[nv], np.clip(p[nv], *clip))
    cols = {f: rel.x[nv, j] for j, f in enumerate(S.FEATURES)} | {"prognostic": g[nv]}
    z = {k: float(R.weighted_balance(v, rel.t[nv], w)["z"]) for k, v in cols.items()}
    return {
        "z": z,
        "max_abs_z": max(abs(v) for v in z.values()),
        "passed": all(abs(v) < max_z for v in z.values()),
    }


def footprint_slope(p_all, mu0, mu1) -> float:
    lx, gx = R.footprint_xy(p_all, mu0, mu1)
    return float(np.cov(gx, lx)[0, 1] / np.var(gx, ddof=1))


def run_rep(cfg, K: int, q: float, rep: int, n_release: int, targets, fit: bool) -> dict:
    design = S.make_design(K, DESIGN_SEED[K])
    par, calib = S.calibrate(design, q, targets)
    n_orig = S.n_orig_for_release(design, par, q, n_release)
    tr = S.truth(design, par, q, n_orig)
    seed = zlib.crc32(f"{K}-{q}-{rep}".encode()) + cfg["seed"]
    rng = np.random.default_rng(seed)
    t0 = time.time()
    rel = S.sample_release(design, par, q, n_orig, rng)
    clip = tuple(cfg["propensity_clip"])
    r_grid = [float(r) for r in cfg["r_headline"]]
    strata, n_strata = post_strata(rel.x)
    nv = rel.y == 0
    o = S.oracle_nuisances(rel)
    const = np.full(rel.y.size, rel.t[nv].mean())
    out = {
        "K": K,
        "q": q,
        "rep": rep,
        "seed": int(seed),
        "rows": int(rel.y.size),
        "released": {
            "treated_share": float(rel.t.mean()),
            "visit_rate_treated": float(rel.y[rel.t == 1].mean()),
            "visit_rate_control": float(rel.y[rel.t == 0].mean()),
            "exposure_rate_treated": float(rel.d[rel.t == 1].mean()),
        },
        "truth": tr,
        "calibration": {"params": par.__dict__, **calib},
        "oracle_auc": {
            "p_nv_among_nonvisitors": auc_delong(rel.t[nv], o["p_nv"][nv])["auc"],
            "p_all_all_rows": auc_delong(rel.t, o["p_all"])["auc"],
        },
    }
    nuis_sets = {"oracle": ({k: o[k] for k in ("mu0", "mu1", "g", "p_all")}, {"oracle": o["p_nv"]})}
    if fit:
        th, seed0 = cfg["threads"], cfg["seed"]
        lg = cfg["lightgbm"]
        cf = {
            "folds": 5,
            "inner_share": cfg["audit"]["crossfit_inner_val_share"],
            "seed": seed0,
            "threads": th,
        }
        quiet = lambda _m: None  # noqa: E731
        fits, info = {}, {}
        t1 = time.time()
        fits["p_nv"], info["p_nv"] = crossfit_lgb(
            rel.x, rel.t, rel.keys, nv, lg["propensity_nv"], **cf, log=quiet
        )
        fits["mu0"], info["mu0"] = crossfit_lgb(
            rel.x, rel.y, rel.keys, rel.t == 0, lg["default"], **cf, log=quiet
        )
        fits["mu1"], info["mu1"] = crossfit_lgb(
            rel.x, rel.y, rel.keys, rel.t == 1, lg["default"], **cf, log=quiet
        )
        fits["p_all"], info["p_all"] = crossfit_lgb(
            rel.x, rel.t, rel.keys, None, lg["default"], **cf, log=quiet
        )
        # Prognostic score from the fitted parts: P(Y|X) = p(X) mu1(X) + (1 - p(X)) mu0(X).
        fits["g"] = fits["p_all"] * fits["mu1"] + (1 - fits["p_all"]) * fits["mu0"]
        out["fit_seconds"] = time.time() - t1
        out["best_iterations"] = {k: [i["best_iteration"] for i in v] for k, v in info.items()}
        out["fitted_auc"] = {
            "p_nv_among_nonvisitors": auc_delong(rel.t[nv], fits["p_nv"][nv])["auc"],
            "corr_p_nv_with_oracle": float(np.corrcoef(fits["p_nv"], o["p_nv"])[0, 1]),
        }
        nuis_sets["fitted"] = (
            {k: fits[k] for k in ("mu0", "mu1", "g", "p_all")},
            {"lgb": fits["p_nv"]},
        )
    for name, (nuis, pnv) in nuis_sets.items():
        est = evaluate(rel, nuis, pnv | {"const": const}, strata, n_strata, clip, r_grid)
        model = next(iter(pnv))
        dim, adj = est["dim"]["itt"], est[R.ADJUSTED]["itt"]
        f = {
            v: (est[v]["itt"] - adj) / (dim - adj)
            for v in [f"ht_{model}", *[f"ht_{model}_r{r:g}" for r in r_grid], f"ht_{model}_trueq"]
            + ["ht_const", *[f"ht_const_r{r:g}" for r in r_grid]]
        }
        f["true"] = (tr["itt_per_released_row"] - adj) / (dim - adj)
        out[name] = {
            "estimates": est,
            "F": f,
            "balance": {
                model: balance_check(
                    rel, nuis["g"], pnv[model], clip, cfg["audit"]["weighted_balance_max_abs_z"]
                ),
                "const": balance_check(
                    rel, nuis["g"], const, clip, cfg["audit"]["weighted_balance_max_abs_z"]
                ),
            },
            "footprint_slope": footprint_slope(nuis["p_all"], nuis["mu0"], nuis["mu1"]),
            "p_nv_clip_rate": float(((pnv[model] < clip[0]) | (pnv[model] > clip[1])).mean()),
        }
    out["seconds"] = time.time() - t0
    return out


def mc_summary(values: list[float], truth: float) -> dict:
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    bias = 100 * (v - truth)
    m = float(bias.mean())
    h = float(stats.t.ppf(0.975, n - 1) * bias.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "mean_rel_pct": float(100 * v.mean()),
        "bias_pts": m,
        "bias_ci95_pts": [m - h, m + h],
        "reps": n,
    }


def aggregate(cfg, reps: dict, n_release: int) -> dict:
    cells = []
    for (K, q), rs in sorted(reps.items()):
        truth = rs[0]["truth"]["rel_lift"]
        design = S.make_design(K, DESIGN_SEED[K])
        par = S.Params(**rs[0]["calibration"]["params"])
        n_orig = S.n_orig_for_release(design, par, q, n_release)
        # Unweighted non-visitor balance: the balance check with a constant propensity.
        nv_z = [r.get("fitted", r["oracle"])["balance"]["const"]["z"] for r in rs]
        cell = {
            "K": K,
            "q": q,
            "reps": len(rs),
            "truth_rel_lift_pct": 100 * truth,
            "truth": rs[0]["truth"],
            "calibration": rs[0]["calibration"],
            "qualitative_pattern": {
                "expected": S.expected_balance(design, par, q, n_orig),
                "nonvisitor_z_mean": {f: float(np.mean([z[f] for z in nv_z])) for f in nv_z[0]},
            },
            "oracle_auc_mean": {
                k: float(np.mean([r["oracle_auc"][k] for r in rs])) for k in rs[0]["oracle_auc"]
            },
        }
        for name in ("fitted", "oracle"):
            if name not in rs[0]:
                continue
            est_names = rs[0][name]["estimates"].keys()
            cell[name] = {
                "bias_vs_truth": {
                    e: mc_summary([r[name]["estimates"][e]["rel"] for r in rs], truth)
                    for e in est_names
                },
                "F": {
                    v: {
                        "mean": float(np.mean([r[name]["F"][v] for r in rs])),
                        "per_rep": [r[name]["F"][v] for r in rs],
                    }
                    for v in rs[0][name]["F"]
                },
                "balance_pass_rate": {
                    m: float(np.mean([r[name]["balance"][m]["passed"] for r in rs]))
                    for m in rs[0][name]["balance"]
                },
                "balance_max_abs_z_mean": {
                    m: float(np.mean([r[name]["balance"][m]["max_abs_z"] for r in rs]))
                    for m in rs[0][name]["balance"]
                },
                "footprint_slope_mean": float(np.mean([r[name]["footprint_slope"] for r in rs])),
                "footprint_slope_per_rep": [r[name]["footprint_slope"] for r in rs],
            }
        if "fitted_auc" in rs[0]:
            cell["fitted_p_nv_auc_mean"] = float(
                np.mean([r["fitted_auc"]["p_nv_among_nonvisitors"] for r in rs])
            )
            cell["fitted_p_nv_corr_with_oracle_mean"] = float(
                np.mean([r["fitted_auc"]["corr_p_nv_with_oracle"] for r in rs])
            )
            cell["fit_seconds_mean"] = float(np.mean([r["fit_seconds"] for r in rs]))
        cells.append(cell)
    return {
        "label": "Simulation of the documented release pipeline with a known truth. Every number "
        "here is simulated; none is a property of the released file.",
        "design": {
            "q_grid": Q_GRID,
            "K_grid": K_GRID,
            "design_seeds": DESIGN_SEED,
            "rows_per_release": n_release,
            "truth": "original relative visit lift in the released mix of tests (tests weighted by "
            "the users they keep after re-balancing, before negative sampling)",
            "bias": "estimate minus truth, in points of relative lift (100 x difference); 95% "
            "Monte Carlo CI over replications (t interval)",
            "fitted": "p_nv: pre-registered LightGBM settings, 5-fold cross-fitted, early stopping on "
            "an inner 10% split of non-visitors; mu0, mu1, all-rows p: LightGBM default settings, "
            "5-fold; prognostic score g = p mu1 + (1 - p) mu0",
            "oracle": "cell means on the true strata (test x activity level)",
            "estimators": "dim, ht_085 (HT with p = 0.85), ht_<model> (HT-design), ht_<model>_r<r> "
            "(R2(c) at r), ht_<model>_trueq (corrected at each test's true q), aipw_phat, aipw_085, "
            "cupac, lin, poststrat (x_test x x_act decile cells); ht_const* use a constant propensity",
            "F": "(ITT_HT - ITT_aipw_phat) / (ITT_DiM - ITT_aipw_phat); F['true'] uses the true "
            "incremental visits per released row",
            "qualitative_pattern": "expected: SMD and z (treated minus control) of x_act and "
            "x_test by population, from the expected release at its size (no sampling noise); "
            "nonvisitor_z_mean: unweighted z among non-visitors on the sampled releases (the "
            "balance check with a constant propensity), mean over replications",
        },
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reps", type=int, default=None, help="full-size replications per cell")
    ap.add_argument(
        "--rows", type=int, default=None, help="rows per release (default: the real file's)"
    )
    ap.add_argument("--no-fit", action="store_true", help="oracle nuisances only (fast)")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    reps_n = args.reps or cfg["simulation"]["full_size_reps_per_cell"]
    n_release = args.rows or read_json(RESULTS / "contract.json")["counts"]["rows"]
    targets = targets_from_contract()
    cache = path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    reps: dict = {}
    for rep in range(reps_n):  # rep-major order: every cell gets rep 0 before any gets rep 1
        for K in K_GRID:
            for q in Q_GRID:
                f = (
                    cache
                    / f"K{K}_q{q:g}_rep{rep}_n{n_release}{'_nofit' if args.no_fit else ''}.json"
                )
                if f.exists():
                    r = read_json(f)
                else:
                    log(f"K={K} q={q:g} rep={rep} ...")
                    r = run_rep(cfg, K, q, rep, n_release, targets, fit=not args.no_fit)
                    write_json(r, f)
                    fx = r.get("fitted", r["oracle"])["estimates"]
                    log(
                        f"K={K} q={q:g} rep={rep}: {r['seconds']:.0f}s; truth "
                        f"{100 * r['truth']['rel_lift']:.2f}%, DiM {100 * fx['dim']['rel']:.2f}%, "
                        f"AIPW-p {100 * fx['aipw_phat']['rel']:.2f}%"
                    )
                reps.setdefault((K, q), []).append(r)
    res = aggregate(cfg, reps, n_release)
    if args.out == str(OUT):
        for k, v in res.items():
            update_json(OUT, k, v)
    else:
        write_json(res, args.out)
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
