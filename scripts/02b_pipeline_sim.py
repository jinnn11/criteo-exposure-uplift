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

Two designs (``--variant``):
- ``per_test`` (the main grid; top-level keys ``design`` and ``cells``): every test is
  re-balanced to exactly 85% treated;
- ``unequal_arms`` (the second calibration; key ``unequal_arms``): tests enter at arm
  ratios that rise with their baseline visit rate and only the pooled release is
  re-balanced, with the arm-ratio spread calibrated so the test-encoding feature's
  expected non-visitor z equals the file's largest non-visitor |z| among the 12 features
  (results/audit.json -> balance.summary.nonvisitors.max_abs_z).

Each replication is cached under data/sim_cache/, keyed by a fingerprint of its
settings and of the code that computes it (``ceu.sim_run``), so the grid resumes after a
stop and never reuses a replication computed with other settings or code.
``--adopt-legacy`` converts the main grid's replications cached before fingerprints
existed: it re-checks each file's settings, re-runs the replications named by
``--verify`` in full and requires them to match, and only then re-files them.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import math
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from scipy import stats

from ceu import pipeline_sim as S
from ceu import sim_run as SR
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.io import read_json, update_json, write_json

OUT = RESULTS / "pipeline_sim.json"
CACHE = path("data/sim_cache")
Q_GRID = [0.02, 0.05, 0.1, 0.3, 1.0]
K_GRID = [3, 8]
TIMING_KEYS = {"seconds", "fit_seconds"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def targets_from_contract() -> dict[str, float]:
    d = read_json(RESULTS / "contract.json")["derived_released_file"]
    return {
        "visit_rate_treated": d["visit_rate_treated_pct"] / 100,
        "visit_rate_control": d["visit_rate_control_pct"] / 100,
        "exposure_rate_treated": d["exposure_rate_treated_pct"] / 100,
        "visit_rate_exposed_treated": d["visit_rate_exposed_treated_pct"] / 100,
    }


def z_target_from_audit() -> float:
    """The file's largest non-visitor |z| over the 12 features (second calibration only)."""
    return float(
        read_json(RESULTS / "audit.json")["balance"]["summary"]["nonvisitors"]["max_abs_z"]
    )


# ---------------------------------------------------------------------------
# Fingerprinted cache
# ---------------------------------------------------------------------------
def cache_file(cache: Path, fp: dict) -> Path:
    s = fp["settings"]
    tag = "" if s["fit"] else "_nofit"
    return (
        cache
        / f"{s['variant']}_K{s['K']}_q{s['q']:g}_rep{s['rep']}_n{s['n_release']}{tag}_{fp['key']}.json"
    )


def load_cached(f, fp: dict) -> dict | None:
    if not f.exists():
        return None
    rec = read_json(f)
    if rec.get("fingerprint") != fp:
        raise RuntimeError(f"{f.name}: stored fingerprint differs from the current one")
    return rec["result"]


def _numeric_diffs(a, b, where="") -> list[str]:
    """Leaves of a and b that differ (numbers beyond 1e-9 relative), timings ignored."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if k in TIMING_KEYS:
                continue
            if k not in a or k not in b:
                out.append(f"{where}.{k}: missing on one side")
            else:
                out += _numeric_diffs(a[k], b[k], f"{where}.{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: lengths {len(a)} vs {len(b)}"]
        return [
            d
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            for d in _numeric_diffs(x, y, f"{where}[{i}]")
        ]
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, int | float):
        return [] if a == b else [f"{where}: {a!r} vs {b!r}"]
    if not isinstance(b, int | float):
        return [f"{where}: {a!r} vs {b!r}"]
    if math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12):
        return []
    return [f"{where}: {a!r} vs {b!r}"]


def adopt_legacy(cfg, cache, reps_n: int, n_release: int, targets, verify: set) -> None:
    """Re-file the main grid's pre-fingerprint replications after re-checking them.

    For every legacy file the stored K, q, rep, seed, row count, truth and calibration
    must equal what the current code computes (the row count is in the file name); the replications in ``verify`` are re-run
    in full and must match apart from timings. Nothing is adopted unless every check
    passes. Legacy files are moved to data/sim_cache/legacy_adopted/.
    """
    plan = []
    for rep in range(reps_n):
        for K in K_GRID:
            for q in Q_GRID:
                legacy = cache / f"K{K}_q{q:g}_rep{rep}_n{n_release}.json"
                if not legacy.exists():
                    continue
                old = read_json(legacy)
                design, par, calib = SR.cell_design("per_test", K, q, targets, None, n_release)
                tr = S.truth(design, par, q, S.n_orig_for_release(design, par, q, n_release))
                fresh = {
                    "K": K,
                    "q": q,
                    "rep": rep,
                    "seed": SR.rep_seed(cfg, "per_test", K, q, rep),
                    "truth": tr,
                    "calibration": {"params": par.__dict__, **calib},
                }
                diffs = _numeric_diffs({k: old[k] for k in fresh}, fresh)
                if diffs:
                    raise SystemExit(f"{legacy.name}: settings differ: {diffs[:5]}")
                rerun = (K, q, rep) in verify
                if rerun:
                    log(f"verify: re-running K={K} q={q:g} rep={rep} in full ...")
                    new = SR.run_rep(cfg, K, q, rep, n_release, targets, fit=True)
                    diffs = _numeric_diffs(old, new)
                    if diffs:
                        raise SystemExit(f"{legacy.name}: re-run differs: {diffs[:5]}")
                    log(f"verify: K={K} q={q:g} rep={rep} matches the cached replication")
                plan.append((legacy, old, K, q, rep, rerun))
    missing = verify - {(K, q, rep) for _, _, K, q, rep, _ in plan}
    if missing:
        raise SystemExit(f"--verify names replications with no legacy file: {sorted(missing)}")
    done = cache / "legacy_adopted"
    done.mkdir(exist_ok=True)
    for legacy, old, K, q, rep, rerun in plan:
        fp = SR.fingerprint(
            SR.rep_settings(cfg, "per_test", K, q, rep, n_release, targets, True, None)
        )
        rec = {
            "fingerprint": fp,
            "provenance": {
                "adopted_from_legacy_file": legacy.name,
                "adopted_utc": now_utc(),
                "settings_rechecked": True,
                "full_rerun_matched": rerun,
                "note": "computed before cache fingerprints existed; per-replication code "
                "unchanged since (git), settings re-checked, the replications marked "
                "full_rerun_matched re-run under the fingerprinted code with identical output",
            },
            "result": old,
        }
        write_json(rec, cache_file(cache, fp))
        shutil.move(str(legacy), done / legacy.name)
    log(f"adopted {len(plan)} legacy replications ({len(verify)} re-run in full)")


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------
def mc_summary(values: list[float], truth: float) -> dict:
    """Bias of one estimator over replications (points of relative lift).

    The pre-registered Monte Carlo CI is a t interval over replications. With three
    replications it has two degrees of freedom, so it is wide and its width is itself
    imprecise; each replication's bias and their SD are stored beside it, and the
    summaries quote those and the exact expectations (``exact_expected_bias_pts``).
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.size
    bias = 100 * (v - truth)
    m = float(bias.mean())
    sd = float(bias.std(ddof=1)) if n > 1 else float("nan")
    h = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else float("nan")
    return {
        "mean_rel_pct": float(100 * v.mean()),
        "bias_pts": m,
        "bias_ci95_pts": [m - h, m + h],
        "bias_per_rep_pts": bias.tolist(),
        "mc_sd_pts": sd,
        "reps": int(n),
    }


def exact_expected_bias(truth: dict) -> dict:
    """Exact expected biases (points) from the expected release, no sampling noise.

    ``dim``: the difference in means. ``ht_design_true_strata``: plain HT-design with
    the true strata propensity among non-visitors (the target of a perfect p_nv).
    ``ht_design_true_strata_corrected_at_true_q``: the same, R2(c)-corrected at each
    test's true rate (0 by construction). ``adjusted_true_strata``: covariate
    adjustment with the true strata conditionals (the target of AIPW with perfect
    outcome models).
    """
    rl = truth["rel_lift"]
    return {
        "dim": 100 * (truth["expected_dim_rel"] - rl),
        "ht_design_true_strata": 100 * (truth["expected_ht_design_oracle_rel"] - rl),
        "ht_design_true_strata_corrected_at_true_q": 0.0,
        "adjusted_true_strata": 100 * (truth["expected_adjusted_oracle_rel"] - rl),
    }


def aggregate_cells(variant: str, reps: dict, n_release: int) -> list[dict]:
    cells = []
    for (K, q), rs in sorted(reps.items()):
        truth = rs[0]["truth"]["rel_lift"]
        base = S.make_design(K, SR.DESIGN_SEED[K])
        calib = rs[0]["calibration"]
        design = (
            base if variant == "per_test" else S.unequal_arms(base, calib["arm_ratio_spread_s"])
        )
        par = S.Params(**calib["params"])
        n_orig = S.n_orig_for_release(design, par, q, n_release)
        # Unweighted non-visitor balance: the balance check with a constant propensity.
        nv_z = [r.get("fitted", r["oracle"])["balance"]["const"]["z"] for r in rs]
        cell = {
            "K": K,
            "q": q,
            "reps": len(rs),
            "truth_rel_lift_pct": 100 * truth,
            "truth": rs[0]["truth"],
            "exact_expected_bias_pts": exact_expected_bias(rs[0]["truth"]),
            "calibration": calib,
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
            gap = [
                100
                * (r[name]["estimates"]["dim"]["rel"] - r[name]["estimates"]["aipw_phat"]["rel"])
                for r in rs
            ]
            cell[name] = {
                "bias_vs_truth": {
                    e: mc_summary([r[name]["estimates"][e]["rel"] for r in rs], truth)
                    for e in est_names
                },
                "dim_minus_aipw_phat_pts": {"mean": float(np.mean(gap)), "per_rep": gap},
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
    return cells


DESIGN_NOTES = {
    "truth": "original relative visit lift in the released mix of tests (tests weighted by "
    "the users they keep after re-balancing, before negative sampling)",
    "bias": "estimate minus truth, in points of relative lift (100 x difference): mean over "
    "replications with the pre-registered 95% Monte Carlo CI (t interval, df = replications "
    "- 1; with 3 replications it is wide and its own width is imprecise), each "
    "replication's bias and their SD; exact_expected_bias_pts gives the exact expectations "
    "that exist without sampling noise",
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
    "cache": "each replication is cached under a fingerprint of its settings and of the "
    "code that computes it (ceu.sim_run.code_sha256); design.code_sha256 is the code hash",
}


def aggregate(variant: str, reps: dict, n_release: int, z_target: float | None) -> dict:
    design = {
        "q_grid": Q_GRID,
        "K_grid": K_GRID,
        "design_seeds": SR.DESIGN_SEED,
        "rows_per_release": n_release,
        "code_sha256": SR.code_sha256(),
        **DESIGN_NOTES,
    }
    if variant == "per_test":
        design["release"] = "every test re-balanced to exactly 85% treated after negative sampling"
        return {
            "label": "Simulation of the documented release pipeline with a known truth. Every "
            "number here is simulated; none is a property of the released file.",
            "design": design,
            "cells": aggregate_cells(variant, reps, n_release),
        }
    design["release"] = (
        "second calibration: tests enter at arm ratios logit(pi_k) = logit(0.85) + s z_k, "
        "z_k the test's standardized baseline-visit shift (tests that visit more hold more "
        "treated users; x_test orders tests by it); negative sampling as in the main grid; "
        "then only the pooled release is re-balanced to 85% treated. s is solved per cell "
        "with the four marginals so the expected non-visitor z of x_test equals the target"
    )
    design["z_target_x_test_nonvisitors"] = {
        "value": z_target,
        "source": "results/audit.json -> balance.summary.nonvisitors.max_abs_z (the file's "
        "largest non-visitor |z| among the 12 features)",
    }
    return {
        "label": "Second calibration of the release-pipeline simulation: one feature's "
        "design-level imbalance among non-visitors as strong as the released file's largest. "
        "Every number here is simulated.",
        "design": design,
        "cells": aggregate_cells(variant, reps, n_release),
    }


def parse_verify(text: str) -> set:
    out = set()
    for item in filter(None, (s.strip() for s in text.split(","))):
        K, q, rep = item.split(":")
        out.add((int(K), float(q), int(rep)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=SR.VARIANTS, default="per_test")
    ap.add_argument("--reps", type=int, default=None, help="full-size replications per cell")
    ap.add_argument(
        "--rows", type=int, default=None, help="rows per release (default: the real file's)"
    )
    ap.add_argument("--no-fit", action="store_true", help="oracle nuisances only (fast)")
    ap.add_argument("--cache", default=str(CACHE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument(
        "--adopt-legacy",
        action="store_true",
        help="re-file the main grid's pre-fingerprint cache after re-checking it, then stop",
    )
    ap.add_argument(
        "--verify", default="", help="with --adopt-legacy: K:q:rep,... re-run in full first"
    )
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    reps_n = args.reps or cfg["simulation"]["full_size_reps_per_cell"]
    n_release = args.rows or read_json(RESULTS / "contract.json")["counts"]["rows"]
    targets = targets_from_contract()
    cache = path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    if args.adopt_legacy:
        adopt_legacy(cfg, cache, reps_n, n_release, targets, parse_verify(args.verify))
        return 0
    z_target = z_target_from_audit() if args.variant == "unequal_arms" else None
    fit = not args.no_fit
    reps: dict = {}
    for rep in range(reps_n):  # rep-major order: every cell gets rep 0 before any gets rep 1
        for K in K_GRID:
            for q in Q_GRID:
                fp = SR.fingerprint(
                    SR.rep_settings(cfg, args.variant, K, q, rep, n_release, targets, fit, z_target)
                )
                f = cache_file(cache, fp)
                r = load_cached(f, fp)
                if r is None:
                    log(f"{args.variant} K={K} q={q:g} rep={rep} ...")
                    r = SR.run_rep(cfg, K, q, rep, n_release, targets, fit, args.variant, z_target)
                    write_json({"fingerprint": fp, "result": r}, f)
                    fx = r.get("fitted", r["oracle"])["estimates"]
                    log(
                        f"{args.variant} K={K} q={q:g} rep={rep}: {r['seconds']:.0f}s; truth "
                        f"{100 * r['truth']['rel_lift']:.2f}%, DiM {100 * fx['dim']['rel']:.2f}%, "
                        f"AIPW-p {100 * fx['aipw_phat']['rel']:.2f}%"
                    )
                reps.setdefault((K, q), []).append(r)
    res = aggregate(args.variant, reps, n_release, z_target)
    if args.out == str(OUT):
        if args.variant == "per_test":
            for k, v in res.items():
                update_json(OUT, k, v)
        else:
            update_json(OUT, args.variant, res)
    else:
        write_json(res, args.out)
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
