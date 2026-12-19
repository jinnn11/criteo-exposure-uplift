#!/usr/bin/env python
"""Result 0 audit on the released file (writes results/audit.json, one key per part).

Step 1 parts (descriptive): precheck, balance, row_order, duplicates, s1, c2st.
Step 2 parts (Result 0): nuisances (5-fold cross-fitted audit models), design_check
(PREREGISTRATION.md, Amendment 1, A1.1-A1.5), prognostic_balance, effects (the visit
lift under every estimator, the footprint share F and its reading, S2), footprint (the
footprint slope), blocks (exploratory, A4).
Each part reads only the columns it needs and updates its own key of
results/audit.json, so parts can be run separately and re-run safely. Cross-fitted
predictions are cached under data/audit_cache/ (audit-only; the policy pipeline never
reads it).

The audit reads every row, including future evaluation rows. That is allowed: it
computes no policy value, changes no method (PREREGISTRATION.md) and writes
nothing that the policy pipeline reads.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from ceu import audit as A
from ceu import effects as E
from ceu import result0 as R
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.contract import cell_counts
from ceu.data import FEATURES, features_f64_path, fv_hash, parquet_path
from ceu.io import read_json, update_json, write_json
from ceu.nuisance import (
    crossfit_lgb,
    crossfit_logistic_deciles,
    decile_codes,
    fit_lgb,
    fit_logistic_deciles,
    predict_logistic_deciles,
)

AUDIT_JSON = RESULTS / "audit.json"
CACHE = path("data/audit_cache")
DAY1_PARTS = ["precheck", "balance", "row_order", "duplicates", "s1", "c2st"]
DAY2_PARTS = ["nuisances", "design_check", "prognostic_balance", "effects", "footprint", "blocks"]
OOF = {  # cached out-of-fold predictions for every row, written by part_nuisances
    "p_nv_lgb": "oof_p_nv_lgb.npy",  # design propensity, pre-registered LightGBM settings
    "p_nv_logit": "oof_p_nv_logit.npy",  # logistic regression on decile dummies (A1.3)
    "p_nv_sens": "oof_p_nv_sens.npy",  # less regularized LightGBM, report-only (A1.5)
    "mu0": "oof_mu0.npy",
    "mu1": "oof_mu1.npy",
    "g": "oof_g.npy",  # prognostic score, fit without T
    "p_all": "oof_p_all.npy",  # all-rows propensity (the C2ST's out-of-fold predictions)
}
P_NV_MODELS = {"lgb": "p_nv_lgb", "logit": "p_nv_logit", "sens": "p_nv_sens"}
N_BUCKETS = 10_000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_main(cols: list[str]) -> dict[str, np.ndarray]:
    table = pq.read_table(parquet_path(), columns=cols)
    return {c: table.column(c).to_numpy() for c in cols}


def load_f64(col: str) -> np.ndarray:
    return pq.read_table(features_f64_path(), columns=[col]).column(0).to_numpy()


def populations(t, y, keys) -> dict[str, np.ndarray | None]:
    size, _ = A.group_sizes(keys)
    return {
        "all_rows": None,
        "nonvisitors": y == 0,
        "visitors": y == 1,
        "unique_feature_vectors": size == 1,
    }


# ---------------------------------------------------------------------------
def part_precheck(cfg) -> dict:
    """Re-measure the public count pre-check shares (PREREGISTRATION.md, section 0) on float64."""
    d = load_main(["treatment", "visit"])
    t, y = d["treatment"], d["visit"]
    pops = {"all_rows": None, "nonvisitors": y == 0, "visitors": y == 1}
    out = {"thresholds_used_verbatim": cfg["audit"]["precheck_thresholds"], "features": {}}
    for f, thr in cfg["audit"]["precheck_thresholds"].items():
        x = load_f64(f)
        ind = x > thr
        rec = {
            "threshold": thr,
            "feature_min": float(x.min()),
            "feature_median": float(np.median(x)),
            "share_above_threshold_all": float(ind.mean()),
            "share_at_min": float((x == x.min()).mean()),
        }
        for name, m in pops.items():
            rec[name] = A.share_diff(ind if m is None else ind[m], t if m is None else t[m])
        out["features"][f] = rec
        log(f"precheck {f}: z_all={rec['all_rows']['z']:.1f} z_nv={rec['nonvisitors']['z']:.1f}")
    return out


def part_balance(cfg) -> dict:
    d = load_main(["treatment", "visit", "fv_key"])
    t, y, keys = d["treatment"], d["visit"], d["fv_key"]
    pops = populations(t, y, keys)
    bins = cfg["audit"]["balance_bins"]
    out = {
        "metric_notes": {
            "smd": "(mean_T - mean_C) / sqrt((var_T + var_C) / 2)",
            "z": "Welch z of the mean difference (rows treated as independent)",
            "decile_chi2": "arm x bin chi-square, bins at the population's pooled deciles; "
            "duplicate edges collapse, and a point mass holding >=1% of rows on an edge "
            "gets its own bin",
            "features": "exact float64 values",
        },
        "populations": {
            name: {
                "rows": int(t.size if m is None else m.sum()),
                "treated": int(t.sum() if m is None else t[m].sum()),
            }
            for name, m in pops.items()
        },
        "features": {},
    }
    for f in FEATURES:
        x = load_f64(f)
        out["features"][f] = {}
        for name, m in pops.items():
            out["features"][f][name] = A.balance_row(
                x if m is None else x[m], t if m is None else t[m], bins
            )
        z = {k: round(v["z"], 1) for k, v in out["features"][f].items()}
        log(f"balance {f}: z {z}")
    summary = {}
    for name in pops:
        zs = np.array([out["features"][f][name]["z"] for f in FEATURES])
        smds = np.array([out["features"][f][name]["smd"] for f in FEATURES])
        summary[name] = {
            "max_abs_z": float(np.abs(zs).max()),
            "feature_max_abs_z": FEATURES[int(np.abs(zs).argmax())],
            "features_abs_z_gt_5": int((np.abs(zs) > 5).sum()),
            "max_abs_smd": float(np.abs(smds).max()),
            "feature_max_abs_smd": FEATURES[int(np.abs(smds).argmax())],
        }
    out["summary"] = summary
    return out


def part_row_order(cfg) -> dict:
    """The released file is stored in arm-pure blocks; profile each block."""
    d = load_main(["treatment", "visit", "exposure", "conversion", "fv_key"] + FEATURES)
    t = d["treatment"]
    starts, ends = A.arm_runs(t)
    thr = cfg["audit"]["precheck_thresholds"]
    xs = {f: load_f64(f) for f in thr}
    size, inv = A.group_sizes(d["fv_key"])
    flagged = size > 1
    # Does a duplicated feature vector stay inside one block, or span several?
    run_of_row = np.repeat(np.arange(starts.size), ends - starts)
    dup_rows = np.flatnonzero(flagged)
    g, r = inv[dup_rows], run_of_row[dup_rows]
    order = np.lexsort((r, g))
    g, r = g[order], r[order]
    first = np.r_[True, g[1:] != g[:-1]]
    new_run = first | (r != np.r_[-1, r[:-1]])
    runs_per_group = np.add.reduceat(new_run.astype(np.int64), np.flatnonzero(first))
    runs = []
    for s, e in zip(starts, ends, strict=True):
        rec = {
            "start_row": int(s),
            "rows": int(e - s),
            "treatment": int(t[s]),
            "visit_rate": float(d["visit"][s:e].mean()),
            "exposure_rate": float(d["exposure"][s:e].mean()),
            "conversion_rate": float(d["conversion"][s:e].mean()),
            "share_rows_in_duplicated_vectors": float(flagged[s:e].mean()),
        }
        for f, v in thr.items():
            rec[f"share_{f}_above_{v}"] = float((xs[f][s:e] > v).mean())
        runs.append(rec)
    # The first 6,772 rows, inspected before the download (DATA.md, file order): all
    # treated, and float32 merges some of their distinct feature vectors.
    head = 6772
    x32 = np.column_stack([d[f][:head] for f in FEATURES]).astype(np.float64)
    keys32 = fv_hash(x32, cfg["data"]["fv_hash_seed"])
    return {
        "arm_runs": len(runs),
        "treatment_switches": len(runs) - 1,
        "runs": runs,
        "first_control_row": int(starts[1]) if len(starts) > 1 else None,
        "duplicated_vectors_by_blocks_spanned": {
            str(k): int((runs_per_group == k).sum()) for k in np.unique(runs_per_group)
        },
        "first_6772_rows": {
            "all_treated": bool(t[:head].all()),
            "distinct_float64_vectors": int(np.unique(d["fv_key"][:head]).size),
            "distinct_float32_vectors": int(np.unique(keys32).size),
        },
        "note": "Row order is never used as a feature or for splitting; folds and splits are hashed on fv_key.",
    }


def part_duplicates(cfg) -> dict:
    d = load_main(["treatment", "visit", "exposure", "conversion", "fv_key"])
    # float32 key, to compare with public counts made on float32 features
    main = pq.read_table(parquet_path(), columns=FEATURES)
    keys32 = np.empty(main.num_rows, dtype=np.uint64)
    step = 1_000_000
    for s in range(0, main.num_rows, step):
        sl = main.slice(s, step)
        x = np.column_stack([sl.column(f).to_numpy() for f in FEATURES]).astype(np.float64)
        keys32[s : s + step] = fv_hash(x, cfg["data"]["fv_hash_seed"])
    del main
    out = A.duplicate_profile(
        d["fv_key"],
        d["treatment"],
        d["visit"],
        d["exposure"],
        d["conversion"],
        split_seed=cfg["seed"],
        eval_share=cfg["audit"]["straddle_split_eval_share"],
        keys32=keys32,
    )
    log(
        f"duplicates: rows in duplicated vectors {out['rows_in_duplicated_groups']:,}; "
        f"keep-first(f64) drops {out['keep_first_on_all_columns_float64']['extra_copies_dropped']:,}; "
        f"keep-first(f32) drops {out['keep_first_on_all_columns_float32']['extra_copies_dropped']:,}"
    )
    return out


def part_s1(cfg) -> dict:
    d = load_main(["treatment", "exposure", "visit", "conversion"])
    cells = cell_counts(d["treatment"], d["exposure"], d["visit"], d["conversion"])
    n = E.cells_vector(cells)
    reps = cfg["audit"]["s1_bootstrap_reps"]
    boot = E.poisson_cell_bootstrap(n, reps, cfg["seed"])
    out = {
        "label": "Released-file values: they depend on Criteo's unknown non-visitor sampling rate.",
        "bootstrap": {
            "type": "Poisson, drawn per (T, D, Y, C) cell",
            "reps": reps,
            "seed": cfg["seed"],
        },
    }
    for name, o in (("visit", "Y"), ("conversion", "C")):
        point = {k: float(v) for k, v in E.iv_stats(n, o).items()}
        bs = E.iv_stats(boot, o)
        out[name] = {
            "point": point,
            "delta_se": E.iv_delta_se(n, o),
            "bootstrap_se": {k: float(np.std(v, ddof=1)) for k, v in bs.items()},
            "bootstrap_ci95": {
                k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
                for k, v in bs.items()
            },
        }
    box = []
    for q in (1.0, 0.5, 0.1, 0.05):
        s = E.iv_stats(E.reweight_nonvisitors(n, 1.0 / q), "Y")
        box.append(
            {
                "q_share_of_nonvisitors_kept": q,
                "exposure_rate_treated": float(s["exposure_rate_treated"]),
                "itt": float(s["itt"]),
                "rel_lift": float(s["rel_lift"]),
                "wald": float(s["wald"]),
                "naive_over_wald": float(s["naive_over_wald"]),
            }
        )
    out["sampling_rate_box"] = {
        "label": "Arithmetic on the released counts if non-visitors were kept at rate q in both "
        "arms (re-weighted by 1/q). Not a result.",
        "rows": box,
    }
    v = out["visit"]["point"]
    log(
        f"S1 visit: Wald {100 * v['wald']:.2f} pp, naive {100 * v['naive_exposed_vs_unexposed']:.2f} pp"
    )
    return out


def part_c2st(cfg) -> dict:
    c = cfg["audit"]["c2st"]
    ccfg = A.C2STConfig(
        folds=c["folds"],
        learning_rate=c["learning_rate"],
        num_leaves=c["num_leaves"],
        min_data_in_leaf=c["min_data_in_leaf"],
        max_rounds=c["max_rounds"],
        early_stopping_rounds=c["early_stopping_rounds"],
        inner_val_share=c["inner_val_share"],
        threads=cfg["threads"],
        seed=cfg["seed"],
    )
    d = load_main(["treatment", "visit", "fv_key"] + FEATURES)
    x = np.column_stack([d.pop(f) for f in FEATURES])  # float32
    t, y, keys = d["treatment"], d["visit"], d["fv_key"]
    out = {
        "settings": c | {"threads": cfg["threads"], "folds_grouped_by": "fv_key (hashed)"},
        "features": "f0-f11 as float32",
    }
    for tag, m in (("all_rows", None), ("nonvisitors", y == 0)):
        xs, ts, ks = (x, t, keys) if m is None else (x[m], t[m], keys[m])
        t0 = time.time()
        oof, info = A.c2st_oof(xs, ts, ks, ccfg, cache_dir=CACHE, tag=tag, log=log)
        out[tag] = A.c2st_summary(ts, oof, ks, info, ccfg) | {"seconds": time.time() - t0}
        a = out[tag]["auc_pooled_oof"]
        log(f"C2ST {tag}: AUC {a['auc']:.5f} [{a['ci95'][0]:.5f}, {a['ci95'][1]:.5f}]")
    return out


# ---------------------------------------------------------------------------
# Step 2: Result 0
# ---------------------------------------------------------------------------
def _crossfit_kw(cfg) -> dict:
    a = cfg["audit"]
    return {
        "folds": a["crossfit_folds"],
        "inner_share": a["crossfit_inner_val_share"],
        "seed": cfg["seed"],
        "threads": cfg["threads"],
    }


def _c2st_cfg(cfg) -> A.C2STConfig:
    c = cfg["audit"]["c2st"]
    return A.C2STConfig(
        folds=c["folds"],
        learning_rate=c["learning_rate"],
        num_leaves=c["num_leaves"],
        min_data_in_leaf=c["min_data_in_leaf"],
        max_rounds=c["max_rounds"],
        early_stopping_rounds=c["early_stopping_rounds"],
        inner_val_share=c["inner_val_share"],
        threads=cfg["threads"],
        seed=cfg["seed"],
    )


def _c2st_spec(cfg) -> dict:
    c = cfg["audit"]["c2st"]
    keys = (
        "learning_rate",
        "num_leaves",
        "min_data_in_leaf",
        "max_rounds",
        "early_stopping_rounds",
    )
    return {"objective": "binary", **{k: c[k] for k in keys}}


def load_oof(name: str) -> np.ndarray:
    return np.load(CACHE / OOF[name])


def _model_summary(label, pred, pop, info) -> dict:
    lab, pr = label[pop], pred[pop]
    return {
        "population_rows": int(pop.sum()),
        "auc_oof": A.auc_delong(lab, pr)["auc"],
        "logloss_oof": A.log_loss(lab, pr),
        "logloss_constant": A.log_loss(lab, np.full(lab.size, lab.mean())),
        "pred_min": float(pred.min()),
        "pred_max": float(pred.max()),
        "best_iterations": [i.get("best_iteration") for i in info] if info else None,
    }


def part_nuisances(cfg) -> dict:
    """5-fold cross-fitted audit models (A5.2), each predicting every row out of fold."""
    d = load_main(["treatment", "visit", "fv_key"] + FEATURES)
    x = np.column_stack([d.pop(f) for f in FEATURES])  # float32
    t, y, keys = d["treatment"], d["visit"], d["fv_key"]
    nv = y == 0
    lg, kw = cfg["lightgbm"], _crossfit_kw(cfg)
    out = {"folds": "the C2ST's five folds and inner 10% early-stopping split (A5.2)", "models": {}}
    fits = {
        "p_nv_lgb": (t, nv, lg["propensity_nv"]),
        "p_nv_sens": (t, nv, lg["propensity_nv_sensitivity"]),
        "mu0": (y, t == 0, lg["default"]),
        "mu1": (y, t == 1, lg["default"]),
        "g": (y, None, lg["default"]),
    }
    for name, (label, pop, spec) in fits.items():
        t0 = time.time()
        oof, info = crossfit_lgb(
            x, label, keys, pop, spec, **kw, cache_dir=CACHE, tag=name, log=log
        )
        np.save(CACHE / OOF[name], oof)
        popm = np.ones(t.size, bool) if pop is None else pop
        out["models"][name] = _model_summary(label, oof, popm, info) | {
            "fit_population": {
                "p_nv_lgb": "non-visitors",
                "p_nv_sens": "non-visitors",
                "mu0": "controls",
                "mu1": "treated",
                "g": "all rows",
            }[name],
            "label": "treatment" if name.startswith("p_nv") else "visit",
            "seconds": time.time() - t0,
        }
        log(f"{name}: AUC {out['models'][name]['auc_oof']:.4f} in {time.time() - t0:.0f}s")
    # All-rows propensity: the C2ST's out-of-fold predictions (same folds and settings).
    oof, info = A.c2st_oof(x, t, keys, _c2st_cfg(cfg), cache_dir=CACHE, tag="all_rows", log=log)
    np.save(CACHE / OOF["p_all"], oof)
    out["models"]["p_all"] = _model_summary(t, oof, np.ones(t.size, bool), info) | {
        "fit_population": "all rows",
        "label": "treatment",
        "source": "c2st.all_rows (same model)",
    }
    del x
    # Logistic regression on decile dummies of the exact float64 features (A1.3, A5.3).
    t0 = time.time()
    x64 = np.column_stack([load_f64(f) for f in FEATURES])
    codes, sizes = decile_codes(x64)
    del x64
    oof, info = crossfit_logistic_deciles(
        codes, sizes, t, keys, nv, kw["folds"], kw["seed"], log=log
    )
    np.save(CACHE / OOF["p_nv_logit"], oof)
    out["models"]["p_nv_logit"] = _model_summary(t, oof, nv, None) | {
        "fit_population": "non-visitors",
        "label": "treatment",
        "bins_per_feature": sizes,
        "lbfgs_iterations": [i["n_iter"] for i in info],
        "seconds": time.time() - t0,
    }
    return out


def _calibration_bins(t, p, bins=10) -> list[dict]:
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)[1:-1]))
    b = np.searchsorted(edges, p, side="right")
    out = []
    for i in np.unique(b):
        m = b == i
        out.append(
            {
                "n": int(m.sum()),
                "mean_pred": float(p[m].mean()),
                "share_treated": float(t[m].mean()),
            }
        )
    return out


def _folds_nv(cfg, kn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cross-fitting folds and inner early-stopping split, on non-visitor rows."""
    kw = _crossfit_kw(cfg)
    fold = A.grouped_folds(kn, kw["folds"], kw["seed"])
    inner = A.hash_unit(kn, kw["seed"] + 1) < kw["inner_share"]
    return fold, inner


def _codes_nv(nv: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Decile codes of the exact features, learned on all rows (as for p_nv_logit), on non-visitors."""
    codes = np.empty((int(nv.sum()), len(FEATURES)), dtype=np.int16)
    sizes = []
    for j, f in enumerate(FEATURES):
        c, sz = decile_codes(load_f64(f)[:, None])
        codes[:, j] = c[nv, 0]
        sizes += sz
    return codes, sizes


def _pair_heldout_pnv(m, cfg, xn, tn, kn, codes_nv) -> dict:
    """p_nv refit without each pair of folds, predicting the pair's rows (non-visitors).

    The model class and settings are those of the cross-fitted p_nv of part_nuisances;
    only the fitting rows change (three folds instead of four). Cached per pair.
    """
    kw = _crossfit_kw(cfg)
    folds, seed, th = kw["folds"], kw["seed"], kw["threads"]
    fold, inner = _folds_nv(cfg, kn)
    lg = cfg["lightgbm"]
    spec = {"lgb": lg["propensity_nv"], "sens": lg["propensity_nv_sensitivity"]}.get(m)
    settings = {"model": m, "spec": spec, "folds": folds, "inner_share": kw["inner_share"]}
    settings["seed"] = seed
    out = {}
    for i, (a, b) in enumerate(A.fold_pairs(folds)):
        rows = (fold == a) | (fold == b)
        f_pred, f_info = CACHE / f"pnv_pairs_{m}_{a}{b}.npy", CACHE / f"pnv_pairs_{m}_{a}{b}.json"
        if f_pred.exists() and f_info.exists() and read_json(f_info).get("settings") == settings:
            out[(a, b)] = np.load(f_pred)
            continue
        t0 = time.time()
        if spec is not None:
            fit, es = ~rows & ~inner, ~rows & inner
            booster = fit_lgb(xn[fit], tn[fit], xn[es], tn[es], spec, th, seed + 100 + i)
            pred = booster.predict(xn[rows], num_iteration=booster.best_iteration)
            info = {"best_iteration": int(booster.best_iteration)}
        else:
            codes, sizes = codes_nv
            model = fit_logistic_deciles(codes[~rows], sizes, tn[~rows])
            pred = predict_logistic_deciles(model, codes[rows], sizes)
            info = {"n_iter": int(model.n_iter_[0])}
        info |= {"settings": settings, "pair": [a, b], "seconds": time.time() - t0}
        np.save(f_pred, pred)
        write_json(info, f_info)
        out[(a, b)] = pred
        log(f"[pnv pairs {m}] folds {a},{b} held out: {info['seconds']:.0f}s")
    return out


def _nested_weighted_c2st(m, cfg, xn, tn, kn, pairs, w_eval, clip) -> dict:
    """Weighted C2ST whose training weights never saw the fold being scored.

    Same folds, settings and seeds as the weighted C2ST, but the weights of fold k's
    training rows come from p_nv models fit without fold k (``_pair_heldout_pnv``). The
    weighted AUC is scored with the usual cross-fitted weights, whose fold-k values come
    from a model fit without fold k.
    """
    kw = _crossfit_kw(cfg)
    folds, seed, th = kw["folds"], kw["seed"], kw["threads"]
    fold, inner = _folds_nv(cfg, kn)
    spec = _c2st_spec(cfg)
    settings = {"model": m, "spec": spec, "folds": folds, "inner_share": kw["inner_share"]}
    settings |= {"seed": seed, "clip": list(clip)}
    oof = np.full(tn.size, np.nan)
    iters = []
    for k in range(folds):
        test = fold == k
        f_pred, f_info = (
            CACHE / f"wc2st_nested_{m}_fold{k}.npy",
            CACHE / f"wc2st_nested_{m}_fold{k}.json",
        )
        if f_pred.exists() and f_info.exists() and read_json(f_info).get("settings") == settings:
            oof[test] = np.load(f_pred)
            iters.append(read_json(f_info)["best_iteration"])
            continue
        p_k = A.nested_predictions(k, pairs, fold, folds)
        w = np.full(tn.size, np.nan)
        w[~test] = R.ht_weights(tn[~test], np.clip(p_k[~test], *clip))
        fit, es = ~test & ~inner, ~test & inner
        booster = fit_lgb(
            xn[fit], tn[fit], xn[es], tn[es], spec, th, seed + k, w_fit=w[fit], w_es=w[es]
        )
        oof[test] = booster.predict(xn[test], num_iteration=booster.best_iteration)
        iters.append(int(booster.best_iteration))
        np.save(f_pred, oof[test])
        write_json({"settings": settings, "fold": k, "best_iteration": iters[-1]}, f_info)
        log(f"[wc2st nested {m}] fold {k}: best_iteration={iters[-1]}")
    return A.auc_weighted(tn, oof, w_eval) | {"best_iterations": iters}


def part_design_check(cfg) -> dict:
    """Does p_nv correct the design imbalance among non-visitors? (A1.1, A1.2, A1.4, A1.5)."""
    d = load_main(["treatment", "visit", "fv_key"] + FEATURES)
    t, y, keys = d["treatment"], d["visit"], d["fv_key"]
    nv = y == 0
    tn, kn = t[nv], keys[nv]
    xn = np.column_stack([d.pop(f)[nv] for f in FEATURES])
    clip = tuple(cfg["propensity_clip"])
    g = load_oof("g")
    c2st_nv = read_json(AUDIT_JSON)["c2st"]["nonvisitors"]["auc_pooled_oof"]["auc"]
    x64 = {f: load_f64(f)[nv] for f in FEATURES}
    models = {m: load_oof(f) for m, f in P_NV_MODELS.items()}
    models["const"] = np.full(t.size, tn.mean())
    max_z = cfg["audit"]["weighted_balance_max_abs_z"]
    out = {
        "rule": f"passes if every weighted |z| < {max_z:g} among non-visitors (12 features on exact "
        "float64 values and the out-of-fold prognostic score); weights 1/p (treated), 1/(1-p) "
        "(control), p clipped to the propensity clip; z uses the linearized SE with weights fixed",
        "report_only": "calibration_slope_nonvisitors, weighted_c2st and weighted_c2st_nested "
        "describe the models and play no part in the rule. weighted_c2st weights every row "
        "with the cross-fitted p_nv, so the weights of fold k's training rows come from models "
        "that saw fold k; weighted_c2st_nested takes them from p_nv refit without fold k",
        "c2st_nonvisitors_auc": c2st_nv,
        "models": {},
    }
    spec = _c2st_spec(cfg)
    kw = _crossfit_kw(cfg)
    codes_nv = None
    for m, p in models.items():
        pc = np.clip(p, *clip)
        rec = {
            "clip_rate_all_rows": float(((p < clip[0]) | (p > clip[1])).mean()),
            "range_all_rows": [float(p.min()), float(p.max())],
            "quantiles_nonvisitors": {
                q: float(np.quantile(p[nv], q)) for q in (0.001, 0.01, 0.5, 0.99, 0.999)
            },
        }
        if m != "const":
            a = A.auc_delong(tn, p[nv])
            rec["auc_among_nonvisitors"] = a["auc"]
            rec["auc_ci95"] = a["ci95"]
            rec["share_of_c2st_excess_auc"] = (a["auc"] - 0.5) / (c2st_nv - 0.5)
            rec["calibration_nonvisitors"] = _calibration_bins(tn, p[nv])
            rec["calibration_slope_nonvisitors"] = A.calibration_slope(tn, p[nv])
        w = R.ht_weights(tn, pc[nv])
        bal = {f: R.weighted_balance(x64[f], tn, w) for f in FEATURES}
        bal["prognostic"] = R.weighted_balance(g[nv], tn, w)
        zs = {k: v["z"] for k, v in bal.items()}
        rec["weighted_balance"] = bal
        rec["max_abs_z"] = float(max(abs(v) for v in zs.values()))
        rec["feature_max_abs_z"] = max(zs, key=lambda k: abs(zs[k]))
        rec["passed"] = bool(all(abs(v) < max_z for v in zs.values()))
        if m != "const":  # weighted C2ST (report-only): same folds and settings, weights everywhere
            t0 = time.time()
            oof, info = crossfit_lgb(
                xn, tn, kn, None, spec, **kw, cache_dir=CACHE, tag=f"wc2st_{m}", weight=w, log=log
            )
            aw = A.auc_weighted(tn, oof, w)
            rec["weighted_c2st"] = aw | {
                "best_iterations": [i["best_iteration"] for i in info],
                "share_of_unweighted_excess_auc_removed": 1 - (aw["auc"] - 0.5) / (c2st_nv - 0.5),
                "seconds": time.time() - t0,
            }
            t0 = time.time()
            if m == "logit" and codes_nv is None:
                codes_nv = _codes_nv(nv)
            pairs = _pair_heldout_pnv(m, cfg, xn, tn, kn, codes_nv)
            nested = _nested_weighted_c2st(m, cfg, xn, tn, kn, pairs, w, clip)
            del pairs
            rec["weighted_c2st_nested"] = nested | {
                "share_of_unweighted_excess_auc_removed": 1
                - (nested["auc"] - 0.5) / (c2st_nv - 0.5),
                "seconds": time.time() - t0,
            }
            log(
                f"design_check {m}: weighted C2ST {aw['auc']:.4f}, fold-nested "
                f"{nested['auc']:.4f}; calibration slope "
                f"{rec['calibration_slope_nonvisitors']['logistic_slope']:.3f}"
            )
        out["models"][m] = rec
        log(f"design_check {m}: max|z| {rec['max_abs_z']:.1f} passed={rec['passed']}")
    return out


def part_prognostic_balance(cfg) -> dict:
    """Out-of-fold prognostic score P(Y|X), fit without T, by arm."""
    d = load_main(["treatment", "visit"])
    t, y = d["treatment"], d["visit"]
    g = load_oof("g")
    return {
        name: A.balance_row(g if m is None else g[m], t if m is None else t[m])
        for name, m in (("all_rows", None), ("nonvisitors", y == 0), ("visitors", y == 1))
    }


def _strata_f6_f7() -> tuple[np.ndarray, int, dict]:
    codes = {}
    for f in ("f6", "f7"):
        _, codes[f] = np.unique(A.quantile_bins(load_f64(f)), return_inverse=True)
    cell = codes["f6"] * (int(codes["f7"].max()) + 1) + codes["f7"]
    _, cell = np.unique(cell, return_inverse=True)
    info = {f: int(codes[f].max()) + 1 for f in codes}
    return cell, int(cell.max()) + 1, info


def part_effects(cfg) -> dict:
    """The visit ITT and relative lift under every estimator, F, and S2."""
    d = load_main(["treatment", "visit", "fv_key"] + FEATURES)
    t, y, keys = d["treatment"], d["visit"], d["fv_key"]
    x = np.column_stack([d.pop(f) for f in FEATURES])
    nv = y == 0
    clip = tuple(cfg["propensity_clip"])
    r_grid = [float(r) for r in cfg["r_headline"]]
    p_nv = {m: load_oof(f) for m, f in P_NV_MODELS.items()}
    p_nv["const"] = np.full(t.size, t[nv].mean())
    strata, n_strata, bins = _strata_f6_f7()
    inp = R.Inputs(
        y=y,
        t=t,
        x_lin=x,
        mu0=load_oof("mu0"),
        mu1=load_oof("mu1"),
        g=load_oof("g"),
        p_all=load_oof("p_all"),
        p_nv=p_nv,
        strata=strata,
        n_strata=n_strata,
        clip=clip,
        r_grid=r_grid,
    )
    bucket = np.minimum(
        (A.hash_unit(keys, cfg["seed"] + 7) * N_BUCKETS).astype(np.int64), N_BUCKETS - 1
    )
    t0 = time.time()
    bs = E.bucket_sums(R.make_comp_fn(inp), y.size, bucket, N_BUCKETS, chunk=100_000)
    log(f"bucket sums in {time.time() - t0:.0f}s")
    names = R.estimator_names(inp)
    point = R.estimates(E.total_sums(bs), names)
    reps = cfg["bootstrap"]["headline_reps"]
    w = E.poisson_weights(reps, N_BUCKETS, cfg["seed"])
    boot = R.estimates(E.boot_sums(bs, w), names)
    out = {
        "settings": {
            "bootstrap": f"paired Poisson bootstrap, {reps} replicates, one Poisson(1) weight per "
            f"hash bucket of fv_key ({N_BUCKETS:,} buckets; a cluster bootstrap over feature-vector "
            "groups); nuisance predictions held fixed",
            "propensity_clip": clip,
            "poststrat_bins": bins | {"cells": n_strata},
            "r_grid": r_grid,
            "names": "dim; ht_085 (HT with p = 0.85); ht_<model> HT-design with p_nv from <model> "
            "(lgb = pre-registered LightGBM, logit = decile-dummy logistic, sens = less regularized "
            "LightGBM, const = constant non-visitor treated share); ht_<model>_r<r> its R2(c) "
            "correction at r; aipw_phat; aipw_085; cupac; lin; poststrat (f6 x f7 bins)",
        },
        "estimates": {},
    }
    for n in names:
        rec = {k: float(v) for k, v in point[n].items()}
        for k in ("itt", "rel"):
            rec[f"{k}_ci95"] = E.pct_ci(boot[n][k])
            rec[f"{k}_se_boot"] = float(np.std(boot[n][k], ddof=1))
        out["estimates"][n] = rec
    lin = E.lin_hc1(y, t, x)
    out["estimates"]["lin"]["itt_se_hc1"] = lin["se_hc1"]
    out["estimates"]["lin"]["check_itt_full_regression"] = lin["itt"]
    p1, p0 = y[t == 1].mean(), y[t == 0].mean()
    out["estimates"]["dim"]["itt_se_analytic"] = float(
        np.sqrt(p1 * (1 - p1) / (t == 1).sum() + p0 * (1 - p0) / (t == 0).sum())
    )
    # Headline: three lifts and their paired differences
    head = ["ht_lgb", "dim", R.ADJUSTED]
    out["headline_lifts"] = {n: out["estimates"][n] for n in head}
    diffs = {}
    pairs = [("ht_lgb", "dim"), ("ht_lgb", R.ADJUSTED), ("dim", R.ADJUSTED)]
    # Report-only: the r = 1 versions and the logistic design propensity against the rest
    pairs += [("ht_lgb_r1", R.ADJUSTED), ("ht_logit", R.ADJUSTED), ("ht_logit_r1", R.ADJUSTED)]
    pairs += [("ht_lgb", "ht_logit"), ("ht_logit", "dim")]
    for a, b in pairs:
        for k in ("rel", "itt"):
            v = boot[a][k] - boot[b][k]
            diffs[f"{a}_minus_{b}_{k}"] = {
                "point": float(point[a][k] - point[b][k]),
                "ci95": E.pct_ci(v),
            }
    out["paired_differences"] = diffs
    # Footprint share F, four versions per propensity model
    den_point = point["dim"]["itt"] - point[R.ADJUSTED]["itt"]
    den_boot = boot["dim"]["itt"] - boot[R.ADJUSTED]["itt"]
    den_ci = E.pct_ci(den_boot)
    fs = {}
    for m in p_nv:
        for v in [f"ht_{m}", *[f"ht_{m}_r{r:g}" for r in r_grid]]:
            fp, _ = R.footprint_share(point, v)
            fb, _ = R.footprint_share(boot, v)
            fs[v] = {"point": float(fp), "ci95": E.pct_ci(fb), "model": m}
    out["F"] = {"denominator_itt": {"point": float(den_point), "ci95": den_ci}, "versions": fs}
    # Which F is quoted (A1.6) and its reading (A2, A1.7)
    checks = read_json(AUDIT_JSON).get("design_check", {}).get("models", {})
    passed = {m: bool(checks.get(m, {}).get("passed", False)) for m in ("lgb", "logit")}
    pool = [v for v, r in fs.items() if r["model"] in passed and passed[r["model"]]]
    labelled = not pool
    if labelled:
        pool = [v for v, r in fs.items() if r["model"] in ("lgb", "logit")]
    quoted = min(pool, key=lambda v: fs[v]["point"])
    null_name = "ht_const" + quoted[len("ht_" + fs[quoted]["model"]) :]
    reading = R.read_f(
        fs[quoted]["point"], fs[quoted]["ci95"], den_ci, not labelled, fs[null_name]["point"]
    )
    out["F"]["quoted"] = {
        "version": quoted,
        "point": fs[quoted]["point"],
        "ci95": fs[quoted]["ci95"],
        "balance_check_passed": passed,
        "labelled_design_correction_incomplete": labelled,
        "F_null_same_version": fs[null_name]["point"],
        **reading,
    }
    # S2: CI widths of the ITT relative to the difference in means
    wd = out["estimates"]["dim"]["itt_ci95"][1] - out["estimates"]["dim"]["itt_ci95"][0]
    out["s2_ci_width_ratio_vs_dim"] = {
        n: (out["estimates"][n]["itt_ci95"][1] - out["estimates"][n]["itt_ci95"][0]) / wd
        for n in ("ht_lgb", "ht_085", "cupac", "lin", R.ADJUSTED, "aipw_085", "poststrat")
    }
    q = out["F"]["quoted"]
    log(f"F quoted {q['version']} = {q['point']:.3f} {q['ci95']}: {q['reading']}")
    return out


def part_footprint(cfg) -> dict:
    """Slope of logit p(x) - logit(0.85) on log[(1 - mu0)/(1 - mu1)]."""
    keys = load_main(["fv_key"])["fv_key"]
    lx, gx = R.footprint_xy(load_oof("p_all"), load_oof("mu0"), load_oof("mu1"))
    bucket = np.minimum(
        (A.hash_unit(keys, cfg["seed"] + 7) * N_BUCKETS).astype(np.int64), N_BUCKETS - 1
    )

    def comp(sl):
        g, l_ = gx[sl], lx[sl]
        return {"fp_n": np.ones(g.size), "fp_g": g, "fp_l": l_, "fp_gl": g * l_, "fp_gg": g * g}

    bs = E.bucket_sums(comp, gx.size, bucket, N_BUCKETS)
    slope = float(R.slope_from_sums(E.total_sums(bs)))
    reps = cfg["bootstrap"]["headline_reps"]
    sb = R.slope_from_sums(E.boot_sums(bs, E.poisson_weights(reps, N_BUCKETS, cfg["seed"] + 1)))
    log(f"footprint slope {slope:.3f} {E.pct_ci(sb)}")
    return {
        "x": "G = log[(1 - mu0(x)) / (1 - mu1(x))], out-of-fold outcome models",
        "y": "L = logit p(x) - logit(0.85), out-of-fold all-rows propensity",
        "slope": slope,
        "slope_ci95": E.pct_ci(sb),
        "bootstrap": f"{reps} replicates over {N_BUCKETS:,} fv_key hash buckets",
        "binned": R.binned_footprint(lx, gx, bins=20),
        "note": "Supporting evidence only: pooled tests that differ in both arm ratio and effect "
        "could also produce a slope.",
    }


def _ht_parts(t, y, p):
    a = t * y / p
    b = (1 - t) * y / (1 - p)
    return a, b


def _ratio_se(a, b) -> tuple[float, float, float, float]:
    """ITT = mean(a - b), relative = mean(a)/mean(b) - 1, with delta-method SEs."""
    n = a.size
    ma, mb = a.mean(), b.mean()
    va, vb = a.var(ddof=1) / n, b.var(ddof=1) / n
    cab = np.cov(a, b)[0, 1] / n
    itt_se = float(np.sqrt(va + vb - 2 * cab))
    rel_se = float(np.sqrt(va / mb**2 + ma**2 * vb / mb**4 - 2 * ma * cab / mb**3))
    return float(ma - mb), itt_se, float(ma / mb - 1), rel_se


def part_blocks(cfg) -> dict:
    """Exploratory (A4): arm ratio and lifts by adjacent pairs of the file's arm-pure blocks."""
    d = load_main(["treatment", "visit"])
    t, y = d["treatment"].astype(np.float64), d["visit"].astype(np.float64)
    p = np.clip(load_oof("p_nv_lgb"), *cfg["propensity_clip"])
    starts, ends = A.arm_runs(d["treatment"])
    out = {
        "label": "Exploratory (PREREGISTRATION.md, Amendment 1, A4); never primary.",
        "pairings": {},
    }
    for name, first in (("treated_then_control", 1), ("control_then_treated", 0)):
        pairs, used = [], np.zeros(len(starts), bool)
        for i in range(len(starts) - 1):
            if int(t[starts[i]]) == first and not used[i] and not used[i + 1]:
                used[i] = used[i + 1] = True
                sl = slice(starts[i], ends[i + 1])
                ts, ys, ps = t[sl], y[sl], p[sl]
                n, n1 = ts.size, ts.sum()
                share = n1 / n
                z = (share - 0.85) / np.sqrt(0.85 * 0.15 / n)
                dim_a, dim_b = ts * ys * n / n1, (1 - ts) * ys * n / (n - n1)
                rec = {
                    "blocks": [i, i + 1],
                    "rows": int(n),
                    "treated_share": float(share),
                    "z_vs_085": float(z),
                }
                for tag, (a, b) in (("dim", (dim_a, dim_b)), ("ht_lgb", _ht_parts(ts, ys, ps))):
                    itt, itt_se, rel, rel_se = _ratio_se(a, b)
                    rec[tag] = {"itt": itt, "itt_se": itt_se, "rel": rel, "rel_se": rel_se}
                pairs.append(rec)
        rows = np.array([r["rows"] for r in pairs], dtype=np.float64)
        wts = rows / rows.sum()
        comb = {}
        for tag in ("dim", "ht_lgb"):
            for k in ("itt", "rel"):
                v = np.array([r[tag][k] for r in pairs])
                se = np.array([r[tag][f"{k}_se"] for r in pairs])
                comb[f"{tag}_{k}"] = {
                    "value": float((wts * v).sum()),
                    "se": float(np.sqrt((wts**2 * se**2).sum())),
                }
        unpaired = [i for i in range(len(starts)) if not used[i]]
        out["pairings"][name] = {
            "pairs": pairs,
            "row_weighted_combination": comb,
            "unpaired_blocks": unpaired,
            "unpaired_rows": int(sum(ends[i] - starts[i] for i in unpaired)),
        }
    return out


PARTS = {
    "precheck": part_precheck,
    "balance": part_balance,
    "row_order": part_row_order,
    "duplicates": part_duplicates,
    "s1": part_s1,
    "c2st": part_c2st,
    "nuisances": part_nuisances,
    "design_check": part_design_check,
    "prognostic_balance": part_prognostic_balance,
    "effects": part_effects,
    "footprint": part_footprint,
    "blocks": part_blocks,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--parts", default="all", help=f"comma list of {list(PARTS)}, or all, day1, day2"
    )
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    named = {"all": DAY1_PARTS + DAY2_PARTS, "day1": DAY1_PARTS, "day2": DAY2_PARTS}
    parts = named.get(args.parts) or [p.strip() for p in args.parts.split(",")]
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        print(f"Unknown parts {unknown}", file=sys.stderr)
        return 2
    for p in parts:
        t0 = time.time()
        log(f"part {p} ...")
        res = PARTS[p](cfg)
        update_json(AUDIT_JSON, p, res)
        log(f"part {p} done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
