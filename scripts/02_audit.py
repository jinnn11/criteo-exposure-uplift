#!/usr/bin/env python
"""Result 0 audit on the released file (writes results/audit.json, one key per part).

Day 1 parts (descriptive): precheck, balance, row_order, duplicates, s1, c2st.
Each part reads only the columns it needs and updates its own key of
results/audit.json, so parts can be run separately and re-run safely. The C2ST
caches per-fold predictions under data/audit_cache/ (audit-only; the policy
pipeline never reads it).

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
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.contract import cell_counts
from ceu.data import FEATURES, features_f64_path, fv_hash, parquet_path
from ceu.io import update_json

AUDIT_JSON = RESULTS / "audit.json"
CACHE = path("data/audit_cache")
DAY1_PARTS = ["precheck", "balance", "row_order", "duplicates", "s1", "c2st"]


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


PARTS = {
    "precheck": part_precheck,
    "balance": part_balance,
    "row_order": part_row_order,
    "duplicates": part_duplicates,
    "s1": part_s1,
    "c2st": part_c2st,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", default="all", help=f"comma list of {list(PARTS)} or 'all'")
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    parts = DAY1_PARTS if args.parts == "all" else [p.strip() for p in args.parts.split(",")]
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
