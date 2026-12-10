#!/usr/bin/env python
"""Training-side pipeline, Day 2 parts: the grouped split and the nuisance models.

- ``split``: assigns every row to fit / validation / evaluation by its float64
  feature-vector key (ceu.splits), writes data/splits/ and the evaluation-ID hash to
  results/manifest.json, and the split profile to results/splits.json.
- ``nuisances``: fits p_nv, mu0, mu1, e, e_minus, a_hat and p_all on the fit rows with
  early stopping on the validation rows of the same population, saves them under
  data/models/, and logs validation AUC and log-loss to results/nuisances.json. p_nv_logit
  is the pre-registered cross-check of p_nv: an unpenalized logistic regression on decile
  dummies of the exact float64 features, bins learned on the fit rows (report-only).

Each model is fit by its own function that loads an explicit column list: the reach
model e never loads `visit` or `conversion`, and e_minus and p_nv read `visit` only to
filter rows. No outcome or exposure column ever enters a feature matrix.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import hashlib
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from ceu import audit as A
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.data import FEATURES, features_f64_path, parquet_path
from ceu.io import read_json, update_json, write_json
from ceu.nuisance import (
    apply_decile_bins,
    fit_decile_bins,
    fit_lgb,
    fit_logistic_deciles,
    predict_logistic_deciles,
)
from ceu.splits import EVAL, FIT, VAL, assign_split, straddling_groups

SPLITS = path("data/splits")
MODELS = path("data/models")
NUIS_JSON = RESULTS / "nuisances.json"

# Explicit column lists: what each model's loader may read (tests/test_leakage.py).
COLUMNS = {
    "p_nv": FEATURES + ["treatment", "visit"],  # visit: row filter only
    "mu0": FEATURES + ["treatment", "visit"],
    "mu1": FEATURES + ["treatment", "visit"],
    "e": FEATURES + ["treatment", "exposure"],  # never visit or conversion
    "e_minus": FEATURES + ["treatment", "exposure", "visit"],  # visit: row filter only
    "a_hat": FEATURES + ["treatment", "exposure", "visit"],  # visit: row filter only
    "p_all": FEATURES + ["treatment"],
    # features read as exact float64 values (bins as in A5.3); visit: row filter only
    "p_nv_logit": FEATURES + ["treatment", "visit"],
}
# (label column, population rule, LightGBM spec name)
MODEL_SPECS = {
    "p_nv": ("treatment", "non-visitors, both arms", "propensity_nv"),
    "mu0": ("visit", "controls", "default"),
    "mu1": ("visit", "treated", "default"),
    "e": ("exposure", "treated", "default"),
    "e_minus": ("exposure", "treated non-visitors", "default"),
    "a_hat": ("exposure", "treated visitors", "default"),
    "p_all": ("treatment", "all rows", "default"),
    "p_nv_logit": ("treatment", "non-visitors, both arms", "logistic_deciles"),
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(cols: list[str]) -> dict[str, np.ndarray]:
    table = pq.read_table(parquet_path(), columns=cols)
    return {c: table.column(c).to_numpy() for c in cols}


def part_split(cfg) -> None:
    s = cfg["split"]
    d = load(["row_id", "fv_key", "treatment", "visit"])
    split = assign_split(d["fv_key"], s["salt"], s["eval_share"], s["val_share_of_train"])
    SPLITS.mkdir(parents=True, exist_ok=True)
    np.save(SPLITS / "split.npy", split)
    ids = {}
    for name, code in (("fit", FIT), ("val", VAL), ("eval", EVAL)):
        ids[name] = np.sort(d["row_id"][split == code]).astype(np.int32)
        np.save(SPLITS / f"{name}_ids.npy", ids[name])
    t, y = d["treatment"].astype(bool), d["visit"].astype(bool)
    cells = {"T1Y1": t & y, "T1Y0": t & ~y, "T0Y1": ~t & y, "T0Y0": ~t & ~y}
    prof = {
        "rule": "fv_key -> evaluation if hash_unit(key, salt) < eval_share; training keys -> "
        "validation if hash_unit(key, salt + 1) < val_share_of_train (ceu.splits)",
        "salt": s["salt"],
        "rows": {n: int(v.size) for n, v in ids.items()},
        "share_of_rows": {n: v.size / t.size for n, v in ids.items()},
        "groups_straddling_splits": straddling_groups(d["fv_key"], split),
        "cell_shares_pct": {
            "file": {c: 100 * float(m.mean()) for c, m in cells.items()},
            **{
                n: {c: 100 * float(m[split == code].mean()) for c, m in cells.items()}
                for n, code in (("fit", FIT), ("val", VAL), ("eval", EVAL))
            },
        },
        "eval_controls": int((~t & (split == EVAL)).sum()),
    }
    write_json(prof, RESULTS / "splits.json")
    update_json(
        RESULTS / "manifest.json",
        "splits",
        {
            "eval_ids.npy": {
                "sha256": sha256(SPLITS / "eval_ids.npy"),
                "rows": int(ids["eval"].size),
            },
            "split.npy": {"sha256": sha256(SPLITS / "split.npy")},
        },
    )
    log(f"split: {prof['rows']}; straddling groups {prof['groups_straddling_splits']}")


def population(name: str, d: dict) -> np.ndarray:
    t = d["treatment"].astype(bool)
    if name in ("p_nv", "p_nv_logit"):
        return d["visit"] == 0
    if name == "mu0":
        return ~t
    if name in ("mu1", "e"):
        return t
    if name == "e_minus":
        return t & (d["visit"] == 0)
    if name == "a_hat":
        return t & (d["visit"] == 1)
    return np.ones(t.size, bool)


def validation_record(cfg, name: str, y_fit: np.ndarray, yv: np.ndarray, pv: np.ndarray) -> dict:
    """Validation AUC and log-loss next to the constant model; range, clip rate and
    calibration bins for the design propensities."""
    rec = {
        "validation_auc": A.auc_delong(yv, pv)["auc"],
        "validation_logloss": A.log_loss(yv, pv),
        "validation_logloss_constant": A.log_loss(yv, np.full(yv.size, y_fit.mean())),
        "validation_label_rate": float(yv.mean()),
        "validation_mean_prediction": float(pv.mean()),
    }
    if name in ("p_nv", "p_nv_logit"):
        clip = cfg["propensity_clip"]
        rec["validation_range"] = [float(pv.min()), float(pv.max())]
        rec["validation_clip_rate"] = float(((pv < clip[0]) | (pv > clip[1])).mean())
        edges = np.unique(np.quantile(pv, np.linspace(0, 1, 11)[1:-1]))
        b = np.searchsorted(edges, pv, side="right")
        rec["validation_calibration"] = [
            {
                "n": int((b == i).sum()),
                "mean_pred": float(pv[b == i].mean()),
                "share_treated": float(yv[b == i].mean()),
            }
            for i in np.unique(b)
        ]
    return rec


def fit_one(cfg, name: str, split: np.ndarray) -> dict:
    """Fit one LightGBM nuisance model. Loads only COLUMNS[name]; features are f0-f11 only."""
    label_col, pop_desc, spec_name = MODEL_SPECS[name]
    if spec_name == "logistic_deciles":
        return fit_logistic(cfg, name, split)
    d = load(COLUMNS[name])
    x = np.column_stack([d[f] for f in FEATURES])
    pop = population(name, d)
    label = d[label_col].astype(np.int8)
    fit, val = pop & (split == FIT), pop & (split == VAL)
    t0 = time.time()
    booster = fit_lgb(
        x[fit],
        label[fit],
        x[val],
        label[val],
        cfg["lightgbm"][spec_name],
        cfg["threads"],
        cfg["seed"],
        feature_names=FEATURES,
    )
    assert booster.feature_name() == FEATURES
    pv = booster.predict(x[val], num_iteration=booster.best_iteration)
    MODELS.mkdir(parents=True, exist_ok=True)
    mfile = MODELS / f"{name}.txt"
    booster.save_model(str(mfile), num_iteration=booster.best_iteration)
    rec = {
        "label": label_col,
        "population": pop_desc,
        "settings": spec_name,
        "fit_rows": int(fit.sum()),
        "validation_rows": int(val.sum()),
        "best_iteration": int(booster.best_iteration),
        **validation_record(cfg, name, label[fit], label[val], pv),
        "feature_names": booster.feature_name(),
        "columns_loaded": COLUMNS[name],
        "model_sha256": sha256(mfile),
        "seconds": time.time() - t0,
    }
    log(
        f"{name}: best_iteration {rec['best_iteration']}, val AUC {rec['validation_auc']:.4f}, "
        f"log-loss {rec['validation_logloss']:.5f} vs {rec['validation_logloss_constant']:.5f}"
    )
    return rec


def fit_logistic(cfg, name: str, split: np.ndarray) -> dict:
    """The decile-dummy logistic cross-check of p_nv (PREREGISTRATION.md, section 2; A1.3).

    Features are the exact float64 values; bins are learned on all fit rows and applied
    to the validation rows. Unpenalized, so no early stopping is needed.
    """
    label_col, pop_desc, _ = MODEL_SPECS[name]
    flags = [c for c in COLUMNS[name] if c not in FEATURES]
    d = load(flags)
    table = pq.read_table(features_f64_path(), columns=FEATURES)
    x = np.column_stack([table.column(f).to_numpy() for f in FEATURES])
    del table
    pop = population(name, d)
    label = d[label_col].astype(np.int8)
    fit, val = pop & (split == FIT), pop & (split == VAL)
    t0 = time.time()
    specs = fit_decile_bins(x[split == FIT])
    codes_fit, sizes = apply_decile_bins(x[fit], specs)
    model = fit_logistic_deciles(codes_fit, sizes, label[fit])
    codes_val, _ = apply_decile_bins(x[val], specs)
    pv = predict_logistic_deciles(model, codes_val, sizes)
    MODELS.mkdir(parents=True, exist_ok=True)
    mfile = MODELS / f"{name}.npz"
    np.savez(
        mfile,
        coef=model.coef_.ravel(),
        intercept=model.intercept_,
        sizes=np.asarray(sizes),
        **{f"edges_{f}": s["edges"] for f, s in zip(FEATURES, specs, strict=True)},
        **{f"heavy_{f}": s["heavy"] for f, s in zip(FEATURES, specs, strict=True)},
    )
    rec = {
        "label": label_col,
        "population": pop_desc,
        "settings": "unpenalized logistic regression on decile dummies of the exact float64 "
        "features (bins learned on all fit rows; a point mass holding at least 1% of them "
        "gets its own bin)",
        "fit_rows": int(fit.sum()),
        "validation_rows": int(val.sum()),
        "n_iter": int(model.n_iter_[0]),
        "dummy_columns": int(sum(sizes) - len(sizes)),
        **validation_record(cfg, name, label[fit], label[val], pv),
        "feature_names": FEATURES,
        "columns_loaded": COLUMNS[name],
        "model_sha256": sha256(mfile),
        "seconds": time.time() - t0,
    }
    log(
        f"{name}: n_iter {rec['n_iter']}, val AUC {rec['validation_auc']:.4f}, "
        f"log-loss {rec['validation_logloss']:.5f} vs {rec['validation_logloss_constant']:.5f}"
    )
    return rec


def part_nuisances(cfg, names: list[str]) -> None:
    split = np.load(SPLITS / "split.npy")
    for name in names:
        rec = fit_one(cfg, name, split)
        update_json(NUIS_JSON, name, rec)
    man = read_json(RESULTS / "manifest.json")
    man["models"] = {
        n: read_json(NUIS_JSON)[n]["model_sha256"] for n in MODEL_SPECS if n in read_json(NUIS_JSON)
    }
    write_json(man, RESULTS / "manifest.json")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", default="split,nuisances")
    ap.add_argument("--models", default=",".join(MODEL_SPECS))
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    parts = [p.strip() for p in args.parts.split(",")]
    if "split" in parts:
        part_split(cfg)
    if "nuisances" in parts:
        part_nuisances(cfg, [m.strip() for m in args.models.split(",")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
