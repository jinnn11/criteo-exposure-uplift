#!/usr/bin/env python
"""Training-side pipeline: the grouped split, the nuisance models, the learners, and the
one-time scoring of the evaluation set.

- ``split``: assigns every row to fit / validation / evaluation by its float64
  feature-vector key (ceu.splits), writes data/splits/ and the evaluation-ID hash to
  results/manifest.json, and the split profile to results/splits.json. In a data/
  directory without a split (a fresh clone), it first moves an earlier run's scoring and
  evaluation records to results/manifest.json -> previous_runs, so the fresh run keeps its
  own "scored once" record.
- ``nuisances``: fits p_nv, mu0, mu1, e, e_minus, a_hat and p_all on the fit rows with
  early stopping on the validation rows of the same population, saves them under
  data/models/, and logs validation AUC and log-loss to results/nuisances.json. p_nv_logit
  is the pre-registered cross-check of p_nv: an unpenalized logistic regression on decile
  dummies of the exact float64 features, bins learned on the fit rows (report-only).

- ``learners``: the 2-fold cross-fitted training nuisances of the DR pseudo-outcomes
  (m0_cf, m1_cf, e_cf, p_nv_cf), the S-learner (P5), the X-learner (P7), the DR-learner
  (P8), and the validation scores of P0-P8 (data/scores/val_scores.parquet).
- ``tau``: after ``04_select.py --stage itt`` has picked ITT*, the floors of P9, the
  DR-Wald learner (P10), and the validation scores of P9-P11.
- ``score``: after ``04_select.py --stage tau`` has completed results/selection.json,
  scores the evaluation set once (data/scores/eval_scores.parquet, SHA-256 in
  results/manifest.json). It reads the evaluation rows' features and row IDs only, and
  refuses to overwrite an existing score file unless ``--rescore`` is given, which is
  then logged in the manifest.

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
from datetime import UTC, datetime

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ceu import audit as A
from ceu import learners as L
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.data import FEATURES, features_f64_path, parquet_path
from ceu.io import read_json, update_json, write_json
from ceu.nuisance import (
    apply_decile_bins,
    fit_decile_bins,
    fit_lgb,
    fit_logistic_deciles,
    predict_logistic_deciles,
    predict_logistic_saved,
)
from ceu.policy_eval import tie_break_key
from ceu.provenance import archive_previous_run, git_state
from ceu.splits import EVAL, FIT, VAL, assign_split, straddling_groups

SPLITS = path("data/splits")
MODELS = path("data/models")
CF_MODELS = MODELS / "cf"
LEARNER_CACHE = path("data/learner_cache")
SCORES = path("data/scores")
VAL_SCORES = SCORES / "val_scores.parquet"
EVAL_SCORES = SCORES / "eval_scores.parquet"
NUIS_JSON = RESULTS / "nuisances.json"
LEARN_JSON = RESULTS / "learners.json"
SELECTION = RESULTS / "selection.json"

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


# Step 3: the learners. Column lists per loader, as for the nuisance models above.
LEARNER_COLUMNS = {
    # 2-fold cross-fitted training nuisances of the P8/P10 pseudo-outcomes
    "m0_cf": FEATURES + ["treatment", "visit"],
    "m1_cf": FEATURES + ["treatment", "visit"],
    "e_cf": FEATURES + ["treatment", "exposure"],  # never visit or conversion
    "p_nv_cf": FEATURES + ["treatment", "visit"],  # visit: row filter only
    "s_learner": FEATURES + ["treatment", "visit"],  # treatment is P5's 13th input
    "x_learner": FEATURES + ["treatment", "visit"],
    "dr_learner": FEATURES + ["treatment", "visit"],
    "dr_wald": FEATURES + ["treatment", "visit", "exposure"],
}
# Scoring reads features and row IDs only: no assignment, exposure or outcome column.
SCORE_COLUMNS = ["row_id", *FEATURES]
# name -> (label, population, LightGBM spec, Step 2 model with the same label and population)
CF_SPECS = {
    "m0_cf": ("visit", "controls", "default", "mu0"),
    "m1_cf": ("visit", "treated", "default", "mu1"),
    "e_cf": ("exposure", "treated", "default", "e"),
    "p_nv_cf": ("treatment", "non-visitors, both arms", "propensity_nv", "p_nv"),
}
# Step 2 nuisance models stored with the scores (L.NUISANCE_COLUMNS; p_nv_logit separately)
LGB_NUISANCES = ["p_nv", "p_all", "mu0", "mu1", "e", "e_minus", "a_hat"]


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
    man_path = RESULTS / "manifest.json"
    if not (SPLITS / "split.npy").exists() and man_path.exists():
        # A fresh data/ directory: earlier scoring records belong to the run before it.
        man = read_json(man_path)
        if archive_previous_run(man, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")):
            write_json(man, man_path)
            log("fresh split: earlier scoring and evaluation records moved to previous_runs")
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


# ---------------------------------------------------------------------------
# Step 3: learners, the tau_c learner, validation scores and the evaluation scores
# ---------------------------------------------------------------------------
class Models:
    """Saved boosters, loaded once; ITT and tau_c scores of every policy on given rows."""

    def __init__(self) -> None:
        import lightgbm as lgb

        self._lgb = lgb
        self._cache: dict = {}

    def booster(self, name: str):
        if name not in self._cache:
            self._cache[name] = self._lgb.Booster(model_file=str(MODELS / f"{name}.txt"))
        return self._cache[name]

    def predict(self, name: str, x: np.ndarray) -> np.ndarray:
        return L.predict(self.booster(name), x)

    def itt(self, pid: str, x: np.ndarray, nuis: dict | None = None) -> np.ndarray:
        """ITT score of P5-P8 on the rows of x (nuis may hold mu0 and mu1 already)."""
        nuis = nuis or {}
        if pid == "P5":
            return L.s_learner_effect(self.booster("s_learner"), x)
        if pid == "P6":
            mu1 = nuis.get("mu1")
            mu0 = nuis.get("mu0")
            mu1 = self.predict("mu1", x) if mu1 is None else mu1
            mu0 = self.predict("mu0", x) if mu0 is None else mu0
            return mu1 - mu0
        if pid == "P7":
            g = read_json(LEARN_JSON)["x_learner"]["g"]
            return L.x_combine(self.predict("x_tau0", x), self.predict("x_tau1", x), g)
        if pid == "P8":
            return self.predict("dr_learner", x)
        raise ValueError(pid)


def save_booster(booster, name: str, directory=MODELS) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    mfile = directory / f"{name}.txt"
    booster.save_model(str(mfile), num_iteration=booster.best_iteration)
    return {"file": str(mfile.relative_to(path("."))), "sha256": sha256(mfile)}


def es_score(booster) -> dict:
    """Best early-stopping score(s) on the validation rows."""
    return {k: float(v) for k, v in booster.best_score["valid_0"].items()}


def features_of(d: dict) -> np.ndarray:
    return np.column_stack([d[f] for f in FEATURES])


def cached(name: str, settings: dict) -> bool:
    """True if the learner's cached record exists and was made with these settings."""
    if not LEARN_JSON.exists():
        return False
    rec = read_json(LEARN_JSON).get(name)
    return rec is not None and rec.get("settings") == settings


def record(name: str, rec: dict) -> None:
    update_json(LEARN_JSON, name, rec)
    man = read_json(RESULTS / "manifest.json")
    learned = read_json(LEARN_JSON)
    man["learner_models"] = {
        f"{n}/{m['file']}": m["sha256"]
        for n, r in learned.items()
        if not n.startswith("_")
        for m in r.get("models", [])
    }
    write_json(man, RESULTS / "manifest.json")


def crossfit_nuisance(cfg, name: str, split: np.ndarray, fold: np.ndarray) -> None:
    """2-fold cross-fitted training nuisance: out-of-fold predictions for the fit rows,
    the two folds' average for the validation rows (cached under data/learner_cache/)."""
    label_col, pop_desc, spec_name, base = CF_SPECS[name]
    spec = cfg["lightgbm"][spec_name]
    settings = {"spec": spec, "salt": cfg["learners"]["crossfit_salt"], "seed": cfg["seed"]}
    out_fit, out_val = LEARNER_CACHE / f"{name}_fit.npy", LEARNER_CACHE / f"{name}_val.npy"
    if cached(name, settings) and out_fit.exists() and out_val.exists():
        log(f"{name}: cached")
        return
    t0 = time.time()
    d = load(LEARNER_COLUMNS[name])
    x = features_of(d)
    pop = population(base, d)
    label = d[label_col].astype(np.int8)
    f, v = split == FIT, split == VAL
    oof, new, models, info = L.crossfit_two_fold(
        x[f],
        label[f],
        fold[f],
        pop[f],
        x[v & pop],
        label[v & pop],
        spec,
        cfg["threads"],
        cfg["seed"],
        x_new=x[v],
        feature_names=FEATURES,
    )
    LEARNER_CACHE.mkdir(parents=True, exist_ok=True)
    np.save(out_fit, oof)
    np.save(out_val, new)
    saved = []
    for k, booster in enumerate(models):
        assert booster.feature_name() == FEATURES
        info[k]["validation_score"] = es_score(booster)
        saved.append(save_booster(booster, f"{name}_fold{k}", CF_MODELS))
    record(
        name,
        {
            "label": label_col,
            "population": pop_desc,
            "role": "training nuisance of the P8/P10 pseudo-outcomes, 2-fold cross-fitted "
            "on the fit rows (validation rows get the two folds' average)",
            "settings": settings,
            "spec_name": spec_name,
            "folds": info,
            "feature_names": FEATURES,
            "columns_loaded": LEARNER_COLUMNS[name],
            "models": saved,
            "seconds": time.time() - t0,
        },
    )
    log(f"{name}: best iterations {[r['best_iteration'] for r in info]}")


def cf_arrays(name: str) -> tuple[np.ndarray, np.ndarray]:
    return np.load(LEARNER_CACHE / f"{name}_fit.npy"), np.load(LEARNER_CACHE / f"{name}_val.npy")


def fit_s(cfg, split: np.ndarray) -> None:
    spec = cfg["lightgbm"]["default"]
    settings = {"spec": spec, "seed": cfg["seed"]}
    if cached("s_learner", settings) and (MODELS / "s_learner.txt").exists():
        log("s_learner: cached")
        return
    t0 = time.time()
    d = load(LEARNER_COLUMNS["s_learner"])
    x, t, y = features_of(d), d["treatment"], d["visit"].astype(np.int8)
    f, v = split == FIT, split == VAL
    booster = L.fit_s_learner(
        x[f], t[f], y[f], x[v], t[v], y[v], spec, cfg["threads"], cfg["seed"], FEATURES
    )
    names = booster.feature_name()
    assert names == [*FEATURES, "treatment"]
    imp_split = booster.feature_importance("split", iteration=booster.best_iteration)
    imp_gain = booster.feature_importance("gain", iteration=booster.best_iteration)
    rec = {
        "label": "visit",
        "population": "fit rows of both arms; inputs [X, T]",
        "settings": settings,
        "fit_rows": int(f.sum()),
        "validation_rows": int(v.sum()),
        "best_iteration": int(booster.best_iteration),
        "validation_score": es_score(booster),
        "treatment_splits": int(imp_split[-1]),
        "treatment_gain_share": float(imp_gain[-1] / imp_gain.sum()),
        "feature_names": names,
        "columns_loaded": LEARNER_COLUMNS["s_learner"],
        "models": [save_booster(booster, "s_learner")],
        "seconds": time.time() - t0,
    }
    record("s_learner", rec)
    log(
        f"s_learner: best_iteration {rec['best_iteration']}, splits on T "
        f"{rec['treatment_splits']}, gain share of T {rec['treatment_gain_share']:.4f}"
    )


def fit_x(cfg, split: np.ndarray) -> None:
    spec = cfg["lightgbm"]["pseudo_outcome"]
    settings = {"spec": spec, "seed": cfg["seed"], "stage1": ["mu0", "mu1"]}
    if cached("x_learner", settings) and (MODELS / "x_tau1.txt").exists():
        log("x_learner: cached")
        return
    t0 = time.time()
    d = load(LEARNER_COLUMNS["x_learner"])
    x, t, y = features_of(d), d["treatment"], d["visit"].astype(np.int8)
    f, v = split == FIT, split == VAL
    m = Models()
    mu0_f, mu1_f = m.predict("mu0", x[f]), m.predict("mu1", x[f])
    mu0_v, mu1_v = m.predict("mu0", x[v]), m.predict("mu1", x[v])
    tau0, tau1 = L.fit_x_learner(
        x[f],
        t[f],
        y[f],
        mu0_f,
        mu1_f,
        x[v],
        t[v],
        y[v],
        mu0_v,
        mu1_v,
        spec,
        cfg["threads"],
        cfg["seed"],
        FEATURES,
    )
    g = float(t[f].mean())
    rec = {
        "label": "imputed effects: Y - mu0(x) on treated rows (tau1), mu1(x) - Y on control rows "
        "(tau0); mu0 and mu1 are the Step 2 outcome models (P1, P3)",
        "population": "fit rows, one model per arm",
        "settings": settings,
        "g": g,
        "g_rule": "treated share of the fit rows; score = g tau0(x) + (1 - g) tau1(x)",
        "fit_rows": {"tau0": int((f & (t == 0)).sum()), "tau1": int((f & (t == 1)).sum())},
        "best_iteration": {"tau0": int(tau0.best_iteration), "tau1": int(tau1.best_iteration)},
        "validation_score": {"tau0": es_score(tau0), "tau1": es_score(tau1)},
        "feature_names": tau1.feature_name(),
        "columns_loaded": LEARNER_COLUMNS["x_learner"],
        "models": [save_booster(tau0, "x_tau0"), save_booster(tau1, "x_tau1")],
        "seconds": time.time() - t0,
    }
    assert tau0.feature_name() == FEATURES and tau1.feature_name() == FEATURES
    record("x_learner", rec)
    log(f"x_learner: best iterations {rec['best_iteration']}, g = {g:.6f}")


def fit_dr(cfg, split: np.ndarray) -> None:
    spec = cfg["lightgbm"]["pseudo_outcome"]
    clip = tuple(cfg["propensity_clip"])
    settings = {"spec": spec, "seed": cfg["seed"], "nuisances": ["m0_cf", "m1_cf", "p_nv_cf"]}
    if cached("dr_learner", settings) and (MODELS / "dr_learner.txt").exists():
        log("dr_learner: cached")
        return
    t0 = time.time()
    d = load(LEARNER_COLUMNS["dr_learner"])
    x, t, y = features_of(d), d["treatment"], d["visit"]
    f, v = split == FIT, split == VAL
    (m0_f, m0_v), (m1_f, m1_v) = cf_arrays("m0_cf"), cf_arrays("m1_cf")
    p_f, p_v = (np.clip(a, *clip) for a in cf_arrays("p_nv_cf"))
    g_f = L.aipw_pseudo_outcome(y[f], t[f], m0_f, m1_f, p_f)
    g_v = L.aipw_pseudo_outcome(y[v], t[v], m0_v, m1_v, p_v)
    booster = fit_lgb(x[f], g_f, x[v], g_v, spec, cfg["threads"], cfg["seed"], FEATURES)
    assert booster.feature_name() == FEATURES
    rec = {
        "label": "AIPW pseudo-outcome Gamma^Y with 2-fold cross-fitted m0_cf, m1_cf and p_nv_cf "
        "(clipped to the propensity clip)",
        "population": "fit rows of both arms",
        "settings": settings,
        "fit_rows": int(f.sum()),
        "validation_rows": int(v.sum()),
        "pseudo_outcome_mean": {"fit": float(g_f.mean()), "validation": float(g_v.mean())},
        "pseudo_outcome_sd": {"fit": float(g_f.std()), "validation": float(g_v.std())},
        "best_iteration": int(booster.best_iteration),
        "validation_score": es_score(booster),
        "feature_names": booster.feature_name(),
        "columns_loaded": LEARNER_COLUMNS["dr_learner"],
        "models": [save_booster(booster, "dr_learner")],
        "seconds": time.time() - t0,
    }
    record("dr_learner", rec)
    log(f"dr_learner: best_iteration {rec['best_iteration']}")


def load_scoring_rows(code: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row IDs, float32 features and exact float64 features of one split, in row order.

    Reads SCORE_COLUMNS from the main file and the twelve features from the float64
    file: no assignment, exposure or outcome column.
    """
    split = np.load(SPLITS / "split.npy")
    rows = split == code
    d = load(SCORE_COLUMNS)
    row_id = d["row_id"][rows]
    assert np.all(np.diff(row_id) > 0), "rows must be in row-ID order"
    x = np.column_stack([d[f][rows] for f in FEATURES])
    del d
    t64 = pq.read_table(features_f64_path(), columns=FEATURES)
    x64 = np.column_stack([t64.column(f).to_numpy()[rows] for f in FEATURES])
    return row_id, x, x64


def base_scores(cfg, m: Models, x: np.ndarray, x64: np.ndarray) -> dict[str, np.ndarray]:
    """Nuisance predictions and the scores of P0-P8 on one set's rows (row-ID order)."""
    n = x.shape[0]
    out: dict[str, np.ndarray] = {}
    out["tie_key"] = tie_break_key(n, cfg["tie_break_seed"])
    for name in LGB_NUISANCES:
        out[name] = m.predict(name, x)
    out["p_nv_logit"] = predict_logistic_saved(MODELS / "p_nv_logit.npz", x64, FEATURES)
    out["P0_random"] = np.random.default_rng(cfg["learners"]["random_policy_seed"]).random(n)
    out["P2_threshold"] = L.threshold_score(out["mu0"])
    for pid in L.ITT_CANDIDATES:
        out[L.POLICY_COLUMNS[pid]] = m.itt(pid, x, out)
    return out


def tau_scores(
    cfg, m: Models, x: np.ndarray, cols: dict[str, np.ndarray], sel_itt: str, floors: dict
) -> dict[str, np.ndarray]:
    """Scores of P9 (three floors), P10 and P11 (three lambdas) on one set's rows."""
    itt = cols[L.POLICY_COLUMNS[sel_itt]]
    e = cols["e"]
    out = {}
    for pct in cfg["tau_floor_percentiles"]:
        key = L.floor_key(pct)
        out[L.POLICY_COLUMNS[f"P9_{key}"]] = L.ratio_score(itt, e, floors[key])
    out[L.POLICY_COLUMNS["P10"]] = m.predict("dr_wald", x)
    for lam in cfg["lambda_grid"]:
        out[L.POLICY_COLUMNS[f"P11_{L.lambda_key(lam)}"]] = L.mixed_score(itt, e, lam)
    return out


def write_scores(dest, row_id: np.ndarray, cols: dict[str, np.ndarray]) -> str:
    """Parquet with row_id first; float64 for every score. Returns its SHA-256."""
    arrays = {"row_id": pa.array(row_id.astype(np.int32))}
    for k, v in cols.items():
        v = np.asarray(v, dtype=np.float64)
        if not np.isfinite(v).all():
            raise ValueError(f"non-finite values in {k}")
        arrays[k] = pa.array(v)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.table(arrays), tmp, compression="zstd")
    tmp.replace(dest)
    return sha256(dest)


def part_val_scores(cfg) -> None:
    """Validation scores of P0-P8 and the nuisance predictions."""
    if EVAL_SCORES.exists():
        sys.exit("refusing: the evaluation set has been scored; validation scores are frozen")
    t0 = time.time()
    row_id, x, x64 = load_scoring_rows(VAL)
    cols = base_scores(cfg, Models(), x, x64)
    digest = write_scores(VAL_SCORES, row_id, cols)
    update_json(
        RESULTS / "manifest.json",
        "validation_scores",
        {
            "file": "data/scores/val_scores.parquet",
            "sha256": digest,
            "rows": int(row_id.size),
            "columns": ["row_id", *cols],
        },
    )
    log(f"validation scores P0-P8: {row_id.size} rows, {time.time() - t0:.0f} s")


def part_tau(cfg) -> None:
    """P10 and the validation scores of P9-P11, once ITT* is chosen on validation."""
    if EVAL_SCORES.exists():
        sys.exit("refusing: the evaluation set has been scored")
    if not SELECTION.exists() or "itt" not in read_json(SELECTION):
        sys.exit("results/selection.json has no ITT choice; run 04_select.py --stage itt first")
    sel_itt = read_json(SELECTION)["itt"]["selected"]
    spec = cfg["lightgbm"]["pseudo_outcome"]
    clip = tuple(cfg["propensity_clip"])
    t0 = time.time()
    table = pq.read_table(VAL_SCORES)
    vs = {c: table.column(c).to_numpy() for c in table.column_names}
    del table
    floors = L.floors_from_validation(vs["e"], cfg["tau_floor_percentiles"])
    f10 = floors[L.floor_key(cfg["p10_floor_percentile"])]
    split = np.load(SPLITS / "split.npy")
    f, v = split == FIT, split == VAL
    d = load(LEARNER_COLUMNS["dr_wald"])
    x = features_of(d)
    assert np.array_equal(np.nonzero(v)[0], vs["row_id"]), "validation rows out of order"
    m = Models()
    # theta_pre: the P9 score with the P10 floor (A5.4), from the final ITT* and e models
    theta_f = L.ratio_score(m.itt(sel_itt, x[f]), m.predict("e", x[f]), f10)
    theta_v = L.ratio_score(vs[L.POLICY_COLUMNS[sel_itt]], vs["e"], f10)
    (m0_f, m0_v), (m1_f, m1_v) = cf_arrays("m0_cf"), cf_arrays("m1_cf")
    (e_f, e_v) = cf_arrays("e_cf")
    p_f, p_v = (np.clip(a, *clip) for a in cf_arrays("p_nv_cf"))
    t, y, dd = d["treatment"], d["visit"], d["exposure"]
    psi = {}
    for nm, rows, m0, m1, e, p, th in (
        ("fit", f, m0_f, m1_f, e_f, p_f, theta_f),
        ("validation", v, m0_v, m1_v, e_v, p_v, theta_v),
    ):
        gy = L.aipw_pseudo_outcome(y[rows], t[rows], m0, m1, p)
        gd = L.exposure_pseudo_outcome(dd[rows], t[rows], e, p)
        psi[nm] = L.dr_wald_pseudo_outcome(gy, gd, th, e, f10)
    booster = fit_lgb(
        x[f], psi["fit"], x[v], psi["validation"], spec, cfg["threads"], cfg["seed"], FEATURES
    )
    assert booster.feature_name() == FEATURES
    record(
        "dr_wald",
        {
            "label": "DR-Wald pseudo-outcome psi = theta_pre + (Gamma^Y - theta_pre Gamma^D) / "
            "max(e_cf, f); Gamma^Y, Gamma^D with the 2-fold cross-fitted m0_cf, m1_cf, e_cf and "
            "p_nv_cf (clipped); theta_pre = the P9 score of ITT* with the same floor",
            "population": "fit rows of both arms",
            "settings": {"spec": spec, "seed": cfg["seed"], "itt_star": sel_itt},
            "floor": f10,
            "floor_percentile": cfg["p10_floor_percentile"],
            "fit_rows": int(f.sum()),
            "validation_rows": int(v.sum()),
            "pseudo_outcome_mean": {k: float(a.mean()) for k, a in psi.items()},
            "pseudo_outcome_sd": {k: float(a.std()) for k, a in psi.items()},
            "best_iteration": int(booster.best_iteration),
            "validation_score": es_score(booster),
            "feature_names": booster.feature_name(),
            "columns_loaded": LEARNER_COLUMNS["dr_wald"],
            "models": [save_booster(booster, "dr_wald")],
            "seconds": time.time() - t0,
        },
    )
    update_json(
        LEARN_JSON,
        "tau_floors",
        {
            "percentiles": cfg["tau_floor_percentiles"],
            "values": floors,
            "rule": "percentiles of e over all validation users (numpy 'linear' interpolation)",
        },
    )
    log(f"dr_wald: best_iteration {booster.best_iteration}; floors {floors}")
    # validation scores of P9-P11 appended to the P0-P8 file
    x_val = x[v]
    cols = {k: a for k, a in vs.items() if k != "row_id"}
    cols.update(tau_scores(cfg, m, x_val, cols, sel_itt, floors))
    digest = write_scores(VAL_SCORES, vs["row_id"], cols)
    update_json(
        RESULTS / "manifest.json",
        "validation_scores",
        {
            "file": "data/scores/val_scores.parquet",
            "sha256": digest,
            "rows": int(v.sum()),
            "columns": ["row_id", *cols],
        },
    )
    log(f"validation scores P9-P11 added, {time.time() - t0:.0f} s")


def part_score(cfg, rescore: bool) -> None:
    """Score the evaluation set once, after selection.json is complete."""
    if not SELECTION.exists() or not read_json(SELECTION).get("complete"):
        sys.exit("results/selection.json is missing or incomplete; run 04_select.py first")
    if EVAL_SCORES.exists() and not rescore:
        sys.exit(
            "refusing: data/scores/eval_scores.parquet exists (the evaluation set is "
            "scored once; --rescore re-scores and logs it in results/manifest.json)"
        )
    sel = read_json(SELECTION)
    t0 = time.time()
    row_id, x, x64 = load_scoring_rows(EVAL)
    m = Models()
    cols = base_scores(cfg, m, x, x64)
    cols.update(tau_scores(cfg, m, x, cols, sel["itt"]["selected"], sel["tau"]["floors"]))
    expected = ["tie_key", *L.NUISANCE_COLUMNS]
    expected += [c for c in L.POLICY_COLUMNS.values() if c not in L.NUISANCE_COLUMNS]
    assert sorted(cols) == sorted(expected), sorted(set(cols) ^ set(expected))
    digest = write_scores(EVAL_SCORES, row_id, cols)
    man = read_json(RESULTS / "manifest.json")
    events = man.get("evaluation_scores", {}).get("scoring_events", [])
    events.append(
        {
            "written_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "sha256": digest,
            "rescore": bool(rescore),
            **git_state(),
        }
    )
    man["evaluation_scores"] = {
        "file": "data/scores/eval_scores.parquet",
        "sha256": digest,
        "rows": int(row_id.size),
        "columns": ["row_id", *cols],
        "eval_ids_sha256": man["splits"]["eval_ids.npy"]["sha256"],
        "selection_sha256": sha256(SELECTION),
        "scoring_events": events,
    }
    write_json(man, RESULTS / "manifest.json")
    log(f"evaluation scores: {row_id.size} rows, sha256 {digest}, {time.time() - t0:.0f} s")


def part_learners(cfg, steps: list[str]) -> None:
    split = np.load(SPLITS / "split.npy")
    if "cf" in steps:
        keys = load(["fv_key"])["fv_key"]
        fold = L.two_folds(keys, cfg["learners"]["crossfit_salt"])
        for name in CF_SPECS:
            crossfit_nuisance(cfg, name, split, fold)
    if "s" in steps:
        fit_s(cfg, split)
    if "x" in steps:
        fit_x(cfg, split)
    if "dr" in steps:
        fit_dr(cfg, split)
    if "val_scores" in steps:
        part_val_scores(cfg)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parts", default="split,nuisances,learners")
    ap.add_argument("--models", default=",".join(MODEL_SPECS))
    ap.add_argument("--learner-steps", default="cf,s,x,dr,val_scores")
    ap.add_argument("--rescore", action="store_true", help="re-score the evaluation set (logged)")
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    parts = [p.strip() for p in args.parts.split(",")]
    if "split" in parts:
        part_split(cfg)
    if "nuisances" in parts:
        part_nuisances(cfg, [m.strip() for m in args.models.split(",")])
    if "learners" in parts:
        part_learners(cfg, [s.strip() for s in args.learner_steps.split(",")])
    if "tau" in parts:
        part_tau(cfg)
    if "score" in parts:
        part_score(cfg, args.rescore)
    return 0


if __name__ == "__main__":
    sys.exit(main())
