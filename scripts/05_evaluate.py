#!/usr/bin/env python
"""Evaluation on the held-out set (PREREGISTRATION.md, sections 3, 6 and 7; Amendment 1).

The evaluation set was scored once, after the selection was written; this script reads
those scores and the evaluation rows' assignment, exposure and visit, and never fits or
chooses anything that a policy uses. Stages (``--stage``):

- ``check``: verifies from recorded hashes and times (never file modification times)
  that data/scores/eval_scores.parquet is the file scored once, that it was scored after
  both selection stages, that results/selection.json still has the hash it had at
  scoring, and that the score rows are the evaluation IDs. Every other stage runs it
  first and refuses to continue if anything differs.
- ``nuisances``: the AIPW-p̂ evaluation nuisances (A3), 3-fold cross-fitted on the
  evaluation set with folds grouped by feature vector: m0 and m1 (visit given arm),
  p_all (treatment), a_hat (exposure among treated visitors), e_minus (exposure among
  treated non-visitors). Out-of-fold predictions go to data/eval_cache/; their fit
  diagnostics to results/eval_nuisances.json.
- ``sums``: weighted sums along every policy's order at cut points fixed on the full
  sample (``ceu.evaluation``): unit weights for the point estimates, then the paired
  Poisson bootstrap in chunks of 25 replicates, resumable (``--chunks a:b``).
- ``aggregate``: metrics, 95% percentile intervals and the pre-registered decisions:
  results/headline.json (H1, H2), results/bootstrap_ci.json (every policy's curves and
  budgets), results/r2.json (the non-visitor weight r), results/replication_fl.json (S3).

Each stage refuses to run unless this script and the modules that compute its numbers
are committed (``ceu.provenance.require_committed``), and appends its git state to
results/manifest.json -> ``evaluation.events``.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import time
from datetime import UTC, datetime

import numpy as np
import pyarrow.parquet as pq

from ceu import evaluation as E
from ceu import learners as L
from ceu.audit import auc_delong, log_loss
from ceu.config import RESULTS, ROOT, load_config, path, set_thread_caps
from ceu.data import FEATURES, parquet_path
from ceu.effects import corrected_propensity, downsampled_to_original
from ceu.io import read_json, write_json
from ceu.nuisance import crossfit_lgb
from ceu.policy_eval import policy_order
from ceu.provenance import require_committed
from ceu.splits import EVAL

SPLITS = path("data/splits")
EVAL_SCORES = path("data/scores/eval_scores.parquet")
CACHE = path("data/eval_cache")
NUIS_CACHE = CACHE / "nuisances"
SUMS = CACHE / "sums"
SELECTION = RESULTS / "selection.json"
MANIFEST = RESULTS / "manifest.json"
OUTCOMES = ["row_id", "treatment", "exposure", "visit"]
NUISANCES = ["m0", "m1", "p_all", "a_hat", "e_minus"]
CODE_PATHS = [
    "scripts/05_evaluate.py",
    "src/ceu/evaluation.py",
    "src/ceu/policy_eval.py",
    "src/ceu/effects.py",
    "src/ceu/nuisance.py",
    "src/ceu/audit.py",
    "src/ceu/learners.py",
    "src/ceu/io.py",
    "src/ceu/provenance.py",
    "src/ceu/config.py",
    "src/ceu/data.py",
    "src/ceu/splits.py",
    "configs/default.yaml",
]
# Published values (incremental visits per 1,000 users) of Fernández-Loría, Hou & Loría,
# arXiv:2206.12532 v9, Tables 4 and 8: top 1%, top 50%, and the Qini beyond random.
FL_PUBLISHED = {
    "P1": {"name": "baseline (control-trained)", "top_1": 0.29, "top_50": 10.23, "qini": 3.69},
    "P2": {"name": "threshold (closeness to 50%)", "top_1": 0.61, "top_50": 10.23, "qini": 3.70},
    "P7": {"name": "X-learner, full pool", "top_1": 1.83, "top_50": 10.19, "qini": 3.93},
}
FL_SOURCE = (
    "Fernández-Loría, Hou & Loría, When Do Experiments Improve Treatment Prioritization? "
    "arXiv:2206.12532 v9, Tables 4 and 8; code github.com/ferlocar/cate-baseline-prioritization "
    "(code/empirical/criteo_common.py, uplift_curve)"
)
FL_TOLERANCE = 0.3  # expected agreement with a split grouped by feature vector (set before the run)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def now_utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Provenance: what was scored when, and the events of this script
# ---------------------------------------------------------------------------
def verify_inputs() -> dict:
    """Refuse to continue unless the evaluation scores are the file scored once, after
    the selection, with the selection unchanged since (recorded hashes and times)."""
    man = read_json(MANIFEST)
    es = man["evaluation_scores"]
    sel = read_json(SELECTION)
    events = es["scoring_events"]
    problems = []
    if len(events) != 1 or events[0]["rescore"]:
        problems.append("the evaluation set was scored more than once")
    score_sha = sha256(EVAL_SCORES)
    if not (score_sha == es["sha256"] == events[-1]["sha256"]):
        problems.append("data/scores/eval_scores.parquet differs from the scored file")
    sel_sha = sha256(SELECTION)
    if sel_sha != es["selection_sha256"]:
        problems.append("results/selection.json changed after the evaluation set was scored")
    if not sel.get("complete"):
        problems.append("results/selection.json is incomplete")
    scored = events[-1]["written_utc"]
    if not (sel["itt"]["written_utc"] <= sel["tau"]["written_utc"] <= scored):
        problems.append("the selection was not written before the evaluation set was scored")
    ids_sha = sha256(SPLITS / "eval_ids.npy")
    if not (ids_sha == man["splits"]["eval_ids.npy"]["sha256"] == es["eval_ids_sha256"]):
        problems.append("data/splits/eval_ids.npy differs from the recorded evaluation IDs")
    split_sha = sha256(SPLITS / "split.npy")
    if split_sha != man["splits"]["split.npy"]["sha256"]:
        problems.append("data/splits/split.npy differs from the recorded split")
    parquet_sha = sha256(parquet_path())
    if parquet_sha != man["parquet"]["sha256"]:
        problems.append("the main Parquet file differs from the recorded one")
    row_id = pq.read_table(EVAL_SCORES, columns=["row_id"]).column("row_id").to_numpy()
    if not np.array_equal(row_id, np.load(SPLITS / "eval_ids.npy")):
        problems.append("the score rows are not the evaluation IDs")
    if problems:
        sys.exit("refusing to evaluate: " + "; ".join(problems))
    return {
        "eval_scores_sha256": score_sha,
        "selection_sha256": sel_sha,
        "eval_ids_sha256": ids_sha,
        "split_sha256": split_sha,
        "parquet_sha256": parquet_sha,
        "selection_itt_written_utc": sel["itt"]["written_utc"],
        "selection_tau_written_utc": sel["tau"]["written_utc"],
        "scored_utc": scored,
        "order_checked": "selection itt <= selection tau <= scoring (recorded UTC times)",
    }


def start(stage: str) -> dict:
    git = require_committed(CODE_PATHS)
    facts = verify_inputs()
    log(f"stage {stage}: code committed at {git['git_head'][:10]}; inputs verified")
    return {"stage": stage, "started_utc": now_utc(), **git, "inputs": facts}


def finish(event: dict, **extra) -> None:
    man = read_json(MANIFEST)
    ev = man.setdefault(
        "evaluation",
        {
            "description": "Events of scripts/05_evaluate.py. Each records the commit it ran "
            "from (the code paths in 'code_paths' were tracked and unchanged at that commit; "
            "git_changed_paths lists other files that differed, such as results written by "
            "earlier stages) and the input hashes it verified before running.",
            "code_paths": CODE_PATHS,
            "events": [],
        },
    )
    ev["events"].append({**event, "finished_utc": now_utc(), **extra})
    write_json(man, MANIFEST)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def eval_rows(columns: list[str]) -> dict[str, np.ndarray]:
    """Columns of the main Parquet file cut to the evaluation rows (row-ID order)."""
    split = np.load(SPLITS / "split.npy")
    rows = split == EVAL
    table = pq.read_table(parquet_path(), columns=columns)
    out = {c: table.column(c).to_numpy()[rows] for c in columns}
    ids = np.load(SPLITS / "eval_ids.npy")
    if "row_id" in out and not np.array_equal(out["row_id"], ids):
        raise RuntimeError("evaluation rows are not in eval_ids.npy order")
    return out


def read_scores() -> dict[str, np.ndarray]:
    table = pq.read_table(EVAL_SCORES)
    return {c: table.column(c).to_numpy() for c in table.column_names}


def load_nuisances() -> dict[str, np.ndarray]:
    out = {}
    for name in NUISANCES:
        f = NUIS_CACHE / f"oof_{name}.npy"
        if not f.exists():
            sys.exit(f"missing {f}; run --stage nuisances first")
        out[name] = np.load(f)
    return out


# ---------------------------------------------------------------------------
# Stage: evaluation nuisances for AIPW-p̂
# ---------------------------------------------------------------------------
def stage_nuisances(cfg) -> None:
    event = start("nuisances")
    ec = cfg["evaluation"]
    d = eval_rows([*OUTCOMES, "fv_key", *FEATURES])
    x = np.column_stack([d[f] for f in FEATURES])
    t, y, dd, keys = d["treatment"], d["visit"], d["exposure"], d["fv_key"]
    del d
    pops = {
        "m0": (y, t == 0),
        "m1": (y, t == 1),
        "p_all": (t, None),
        "a_hat": (dd, (t == 1) & (y == 1)),
        "e_minus": (dd, (t == 1) & (y == 0)),
    }
    spec = cfg["lightgbm"]["default"]
    out = {
        "description": "Evaluation nuisances of AIPW-p̂ (PREREGISTRATION.md, Amendment 1, A3): "
        "LightGBM with the default settings, 3-fold cross-fitted on the evaluation set with "
        "folds grouped by feature vector, early stopping on an inner split of each training "
        "fold (also grouped). Never used by a policy. Diagnostics are out-of-fold, on each "
        "model's own population.",
        "features": FEATURES,
        "settings": {
            "spec": spec,
            "folds": ec["crossfit_folds"],
            "fold_salt": ec["crossfit_salt"],
            "inner_split_salt": ec["crossfit_salt"] + 1,
            "inner_val_share": ec["crossfit_inner_val_share"],
        },
        "models": {},
    }
    NUIS_CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for name, (label, pop) in pops.items():
        oof, info = crossfit_lgb(
            x,
            np.asarray(label, dtype=np.float64),
            keys,
            pop,
            spec,
            ec["crossfit_folds"],
            ec["crossfit_inner_val_share"],
            ec["crossfit_salt"],
            cfg["threads"],
            cache_dir=NUIS_CACHE,
            tag=name,
            log=log,
        )
        np.save(NUIS_CACHE / f"oof_{name}.npy", oof)
        m = np.ones(label.size, dtype=bool) if pop is None else pop
        lab = np.asarray(label[m], dtype=np.float64)
        base = float(lab.mean())
        out["models"][name] = {
            "population_rows": int(m.sum()),
            "label_rate": base,
            "oof_auc": auc_delong(lab, oof[m])["auc"],
            "oof_log_loss": log_loss(lab, oof[m]),
            "constant_log_loss": log_loss(lab, np.full(lab.size, base)),
            "prediction_range_all_rows": [float(oof.min()), float(oof.max())],
            "folds": info,
        }
        log(f"{name}: AUC {out['models'][name]['oof_auc']:.4f} ({time.time() - t0:.0f} s)")
    clip = tuple(cfg["propensity_clip"])
    p = np.load(NUIS_CACHE / "oof_p_all.npy")
    out["models"]["p_all"]["clip_rate"] = float(((p < clip[0]) | (p > clip[1])).mean())
    out["models"]["p_all"]["propensity_clip"] = list(clip)
    write_json(out, RESULTS / "eval_nuisances.json")
    finish(event, outputs=["results/eval_nuisances.json"], seconds=round(time.time() - t0))


# ---------------------------------------------------------------------------
# Plans: policies, cut groups and the columns each group needs
# ---------------------------------------------------------------------------
U_COLS = ["hy", "hy_logit", "cnt", "vis", "ty", "cn", "gy_r1"]
FL_COLS = ["cnt", "vis", "ty", "cn"]
BE_COLS = [
    *["hy", "hd_v", "hd_n", "hy_logit", "hdl_v", "hdl_n", "hy_c1", "hdc1_v", "hdc1_n"],
    *["cnt", "vis", "ty", "cn", "d_v", "d_n", "gy_r1", "gd_r1"],
]


def ur_cols(r: int, aipw: bool) -> list[str]:
    return ["hy", f"hy_c{r:g}", "cnt", "vis", "ty", "cn"] + ([f"gy_r{r:g}"] if aipw else [])


def br_cols(r: int, aipw: bool) -> list[str]:
    base = ["hy", "hd_v", "hd_n", f"hy_c{r:g}", f"hdc{r:g}_v", f"hdc{r:g}_n"]
    dim = ["cnt", "vis", "ty", "cn", "d_v", "d_n"]
    return base + dim + ([f"gy_r{r:g}", f"gd_r{r:g}"] if aipw else [])


def policy_sets(cfg) -> dict:
    sel = read_json(SELECTION)
    itt, tau = sel["itt"]["selected"], sel["tau"]["selected"]
    h2_set = list(dict.fromkeys(["P0", "P1", "P3", "P4", "P4b", itt, tau]))
    return {
        "itt": itt,
        "tau": tau,
        "tau_floor": sel["tau"]["floors"][tau.split("_")[1]] if tau.startswith("P9") else None,
        "main": list(L.POLICY_COLUMNS),
        "aipw_r": h2_set,  # AIPW at every r (other policies: r = 1 only)
        "h2_compare": h2_set,
        "fl": ["P0", "P1", "P2", "P3", "P5", "P6", "P7", "P8"],
    }


def r2b_scores(sc: dict, r: int, floor: float) -> dict[str, np.ndarray]:
    """R2(b): T-learner, reach and per-exposure rankings re-derived at weight r (no refit)."""
    m0r = downsampled_to_original(sc["mu0"], r)
    m1r = downsampled_to_original(sc["mu1"], r)
    t_r = m1r - m0r
    e_r = E.cost_model(sc["mu1"], sc["a_hat"], sc["e_minus"], r)
    return {"T": t_r, "reach": e_r, "perexp": t_r / np.maximum(e_r, floor)}


def build_all(cfg) -> tuple[E.Columns, dict[str, E.Plan], dict]:
    """Row quantities and the plans of every policy (main policies and R2(b) rankings)."""
    ps = policy_sets(cfg)
    r_grid = [int(r) for r in cfg["r_grid"]]
    clip = tuple(cfg["propensity_clip"])
    b = cfg["budgets"]
    sc = read_scores()
    d = eval_rows(OUTCOMES)
    if not np.array_equal(d["row_id"], sc["row_id"]):
        raise RuntimeError("scores and outcomes are not aligned")
    t, y, dd = d["treatment"], d["visit"], d["exposure"]
    nuis = load_nuisances()
    cols = E.build_columns(
        t,
        y,
        dd,
        sc["p_nv"],
        sc["p_nv_logit"],
        sc["mu0"],
        sc["mu1"],
        r_grid,
        clip,
        nuis,
        aipw_r=tuple(r_grid),
    )
    rho = {r: np.where(y == 1, 1, r).astype(np.int64) for r in r_grid}
    cost = {r: rho[r] * E.cost_model(sc["mu1"], sc["a_hat"], sc["e_minus"], r) for r in r_grid}
    plans: dict[str, E.Plan] = {}
    t0 = time.time()
    for pid in ps["main"]:
        order = policy_order(sc[L.POLICY_COLUMNS[pid]], sc["tie_key"])
        aipw_all = pid in ps["aipw_r"]
        groups = E.policy_cut_groups(
            order,
            sc["e"],
            rho,
            cost,
            b["user_fractions"],
            b["exposure_fractions"],
            r_grid,
            with_fl=pid in ps["fl"],
        )
        gcols = {"u": U_COLS, "be": BE_COLS}
        if "fl" in groups:
            gcols["fl"] = FL_COLS
        for r in r_grid:
            gcols[f"ur{r:g}"] = ur_cols(r, aipw_all or r == 1)
            gcols[f"br{r:g}"] = br_cols(r, aipw_all or r == 1)
        plans[pid] = E.make_plan(pid, order, groups, gcols, cols)
    for r in r_grid:
        for kind, score in r2b_scores(sc, r, ps["tau_floor"]).items():
            pid = f"R2b_{kind}_r{r:g}"
            order = policy_order(score, sc["tie_key"])
            g = E.policy_cut_groups(
                order,
                sc["e"],
                {r: rho[r]},
                {r: cost[r]},
                b["user_fractions"],
                b["exposure_fractions"],
                [r],
                with_pcts=False,
                with_e_hat=False,
            )
            gcols = {
                f"ur{r:g}": ["hy", f"hy_c{r:g}"],
                f"br{r:g}": ["hy", "hd_v", "hd_n", f"hy_c{r:g}", f"hdc{r:g}_v", f"hdc{r:g}_n"],
            }
            plans[pid] = E.make_plan(pid, order, g, gcols, cols)
    log(f"{len(plans)} plans in {time.time() - t0:.0f} s")
    meta = {
        "n": cols.n,
        "policies": ps,
        "r_grid": r_grid,
        "n_r": {f"{r:g}": int(rho[r].sum()) for r in r_grid},
        "planned_exposures": {
            "e_hat": float(np.sum(sc["e"])),
            **{f"e_r{r:g}": float(np.sum(cost[r])) for r in r_grid},
        },
        "group_cols": {pid: p.group_cols for pid, p in plans.items()},
        "cuts": {
            pid: {g: p.cuts[pos].tolist() for g, pos in p.groups.items()}
            for pid, p in plans.items()
        },
    }
    return cols, plans, meta


SUMS_CODE = [
    E.Columns,
    E.aipw_terms,
    E.cost_model,
    E.build_columns,
    E.user_pct_cuts,
    E.fl_cuts,
    E.weighted_user_cut,
    E.policy_cut_groups,
    E.Plan,
    E.make_plan,
    E.segment_prefix,
    E.prefix_sums,
    E.totals,
    E.poisson_chunk,
    policy_order,
    policy_sets,
    r2b_scores,
    build_all,
    ur_cols,
    br_cols,
]


def fingerprint(cfg) -> dict:
    """Settings, inputs and code that determine the sums; every chunk must share it."""
    src = "".join(inspect.getsource(f) for f in SUMS_CODE)
    src += json.dumps([U_COLS, FL_COLS, BE_COLS])
    return {
        "eval_scores_sha256": read_json(MANIFEST)["evaluation_scores"]["sha256"],
        "nuisances_sha256": {n: sha256(NUIS_CACHE / f"oof_{n}.npy") for n in NUISANCES},
        "seed": int(cfg["evaluation"]["bootstrap_seed"]),
        "chunk_reps": int(cfg["bootstrap"]["chunk_reps"]),
        "reps": int(cfg["bootstrap"]["headline_reps"]),
        "budgets": cfg["budgets"],
        "r_grid": cfg["r_grid"],
        "clip": cfg["propensity_clip"],
        "code_sha256": hashlib.sha256(src.encode()).hexdigest(),
    }


def save_sums(dest, sums_by_plan: dict, tot: dict, fp: dict) -> None:
    arrays = {f"{pid}|{g}": a for pid, gs in sums_by_plan.items() for g, a in gs.items()}
    arrays.update({f"tot|{c}": v for c, v in tot.items()})
    tmp = dest.with_suffix(".tmp.npz")
    np.savez(tmp, meta=np.array(json.dumps(fp)), **arrays)
    tmp.replace(dest)


def chunk_ok(f, fp: dict) -> bool:
    if not f.exists():
        return False
    with np.load(f) as z:
        return json.loads(str(z["meta"])) == fp


def stage_sums(cfg, chunks: str | None) -> None:
    event = start("sums")
    fp = fingerprint(cfg)
    reps, b = fp["reps"], fp["chunk_reps"]
    n_chunks = -(-reps // b)
    lo, hi = (0, n_chunks) if not chunks else map(int, chunks.split(":"))
    SUMS.mkdir(parents=True, exist_ok=True)
    todo = [c for c in range(lo, hi) if not chunk_ok(SUMS / f"chunk_{c:03d}.npz", fp)]
    point_file = SUMS / "point.npz"
    if not todo and chunk_ok(point_file, fp):
        log("all requested chunks are up to date")
        return
    cols, plans, meta = build_all(cfg)
    write_json({"fingerprint": fp, **meta}, SUMS / "meta.json")
    t0 = time.time()
    if not chunk_ok(point_file, fp):
        ones = np.ones((cols.n, 1), dtype=np.uint8)
        save_sums(
            point_file,
            {p: E.prefix_sums(pl, cols, ones) for p, pl in plans.items()},
            E.totals(cols, ones),
            fp,
        )
        log(f"point estimates: {time.time() - t0:.0f} s")
    for c in todo:
        t1 = time.time()
        wt = E.poisson_chunk(cols.n, min(b, reps - c * b), fp["seed"], c)
        save_sums(
            SUMS / f"chunk_{c:03d}.npz",
            {p: E.prefix_sums(pl, cols, wt) for p, pl in plans.items()},
            E.totals(cols, wt),
            fp,
        )
        log(f"chunk {c + 1}/{n_chunks}: {time.time() - t1:.1f} s")
    finish(
        event, chunks=[lo, hi], computed=len(todo), seconds=round(time.time() - t0), fingerprint=fp
    )


# ---------------------------------------------------------------------------
# Stage: metrics, intervals and decisions
# ---------------------------------------------------------------------------
def load_sums(fp: dict) -> tuple[dict, dict]:
    """Point sums (B = 1) and all bootstrap chunks stacked (B = reps)."""
    n_chunks = -(-fp["reps"] // fp["chunk_reps"])
    files = [SUMS / f"chunk_{c:03d}.npz" for c in range(n_chunks)]
    bad = [f.name for f in [SUMS / "point.npz", *files] if not chunk_ok(f, fp)]
    if bad:
        sys.exit(f"sums missing or computed with other settings: {bad[:5]}; run --stage sums")
    with np.load(SUMS / "point.npz") as z:
        point = {k: z[k] for k in z.files if k != "meta"}
    parts: dict[str, list] = {}
    for f in files:
        with np.load(f) as z:
            for k in z.files:
                if k != "meta":
                    parts.setdefault(k, []).append(z[k])
    boot = {k: np.concatenate(v, axis=0) for k, v in parts.items()}
    return point, boot


def split_sums(raw: dict) -> tuple[dict, dict]:
    tot = {k.split("|", 1)[1]: v for k, v in raw.items() if k.startswith("tot|")}
    groups: dict[str, dict] = {}
    for k, v in raw.items():
        if not k.startswith("tot|"):
            pid, g = k.split("|")
            groups.setdefault(pid, {})[g] = v
    return groups, tot


def derive(groups: dict, gcols: dict, tot: dict, meta: dict) -> dict:
    """Every metric array (leading axis: replicate) from the sums of one weight batch."""
    r_grid = meta["r_grid"]
    ps = meta["policies"]
    out: dict = {"pop": {}, "pol": {}}
    for r in r_grid:
        ests = ["ht", "htc", "dim", "aipw"] + (["ht_logit"] if r == 1 else [])
        out["pop"][r] = {e: E.population_value(tot, e, r) for e in ests}
        out["pop"][r]["n_r"] = E.population_size(tot, r)
    for pid, G in groups.items():
        gc = gcols[pid]
        m: dict = {}
        main = pid in ps["main"]
        if "u" in G:
            m["curve"] = {
                e: E.value_per_user(G["u"], gc["u"], tot, e, 1)
                for e in ("ht", "ht_logit", "dim", "aipw")
            }
            m["qini"] = {e: E.qini(c) for e, c in m["curve"].items()}
        if "fl" in G:
            m["fl_curve"] = E.fl_curve(G["fl"], gc["fl"])
            m["fl_qini"] = E.qini(m["fl_curve"])
        if "be" in G:
            m["be"] = {
                e: E.per_exposure(G["be"], gc["be"], tot, e, 1)
                for e in ("ht", "ht_logit", "htc", "aipw", "dim")
            }
        for r in r_grid:
            for g, fn in ((f"ur{r:g}", E.value_per_user), (f"br{r:g}", E.per_exposure)):
                if g not in G:
                    continue
                names = gc[g]
                ests = ["ht", "htc"]
                if main:
                    ests.append("dim")
                if f"gy_r{r:g}" in names:
                    ests.append("aipw")
                m[g] = {e: fn(G[g], names, tot, e, r) for e in ests}
        out["pol"][pid] = m
    return out


def S(point, draws) -> dict:
    """Point estimate and 95% percentile interval of a scalar metric."""
    return E.summary(float(np.asarray(point).reshape(-1)[0]), np.asarray(draws).reshape(-1))


def S_vec(point, draws) -> dict:
    p = np.asarray(point)[0]
    lo, hi = E.ci95(draws)
    return {"point": p.tolist(), "ci95_lower": list(lo), "ci95_upper": list(hi)}


def both(P, B, fn, *args) -> dict:
    """Point estimate and interval of fn(M, *args) on the point and bootstrap metric trees."""
    return S(fn(P, *args), fn(B, *args))


# Metric accessors on the trees returned by ``derive`` (leading axis: replicate).
def curve_at(M, pid, e, i):
    return M["pol"][pid]["curve"][e][:, i]


def above_random(M, pid, e, i, u):
    """V(u) - u V(1) on the r = 1 curve (i: index of u on the 100-point grid)."""
    c = M["pol"][pid]["curve"][e]
    return c[:, i] - u * c[:, -1]


def curve_diff(M, a, c, e, i):
    return curve_at(M, a, e, i) - curve_at(M, c, e, i)


def qini_of(M, pid, e):
    return M["pol"][pid]["qini"][e]


def qini_diff(M, a, c, e):
    return qini_of(M, a, e) - qini_of(M, c, e)


def qini_ratio(M, a, c, e):
    return qini_of(M, a, e) / qini_of(M, c, e)


def share_u(M, reach, itt, e, i, u):
    """R(u) = (V_reach(u) - u V(1)) / (V_ITT*(u) - u V(1)), r = 1."""
    return above_random(M, reach, e, i, u) / above_random(M, itt, e, i, u)


def at(M, pid, g, e, i, what="vpe"):
    """A per-exposure quantity of one policy on the sets of group g, budget index i."""
    return M["pol"][pid][g][e][what][:, i]


def vpe_diff(M, a, c, g, e, i):
    return at(M, a, g, e, i) - at(M, c, g, e, i)


def vpe_rel(M, a, c, g, e, i):
    return vpe_diff(M, a, c, g, e, i) / at(M, c, g, e, i)


def user_at(M, pid, g, e, i):
    """Per-user value of one policy on the user-budget sets of group g ('ur{r}')."""
    return M["pol"][pid][g][e][:, i]


def share_at_r(M, reach, itt, g, e, i, u, r):
    """R(u) at weight r: (V_reach,r(u) - u V_r(1)) / (V_ITT*,r(u) - u V_r(1))."""
    v1 = u * M["pop"][r][e]
    return (user_at(M, reach, g, e, i) - v1) / (user_at(M, itt, g, e, i) - v1)


def pop_value(M, r, e, scale=1.0):
    return scale * M["pop"][r][e]


def fl_at(M, pid, i):
    return M["pol"][pid]["fl_curve"][:, i]


def fl_qini(M, pid):
    return M["pol"][pid]["fl_qini"]


def stage_aggregate(cfg) -> None:
    event = start("aggregate")
    fp = fingerprint(cfg)
    meta = read_json(SUMS / "meta.json")
    if meta["fingerprint"] != fp:
        sys.exit("data/eval_cache/sums/meta.json was written with other settings")
    meta["r_grid"] = [int(r) for r in meta["r_grid"]]
    point_raw, boot_raw = load_sums(fp)
    gp, tp = split_sums(point_raw)
    gb, tb = split_sums(boot_raw)
    P = derive(gp, meta["group_cols"], tp, meta)
    B = derive(gb, meta["group_cols"], tb, meta)
    del point_raw, boot_raw, gp, gb
    reps = int(np.asarray(tb["cnt"]).size)
    log(f"derived metrics for {reps} replicates")
    sc = read_scores()
    write_json(build_boot(P, B, meta, cfg, fp, reps), RESULTS / "bootstrap_ci.json")
    h1 = build_h1(P, B, meta, cfg, sc)
    h2 = build_h2(P, B, meta, cfg, sc)
    headline = {
        "description": "Primary readouts of H1 and H2 on the evaluation set (PREREGISTRATION.md, "
        "section 3; Amendment 1, A3), with 95% paired Poisson-bootstrap intervals. Policy values "
        "are relative comparisons on the released (subsampled) data.",
        "set": describe_set(cfg, sc),
        "selection": {
            "itt_star": h2["itt_star"],
            "itt_star_name": L.POLICY_NAMES[h2["itt_star"]],
            "tau_star": h2["tau_star"],
            "tau_star_name": L.POLICY_NAMES[h2["tau_star"]],
            "source": "results/selection.json (validation fold; written before scoring)",
        },
        "bootstrap": {"replicates": reps, "seed": fp["seed"], "unit": "evaluation user (row)"},
        "h1": h1,
        "h2": h2,
        "provenance": provenance(event),
    }
    write_json(headline, RESULTS / "headline.json")
    write_json(build_r2(P, B, meta, cfg, h2), RESULTS / "r2.json")
    write_json(build_fl(P, B, meta, reps), RESULTS / "replication_fl.json")
    finish(
        event,
        outputs=[
            "results/bootstrap_ci.json",
            "results/headline.json",
            "results/r2.json",
            "results/replication_fl.json",
        ],
        replicates=reps,
        fingerprint=fp,
    )
    log(f"H2 reading: {h2['decision']['reading']}; results written")


def build_boot(P, B, meta, cfg, fp, reps) -> dict:
    """results/bootstrap_ci.json: every policy's curves and budgets at r = 1."""
    b = cfg["budgets"]
    ufr, efr = b["user_fractions"], b["exposure_fractions"]
    u0, b0 = b["primary_user_fraction"], b["primary_exposure_fraction"]
    ui = {u: E.pct_of(u) - 1 for u in ufr}
    bi = {x: i for i, x in enumerate(efr)}
    ps = meta["policies"]
    itt = ps["itt"]
    pol_out = {}
    for pid in ps["main"]:
        mp, mb = P["pol"][pid], B["pol"][pid]
        rec = {"name": L.POLICY_NAMES[pid], "column": L.POLICY_COLUMNS[pid]}
        rec["curve"] = {e: S_vec(mp["curve"][e], mb["curve"][e]) for e in mp["curve"]}
        rec["qini"] = {e: S(mp["qini"][e], mb["qini"][e]) for e in mp["qini"]}
        rec["per_user_budget"] = {
            e: {
                f"{u:g}": {
                    "value_per_1000_users": both(P, B, curve_at, pid, e, ui[u]),
                    "value_above_random": both(P, B, above_random, pid, e, ui[u], u),
                }
                for u in ufr
            }
            for e in mp["curve"]
        }
        rec["per_exposure_budget"] = {
            e: {
                f"{x:g}": {k: both(P, B, at, pid, "be", e, i, k) for k in mp["be"][e]}
                for x, i in bi.items()
            }
            for e in mp["be"]
        }
        rec["exposure_budget_sets"] = {
            "k": [int(k) for k in meta["cuts"][pid]["be"]],
            "planned_with": "e (reach model of P4); E_all = sum of e over the evaluation set",
        }
        pol_out[pid] = rec
    paired = {}
    for pid in ps["main"]:
        if pid == itt:
            continue
        paired[pid] = {
            e: {
                "qini": both(P, B, qini_diff, pid, itt, e),
                f"value_{u0:g}": both(P, B, curve_diff, pid, itt, e, ui[u0]),
                f"vpe_{b0:g}": both(P, B, vpe_diff, pid, itt, "be", e, bi[b0]),
            }
            for e in ("ht", "dim", "aipw")
        }
    return {
        "description": "Per-user and per-exposure values of every policy on the evaluation set "
        "at r = 1, with 95% percentile intervals from a paired Poisson bootstrap over evaluation "
        "users (row-level Poisson(1) weights, the same draw for every policy; cut points fixed at "
        "their full-sample values; per-1,000-user values divided by the replicate's weighted user "
        "count). Estimators: ht = HT-design (primary; p_nv clipped), ht_logit = HT with the "
        "logistic cross-check of p_nv (report-only), htc = HT-design corrected for the Y = 0 "
        "factor at r = 1 (R2(c)), dim = difference in means within the set, aipw = AIPW-p̂ with "
        "3-fold evaluation nuisances (treated as fixed in the bootstrap).",
        "replicates": reps,
        "seed": fp["seed"],
        "chunk_reps": fp["chunk_reps"],
        "n_users": meta["n"],
        "curve_u_pct": E.PCTS.tolist(),
        "population_value_per_1000_users": {
            e: both(P, B, pop_value, 1, e) for e in ("ht", "ht_logit", "htc", "dim", "aipw")
        },
        "policies": pol_out,
        "paired_minus_itt_star": {"itt_star": itt, "differences": paired},
    }


def build_h1(P, B, meta, cfg, sc) -> dict:
    """H1: R(10%) and R_Q for the two reach models under each estimator, and the quotes."""
    b = cfg["budgets"]
    u0 = b["primary_user_fraction"]
    i0 = E.pct_of(u0) - 1
    itt = meta["policies"]["itt"]
    reach = ["P4", "P4b"]
    by_est = {}
    for e in ("ht", "dim", "aipw"):
        res = {"R_10": {}, "R_Q": {}}
        for pid in reach:
            res["R_10"][pid] = E.h1_readout(
                both(P, B, share_u, pid, itt, e, i0, u0),
                both(P, B, above_random, itt, e, i0, u0),
                both(P, B, curve_diff, pid, itt, e, i0),
            )
            res["R_Q"][pid] = E.h1_readout(
                both(P, B, qini_ratio, pid, itt, e),
                both(P, B, qini_of, itt, e),
                both(P, B, qini_diff, pid, itt, e),
            )
        res["quoted"] = {k: E.h1_quote(res[k]) for k in ("R_10", "R_Q")}
        by_est[e] = res
    # Robustness label (section 2): neither conclusion of a readout (the share against 0,
    # and the paired difference reach − ITT* against 0) may flip in direction or
    # significance between HT-design and DiM or AIPW-p̂ (ceu.evaluation.h1_robustness).
    robust = {
        k: {pid: E.h1_robustness({e: by_est[e][k][pid] for e in by_est}) for pid in reach}
        for k in ("R_10", "R_Q")
    }
    values = {
        pid: {
            f"value_{u0:g}": both(P, B, curve_at, pid, "ht", i0),
            f"value_above_random_{u0:g}": both(P, B, above_random, pid, "ht", i0, u0),
            "qini": both(P, B, qini_of, pid, "ht"),
        }
        for pid in ["P0", *reach, itt]
    }
    return {
        "question": "share of the best ITT learner's targeting value above random that ranking "
        "on predicted reach alone reproduces",
        "itt_star": itt,
        "reach_models": {pid: L.POLICY_NAMES[pid] for pid in reach},
        "budget": u0,
        "primary_estimator": "ht",
        "by_estimator": by_est,
        "robustness": robust,
        "robustness_rule": "PREREGISTRATION.md, section 2: a conclusion whose direction or "
        "significance flips between HT-design and DiM or AIPW-p̂ is 'not robust'. Compared per "
        "readout (ceu.evaluation.h1_robustness): "
        + "; ".join(E.H1_CONCLUSIONS.values())
        + ". The share is compared only when every estimator's ratio is stable. Corrected after "
        "the Step 4 results, when the first version compared the share alone "
        "(docs/decisions.md, review fixes after Step 4).",
        "values_ht": values,
        "random_value_ht": both(P, B, pop_value, 1, "ht", u0),
        "curve": r_curve(P, B, itt, reach, b["user_fractions"]),
        "diagnostics": h1_diagnostics(sc, itt, u0),
    }


def r_curve(P, B, itt, reach, fracs) -> dict:
    """R(u) at every user budget, with the stability of its denominator (other budgets are
    reported as curves, PREREGISTRATION.md, H1)."""
    out = {}
    for e in ("ht", "dim", "aipw"):
        out[e] = {}
        for u in fracs:
            i = E.pct_of(u) - 1
            out[e][f"{u:g}"] = {
                "denominator_ci_excludes_0": E.excludes_zero(
                    both(P, B, above_random, itt, e, i, u)["ci95"]
                ),
                **{pid: both(P, B, share_u, pid, itt, e, i, u) for pid in reach},
            }
    return out


def h2_cell(P, B, tau, itt, e, g, r, i) -> dict:
    return {
        "estimator": e,
        "r": r,
        "sets": "planned with e (primary)" if g == "be" else f"planned with e_r at r = {r}",
        "G": both(P, B, vpe_diff, tau, itt, g, e, i),
        "relative_gain": both(P, B, vpe_rel, tau, itt, g, e, i),
        "vpe_tau_star": both(P, B, at, tau, g, e, i),
        "vpe_itt_star": both(P, B, at, itt, g, e, i),
    }


def clip_record(p: np.ndarray, clip) -> dict:
    """How many of these propensities the clip changes, and their range before clipping."""
    return {
        "users": int(p.size),
        "clipped_users": int(((p < clip[0]) | (p > clip[1])).sum()),
        "clip_rate": E.outside_clip(p, clip),
        "min": float(p.min()),
        "max": float(p.max()),
    }


def r2c_clip_rates(sc: dict, meta: dict, cfg) -> dict:
    """Score-only: the share of users whose R2(c) propensity the clip changes, at each r,
    over the evaluation set and on ITT*'s and τc*'s sets at the primary exposure budget
    (the sets of the H2 cells: planned with ê at r = 1, with e_r otherwise)."""
    clip = tuple(cfg["propensity_clip"])
    b = cfg["budgets"]
    i0 = b["exposure_fractions"].index(b["primary_exposure_fraction"])
    ps = meta["policies"]
    orders = {
        pid: policy_order(sc[L.POLICY_COLUMNS[pid]], sc["tie_key"])
        for pid in (ps["itt"], ps["tau"])
    }
    out = {}
    for r in meta["r_grid"]:
        pc = corrected_propensity(sc["p_nv"], sc["mu0"], sc["mu1"], r, (0.0, 1.0))
        g = "be" if r == 1 else f"br{r:g}"
        rec = {"sets": g, "all_users": clip_record(pc, clip)}
        for role in ("itt", "tau"):
            pid = ps[role]
            k = int(meta["cuts"][pid][g][i0])
            rec[f"{role}_star_set"] = {"policy": pid, **clip_record(pc[orders[pid][:k]], clip)}
        out[f"{r:g}"] = rec
    return {
        "description": "Share of users whose R2(c)-corrected propensity (p_nv's odds times "
        "(1 - mu_0,r)/(1 - mu_1,r), training outcome models) lies outside the clip interval "
        "and is changed by the clip; over the evaluation set and on ITT*'s and tau_c*'s sets "
        "at the primary exposure budget (planned with e at r = 1, with e_r otherwise). "
        "Uses scores only, no outcome.",
        "clip": list(clip),
        "by_r": out,
    }


def build_h2(P, B, meta, cfg, sc) -> dict:
    """H2: G(10%), the ten rule cells (A3), the decision, the budget curve and comparisons."""
    b = cfg["budgets"]
    efr = b["exposure_fractions"]
    b0 = b["primary_exposure_fraction"]
    bi = {x: i for i, x in enumerate(efr)}
    i0 = bi[b0]
    ps = meta["policies"]
    itt, tau = ps["itt"], ps["tau"]
    cells = {k: h2_cell(P, B, tau, itt, e, g, r, i0) for k, (e, g, r) in E.H2_CELLS.items()}
    ht_by_r = {1: cells["ht_r1"]["G"]["point"]}
    for r in meta["r_grid"]:
        if r != 1:
            ht_by_r[r] = float(vpe_diff(P, tau, itt, f"br{r:g}", "ht", i0)[0])
    decision = E.h2_decision({k: v["G"] for k, v in cells.items()}, "ht_r1", ht_by_r)
    detail = {
        pid: {
            k: both(P, B, at, pid, "be", "ht", i0, k)
            for k in ("vpe", "value_per_1000_users", "realized_exposures", "share_of_users")
        }
        for pid in (tau, itt)
    }
    curve = {
        f"{x:g}": {
            "G": both(P, B, vpe_diff, tau, itt, "be", "ht", i),
            "relative_gain": both(P, B, vpe_rel, tau, itt, "be", "ht", i),
        }
        for x, i in bi.items()
    }
    comparison = {
        pid: {
            f"{x:g}": {
                k: both(P, B, at, pid, "be", "ht", i, k)
                for k in ("vpe", "value_per_1000_users", "share_of_users")
            }
            for x, i in bi.items()
        }
        for pid in ps["h2_compare"]
    }
    others = {
        pid: {f"{x:g}": both(P, B, vpe_diff, pid, itt, "be", "ht", i) for x, i in bi.items()}
        for pid in ps["main"]
        if pid != itt
    }
    return {
        "question": "incremental visits per 1,000 paid exposures: per-exposure ranking (tau_c*) "
        "minus ITT ranking (ITT*) at an exposure budget of 10% of planned exposures",
        "itt_star": itt,
        "tau_star": tau,
        "budget": b0,
        "primary": {**cells["ht_r1"], "sets_detail_ht": detail},
        "cells": cells,
        "cell_spec": {
            "description": "Amendment 1, A3: cell -> [estimator, set group, r]; 'be' = sets "
            "planned with e (primary), 'br{r}' = sets planned with the R2 cost model e_r",
            "cells": {k: list(v) for k, v in E.H2_CELLS.items()},
        },
        "decision": decision,
        "r2c_clip_rates": r2c_clip_rates(sc, meta, cfg),
        "curve_ht_r1": curve,
        "comparison_ht_r1": comparison,
        "vpe_minus_itt_star_ht_r1": {
            "description": "VPE of every other policy minus VPE of ITT*, HT-design, sets "
            "planned with e (includes the lambda sweep P11 and the other tau_c candidates)",
            "by_policy": others,
        },
    }


def describe_set(cfg, sc: dict) -> dict:
    d = eval_rows(["treatment", "exposure", "visit"])
    clip = tuple(cfg["propensity_clip"])
    p = sc["p_nv"]
    return {
        "rows": int(d["treatment"].size),
        "treated": int(d["treatment"].sum()),
        "controls": int((d["treatment"] == 0).sum()),
        "visitors": int(d["visit"].sum()),
        "exposed": int(d["exposure"].sum()),
        "p_nv_range": [float(p.min()), float(p.max())],
        "p_nv_clip_rate": float(((p < clip[0]) | (p > clip[1])).mean()),
        "propensity_clip": list(clip),
        "planned_exposures_e_all": float(np.sum(sc["e"])),
        "selection_fold": "validation fold of the training split (grouped by feature vector)",
    }


def h1_diagnostics(sc: dict, itt: str, u0: float) -> dict:
    """Score-only diagnostics (no outcome): how ITT* relates to the reach models."""
    itt_s = sc[L.POLICY_COLUMNS[itt]]
    k = -(-E.pct_of(u0) * itt_s.size // 100)
    o_itt = policy_order(itt_s, sc["tie_key"])
    out = {}
    for pid in ("P4", "P4b"):
        e = sc[L.POLICY_COLUMNS[pid]]
        out[pid] = {
            "spearman_with_itt_star": E.spearman(itt_s, e),
            f"top_{u0:g}_jaccard_with_itt_star": E.top_overlap(
                o_itt, policy_order(e, sc["tie_key"]), k
            ),
            "variance_of_log_itt_explained_by_log_e": E.log_r2(itt_s, e),
        }
    return out


def provenance(event: dict) -> dict:
    r = subprocess.run(
        ["git", "-C", str(ROOT), "log", "--format=%H %cs %s", "--", "PREREGISTRATION.md"],
        capture_output=True,
        text=True,
    )
    return {
        "preregistration_commits_oldest_first": r.stdout.strip().splitlines()[::-1],
        "evaluation_code_commit": event["git_head"],
        "inputs_verified": event["inputs"],
    }


def build_r2(P, B, meta, cfg, h2) -> dict:
    """results/r2.json: every metric of the H2 comparison policies at each weight r."""
    b = cfg["budgets"]
    ufr, efr = b["user_fractions"], b["exposure_fractions"]
    u0 = b["primary_user_fraction"]
    bi = {x: i for i, x in enumerate(efr)}
    iu0 = ufr.index(u0)
    ps = meta["policies"]
    itt, tau = ps["itt"], ps["tau"]
    by_r = {}
    for r in meta["r_grid"]:
        gu, gb = f"ur{r:g}", f"br{r:g}"
        pop = {
            "n_r": float(P["pop"][r]["n_r"][0]),
            "planned_exposures_e_r": meta["planned_exposures"][f"e_r{r:g}"],
            "value_per_1000_users": {
                e: both(P, B, pop_value, r, e) for e in ("ht", "htc", "dim", "aipw")
            },
        }
        pol = {}
        for pid in ps["h2_compare"]:
            mp = P["pol"][pid]
            pol[pid] = {
                "per_user_budget": {
                    e: {f"{u:g}": both(P, B, user_at, pid, gu, e, i) for i, u in enumerate(ufr)}
                    for e in mp[gu]
                },
                "per_exposure_budget": {
                    e: {
                        f"{x:g}": {k: both(P, B, at, pid, gb, e, i, k) for k in mp[gb][e]}
                        for x, i in bi.items()
                    }
                    for e in mp[gb]
                },
                "k_user_budget": [int(k) for k in meta["cuts"][pid][gu]],
                "k_exposure_budget": [int(k) for k in meta["cuts"][pid][gb]],
            }
        g_vals = {
            e: {
                f"{x:g}": {
                    "G": both(P, B, vpe_diff, tau, itt, gb, e, i),
                    "relative_gain": both(P, B, vpe_rel, tau, itt, gb, e, i),
                }
                for x, i in bi.items()
            }
            for e in P["pol"][tau][gb]
            if e in P["pol"][itt][gb]
        }
        h1_r = {
            e: {pid: both(P, B, share_at_r, pid, itt, gu, e, iu0, u0, r) for pid in ("P4", "P4b")}
            for e in ("ht", "htc", "dim", "aipw")
        }
        r2b = {}
        for kind in ("T", "reach", "perexp"):
            pid = f"R2b_{kind}_r{r:g}"
            mp = P["pol"][pid]
            r2b[kind] = {
                "per_user_budget": {
                    e: {f"{u:g}": both(P, B, user_at, pid, gu, e, i) for i, u in enumerate(ufr)}
                    for e in mp[gu]
                },
                "vpe": {
                    e: {f"{x:g}": both(P, B, at, pid, gb, e, i) for x, i in bi.items()}
                    for e in mp[gb]
                },
            }
        r2b["G_perexp_minus_T"] = {
            e: {
                f"{x:g}": both(P, B, vpe_diff, f"R2b_perexp_r{r:g}", f"R2b_T_r{r:g}", gb, e, i)
                for x, i in bi.items()
            }
            for e in ("ht", "htc")
        }
        by_r[f"{r:g}"] = {
            "population": pop,
            "policies": pol,
            "G_tau_minus_itt": g_vals,
            "R_reach_share_at_primary_user_budget": h1_r,
            "r2b": r2b,
        }
    return {
        "description": "R2: every non-visitor weighted r in both arms (r = 1/q, q the unknown "
        "share of non-visitors kept). HT numerators are unchanged; user counts, exposure counts "
        "and budget totals are re-weighted. User budgets at r: the shortest prefix whose weighted "
        "user count reaches u times the weighted total; exposure budgets at r: the shortest "
        "prefix whose weighted planned exposures (weight times e_r) reach b times the total, with "
        "e_r = [mu1 a_hat + r (1 - mu1) e_minus] / [mu1 + r (1 - mu1)] from the training models "
        "(the r = 1 entries here use e_1; the primary r = 1 sets, planned with e, are in "
        "results/headline.json). Estimators: ht = HT-design R2(a) (p_nv as fitted), htc = "
        "HT-design R2(c) (p_nv's odds times (1 - mu0_r)/(1 - mu1_r)), aipw = AIPW-p̂ with "
        "evaluation nuisances re-calibrated to r, dim = difference in means with weighted means. "
        "R2(b): T-learner, reach and per-exposure rankings re-derived at r without refitting "
        "(report-only; the per-exposure ranking's floor is tau_c*'s floor).",
        "r_grid": meta["r_grid"],
        "replicates": int(np.asarray(B["pop"][1]["n_r"]).size),
        "h2_rule_cells": h2["cells"],
        "h2_decision": h2["decision"],
        "by_r": by_r,
    }


def build_fl(P, B, meta, reps) -> dict:
    ours = {}
    for pid in meta["policies"]["fl"]:
        rec = {
            "name": L.POLICY_NAMES[pid],
            "top_1": both(P, B, fl_at, pid, 0),
            "top_50": both(P, B, fl_at, pid, 49),
            "qini": both(P, B, fl_qini, pid),
        }
        if pid in FL_PUBLISHED:
            pub = FL_PUBLISHED[pid]
            rec["published"] = pub
            rec["difference_ours_minus_published"] = {
                k: rec[k]["point"] - pub[k] for k in ("top_1", "top_50", "qini")
            }
            rec["within_tolerance"] = {
                k: abs(rec[k]["point"] - pub[k]) <= FL_TOLERANCE
                for k in ("top_1", "top_50", "qini")
            }
        ours[pid] = rec
    return {
        "description": "S3: Fernández-Loría et al.'s values re-computed on this evaluation set "
        "with their estimator: V(u) = 1000 u (treated visit rate - control visit rate) among the "
        "first max(int(u N), 1) users of the ranking (u = 1%, ..., 100%; ties broken by the "
        "shared seeded key), and the Qini beyond random = mean over u of V(u) - u V(1). Their "
        "split is a random 30% of users; ours is grouped by feature vector, and our models stop "
        "early on the validation fold.",
        "source": FL_SOURCE,
        "tolerance_points": FL_TOLERANCE,
        "tolerance_note": "planning expectation for a split grouped by feature vector; their "
        "published SEs are SEs of differences from their own BATE ranking, not of these values",
        "replicates": reps,
        "n_users": meta["n"],
        "rankings": ours,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["check", "nuisances", "sums", "aggregate"])
    ap.add_argument("--chunks", default=None, help="bootstrap chunks a:b for --stage sums")
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    if args.stage == "check":
        finish(start("check"))
    elif args.stage == "nuisances":
        stage_nuisances(cfg)
    elif args.stage == "sums":
        stage_sums(cfg, args.chunks)
    elif args.stage == "aggregate":
        stage_aggregate(cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
