#!/usr/bin/env python
"""Model selection on the validation fold with HT-design (PREREGISTRATION.md, section 5).

- ``--stage itt``: validation metrics of P0-P8. ITT* is the S-, T-, X- or DR-learner with
  the highest validation Qini. Writes results/selection.json -> ``itt``.
- ``--stage tau``: validation metrics of P9 (three floors), P10 and P11. tau_c* is the P9
  floor or P10 with the highest validation value per 1,000 paid exposures at an exposure
  budget of 10% of planned exposures. Completes results/selection.json.
- ``--stage boot`` (report-only, after ``tau``): a paired Poisson bootstrap over
  validation users of the selection metrics, with how often each candidate would have
  been chosen. It never changes the choice.
- ``--stage diag`` (report-only, after ``tau``): where the P9 floors bind, the spread of
  P10's training target on validation, and a comparison of the validation and evaluation
  score distributions (scores only; no evaluation outcome is used).

Validation metrics use HT-design: h^Y and h^D from the validation rows' assignment,
exposure and visit, with the training-fitted p_nv clipped as pre-registered. The
``itt`` and ``tau`` stages refuse to run once the evaluation set has been scored, so
the choice is always written before scoring. The assignment, exposure and visit columns
are read from the Parquet file for all rows and cut to the validation rows at once
(``load_validation``, ``stage_diag``): no evaluation outcome is used in any computation
or written anywhere.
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
import pyarrow.parquet as pq

from ceu import learners as L
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.data import parquet_path
from ceu.io import read_json, write_json
from ceu.policy_eval import exposure_prefix, ht_terms, policy_metrics, policy_order
from ceu.splits import VAL

SPLITS = path("data/splits")
VAL_SCORES = path("data/scores/val_scores.parquet")
EVAL_SCORES = path("data/scores/eval_scores.parquet")
SELECTION = RESULTS / "selection.json"
VALID_JSON = RESULTS / "validation.json"
LEARN_JSON = RESULTS / "learners.json"
OUTCOME_COLUMNS = ["row_id", "treatment", "exposure", "visit"]
BASE_POLICIES = ["P0", "P1", "P2", "P3", "P4", "P4b", *L.ITT_CANDIDATES]

RULES = {
    "itt": "highest validation Qini (HT-design; mean over u = 1%, ..., 100% of V(u) - u V(1)) "
    "among P5 (S-learner), P6 (T-learner), P7 (X-learner) and P8 (DR-learner); an exact tie "
    "goes to the earlier learner in that order",
    "tau": "highest validation value per 1,000 paid exposures (HT-design) at an exposure "
    "budget of 10% of planned exposures (sum of e over the validation users) among P9 with "
    "floors at the 0.1th, 1st and 5th percentiles of e on validation, and P10 (floor at the "
    "1st percentile, A5.4); an exact tie goes to the earlier candidate in that order",
    "estimator": "HT-design with p_nv fitted on the training split's non-visitors, clipped to "
    "the pre-registered interval; ties at cut points broken by the shared seeded key (A5.1)",
}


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


def refuse_after_scoring() -> None:
    if EVAL_SCORES.exists():
        sys.exit(
            "refusing: data/scores/eval_scores.parquet exists, so the selection is frozen "
            "(it must be written before the evaluation set is scored)"
        )


def read_scores(p) -> dict[str, np.ndarray]:
    table = pq.read_table(p)
    return {c: table.column(c).to_numpy() for c in table.column_names}


def load_validation(cfg) -> tuple[dict, np.ndarray, np.ndarray, dict]:
    """Validation scores, HT-design terms h^Y and h^D, and a description of the set."""
    vs = read_scores(VAL_SCORES)
    split = np.load(SPLITS / "split.npy")
    v = split == VAL
    table = pq.read_table(parquet_path(), columns=OUTCOME_COLUMNS)
    d = {c: table.column(c).to_numpy()[v] for c in OUTCOME_COLUMNS}
    if not np.array_equal(d["row_id"], vs["row_id"]):
        raise RuntimeError("validation scores are not aligned with the validation rows")
    clip = tuple(cfg["propensity_clip"])
    hy, hd = ht_terms(d["treatment"], d["visit"], d["exposure"], vs["p_nv"], clip)
    p = vs["p_nv"]
    info = {
        "rows": int(v.sum()),
        "treated": int(d["treatment"].sum()),
        "visitors": int(d["visit"].sum()),
        "exposed": int(d["exposure"].sum()),
        "p_nv_range": [float(p.min()), float(p.max())],
        "p_nv_clip_rate": float(((p < clip[0]) | (p > clip[1])).mean()),
        "propensity_clip": list(clip),
        "planned_exposures_e_all": float(vs["e"].sum()),
        "ht_realized_exposures_all": float(hd.sum()),
        "ht_value_all_per_1000_users": float(1000.0 * hy.sum() / hy.size),
        "validation_scores_sha256": sha256(VAL_SCORES),
    }
    return vs, hy, hd, info


def metrics_for(cfg, vs: dict, hy, hd, pids: list[str]) -> dict:
    b = cfg["budgets"]
    out = {}
    for pid in pids:
        col = L.POLICY_COLUMNS[pid]
        m = policy_metrics(
            vs[col], vs["tie_key"], hy, hd, vs["e"], b["user_fractions"], b["exposure_fractions"]
        )
        out[pid] = {"name": L.POLICY_NAMES[pid], "column": col, **m}
    return out


def write_validation(info: dict, met: dict) -> None:
    val = read_json(VALID_JSON) if VALID_JSON.exists() else {}
    val["description"] = (
        "Validation-fold metrics of every policy, HT-design (h^Y, h^D with the training p_nv). "
        "Used only to select ITT* and tau_c* (results/selection.json); never a reported result."
    )
    val["set"] = info
    val.setdefault("policies", {}).update(met)
    val["policies"] = {k: val["policies"][k] for k in L.POLICY_COLUMNS if k in val["policies"]}
    write_json(val, VALID_JSON)


def stage_itt(cfg) -> None:
    refuse_after_scoring()
    vs, hy, hd, info = load_validation(cfg)
    met = metrics_for(cfg, vs, hy, hd, BASE_POLICIES)
    write_validation(info, met)
    qinis = {pid: met[pid]["qini"] for pid in L.ITT_CANDIDATES}
    best = L.select_best(qinis)
    sel = {
        "description": "Choices made on the validation fold before the evaluation set was "
        "scored. 03_train.py --parts score refuses to run until 'complete' is true; the "
        "evaluation script must refuse to run if this file changed after scoring "
        "(results/manifest.json -> evaluation_scores.selection_sha256).",
        "rules": RULES,
        "itt": {
            "metric": "validation Qini, incremental visits per 1,000 users above random (HT-design)",
            "candidates": qinis,
            "selected": best,
            "selected_column": L.POLICY_COLUMNS[best],
            "selected_name": L.POLICY_NAMES[best],
            "validation_scores_sha256": info["validation_scores_sha256"],
            "written_utc": now_utc(),
        },
        "complete": False,
    }
    write_json(sel, SELECTION)
    log(f"ITT*: {best} ({L.POLICY_NAMES[best]}); validation Qinis {qinis}")


def stage_tau(cfg) -> None:
    refuse_after_scoring()
    if not SELECTION.exists() or "itt" not in read_json(SELECTION):
        sys.exit("results/selection.json has no ITT choice; run --stage itt first")
    sel = read_json(SELECTION)
    vs, hy, hd, info = load_validation(cfg)
    lam_ids = [f"P11_{L.lambda_key(lam)}" for lam in cfg["lambda_grid"]]
    missing = [
        L.POLICY_COLUMNS[p] for p in [*L.TAU_CANDIDATES, *lam_ids] if L.POLICY_COLUMNS[p] not in vs
    ]
    if missing:
        sys.exit(f"validation scores lack {missing}; run 03_train.py --parts tau first")
    met = metrics_for(cfg, vs, hy, hd, [*L.TAU_CANDIDATES, *lam_ids])
    write_validation(info, met)
    key = f"{cfg['budgets']['primary_exposure_fraction']:g}"
    vpe = {
        pid: met[pid]["per_exposure_budget"][key]["vpe_per_1000_exposures"]
        for pid in L.TAU_CANDIDATES
    }
    best = L.select_best(vpe)
    learn = read_json(LEARN_JSON)
    if learn["dr_wald"]["settings"]["itt_star"] != sel["itt"]["selected"]:
        sys.exit("P10 was fit with a different ITT*; re-run 03_train.py --parts tau")
    sel["tau"] = {
        "metric": "validation value per 1,000 paid exposures at an exposure budget of "
        f"{float(key):.0%} of planned exposures (HT-design)",
        "exposure_budget": float(key),
        "candidates": vpe,
        "selected": best,
        "selected_column": L.POLICY_COLUMNS[best],
        "selected_name": L.POLICY_NAMES[best],
        "floors": learn["tau_floors"]["values"],
        "floor_rule": learn["tau_floors"]["rule"],
        "p10_floor": learn["dr_wald"]["floor"],
        "itt_star_used_by_p9_p10_p11": sel["itt"]["selected"],
        "validation_scores_sha256": info["validation_scores_sha256"],
        "written_utc": now_utc(),
    }
    sel["complete"] = True
    write_json(sel, SELECTION)
    log(f"tau_c*: {best} ({L.POLICY_NAMES[best]}); validation VPE at {key}: {vpe}")


# ---------------------------------------------------------------------------
# Report-only: how firm is the choice? (paired Poisson bootstrap over validation users)
# ---------------------------------------------------------------------------
def stage_boot(cfg) -> None:
    sel = read_json(SELECTION)
    if not sel.get("complete"):
        sys.exit("selection is not complete")
    reps = int(cfg["bootstrap"]["robustness_reps"])
    chunk = int(cfg["bootstrap"]["chunk_reps"])
    seed = int(cfg["bootstrap"]["validation_seed"])
    vs, hy, hd, info = load_validation(cfg)
    if info["validation_scores_sha256"] != sel["tau"]["validation_scores_sha256"]:
        sys.exit("validation scores changed since the selection was written")
    n = hy.size
    pcts = np.arange(1, 101)
    ks = -(-(pcts * n) // 100)  # ceil(u n), the fixed full-sample cut points
    starts = np.concatenate([[0], ks[:-1]])
    b = float(sel["tau"]["exposure_budget"])
    ends = np.concatenate([ks[:-1], [n]])
    prep = {}
    for pid in [*L.ITT_CANDIDATES, *L.TAU_CANDIDATES]:
        order = policy_order(vs[L.POLICY_COLUMNS[pid]], vs["tie_key"])
        k_b = exposure_prefix(np.cumsum(vs["e"][order]), float(vs["e"].sum()), b)
        # Sort row indices inside each fixed segment (and inside the budget prefix), so two
        # policies that select the same users get bit-identical sums in every replicate.
        seg_order = np.concatenate([np.sort(order[a:z]) for a, z in zip(starts, ends, strict=True)])
        prefix = np.sort(order[:k_b])
        prep[pid] = (seg_order, hy[seg_order], prefix, k_b)
    rng = np.random.default_rng(seed)
    qini = {pid: [] for pid in L.ITT_CANDIDATES}
    vpe = {pid: [] for pid in L.TAU_CANDIDATES}
    t0 = time.time()
    for c0 in range(0, reps, chunk):
        w = rng.poisson(1.0, size=(min(chunk, reps - c0), n)).astype(np.uint8)
        wsum = w.sum(axis=1, dtype=np.float64)
        for pid in L.ITT_CANDIDATES:
            order, hys, _, _ = prep[pid]
            wp = w[:, order]
            seg = np.stack([np.add.reduceat(wp[r] * hys, starts) for r in range(wp.shape[0])])
            v = 1000.0 * np.cumsum(seg, axis=1) / wsum[:, None]
            qini[pid].append(v.mean(axis=1) - v[:, -1] * (pcts / 100.0).mean())
        for pid in L.TAU_CANDIDATES:
            _, _, prefix, _ = prep[pid]
            wp = w[:, prefix].astype(np.float64)
            vpe[pid].append(1000.0 * (wp @ hy[prefix]) / (wp @ hd[prefix]))
        log(f"validation bootstrap: {c0 + w.shape[0]}/{reps} replicates, {time.time() - t0:.0f} s")
    qini = {k: np.concatenate(v) for k, v in qini.items()}
    vpe = {k: np.concatenate(v) for k, v in vpe.items()}

    def summary(draws: dict, chosen: str) -> dict:
        names = list(draws)
        mat = np.column_stack([draws[k] for k in names])
        # argmax takes the first maximum, so exact ties go to the earlier candidate, as in
        # the selection rule
        wins = np.bincount(mat.argmax(axis=1), minlength=len(names)) / mat.shape[0]
        out = {
            "selected": chosen,
            "ci95": {k: np.percentile(draws[k], [2.5, 97.5]).tolist() for k in names},
            "paired_difference_selected_minus_other": {},
            "share_of_replicates_each_candidate_is_best": dict(
                zip(names, wins.tolist(), strict=True)
            ),
        }
        for k in names:
            if k == chosen:
                continue
            diff = draws[chosen] - draws[k]
            out["paired_difference_selected_minus_other"][k] = {
                "ci95": np.percentile(diff, [2.5, 97.5]).tolist(),
                "share_of_replicates_above_0": float((diff > 0).mean()),
                "share_of_replicates_exactly_tied": float((diff == 0).mean()),
            }
        return out

    val = read_json(VALID_JSON)
    val["selection_bootstrap"] = {
        "description": "Report-only: paired Poisson bootstrap over validation users (row-level "
        "weights), cut points fixed at their full-sample values, indices sorted inside each "
        "fixed segment so that policies selecting the same users tie exactly; the selection "
        "rule uses the point estimates and is not changed by this.",
        "replicates": reps,
        "seed": seed,
        "itt_qini": summary(qini, sel["itt"]["selected"]),
        "tau_vpe": summary(vpe, sel["tau"]["selected"]),
        "written_utc": now_utc(),
    }
    write_json(val, VALID_JSON)
    log("selection bootstrap written to results/validation.json")


def stage_diag(cfg) -> None:
    """Report-only diagnostics of the tau_c candidates; never changes the choice."""
    sel = read_json(SELECTION)
    if not sel.get("complete"):
        sys.exit("selection is not complete")
    vs, hy, hd, info = load_validation(cfg)
    floors = sel["tau"]["floors"]
    itt = vs[sel["itt"]["selected_column"]]
    b_keys = [f"{b:g}" for b in cfg["budgets"]["exposure_fractions"]]
    val = read_json(VALID_JSON)
    pol = val["policies"]
    n = itt.size
    k_small = min(pol[pid]["per_exposure_budget"][b_keys[0]]["k"] for pid in L.TAU_RATIO)
    floor_rows = {}
    for pid in L.TAU_RATIO:
        key = pid.split("_", 1)[1]
        below = vs["e"] < floors[key]
        order = policy_order(vs[L.POLICY_COLUMNS[pid]], vs["tie_key"])
        pos = np.empty(n, dtype=np.int64)
        pos[order] = np.arange(n)
        floor_rows[pid] = {
            "floor": floors[key],
            "users_below_floor": int(below.sum()),
            "itt_star_positive_among_them": int((itt[below] > 0).sum()),
            "last_position_of_users_below_the_largest_floor": int(
                pos[vs["e"] < max(floors.values())].max() + 1
            ),
            "budgeted_users_by_exposure_budget": {
                b: pol[pid]["per_exposure_budget"][b]["k"] for b in b_keys
            },
        }
    same_sets = all(
        len({pol[pid]["per_exposure_budget"][b]["k"] for pid in L.TAU_RATIO}) == 1
        and len(
            {pol[pid]["per_exposure_budget"][b]["vpe_per_1000_exposures"] for pid in L.TAU_RATIO}
        )
        == 1
        for b in b_keys
    )
    # P10's training target on the validation rows (the early-stopping set), rebuilt from
    # the cached cross-fitted nuisances exactly as 03_train.py --parts tau builds it
    split = np.load(SPLITS / "split.npy")
    v = split == VAL
    table = pq.read_table(parquet_path(), columns=["treatment", "visit", "exposure"])
    t, y, dd = (table.column(c).to_numpy()[v] for c in ("treatment", "visit", "exposure"))
    cache = path("data/learner_cache")
    m0, m1, e_cf = (np.load(cache / f"{nm}_val.npy") for nm in ("m0_cf", "m1_cf", "e_cf"))
    p = np.clip(np.load(cache / "p_nv_cf_val.npy"), *cfg["propensity_clip"])
    f10 = sel["tau"]["p10_floor"]
    theta = L.ratio_score(itt, vs["e"], f10)
    psi = L.dr_wald_pseudo_outcome(
        L.aipw_pseudo_outcome(y, t, m0, m1, p), L.exposure_pseudo_outcome(dd, t, e_cf, p),
        theta, e_cf, f10,
    )  # fmt: skip
    p10 = vs[L.POLICY_COLUMNS["P10"]]
    # Scoring-path check: validation vs evaluation score distributions (no outcomes)
    ev = pq.read_table(EVAL_SCORES)
    qs = [0.1, 0.5, 0.9]
    dist = {}
    for c in [
        "p_nv",
        "mu0",
        "mu1",
        "e",
        "e_minus",
        *[L.POLICY_COLUMNS[k] for k in ["P5", "P6", "P7", "P8", "P9_f0.1", "P10"]],
    ]:
        a, b = vs[c], ev.column(c).to_numpy()
        dist[c] = {
            "validation_quantiles_10_50_90": np.quantile(a, qs).tolist(),
            "evaluation_quantiles_10_50_90": np.quantile(b, qs).tolist(),
            "validation_mean": float(a.mean()),
            "evaluation_mean": float(b.mean()),
        }
    val["diagnostics"] = {
        "description": "Report-only. Where the P9 floors bind, the spread of P10's training "
        "target on the validation rows, and validation vs evaluation score distributions "
        "(scores only, no evaluation outcome). Nothing here changes the selection.",
        "itt_star": sel["itt"]["selected"],
        "itt_star_positive_share_validation": float((itt > 0).mean()),
        "e_validation_quantiles_10_50_90": np.quantile(vs["e"], qs).tolist(),
        "p9_floors": floor_rows,
        "p9_floors_select_identical_sets_at_every_exposure_budget": bool(same_sets),
        "smallest_exposure_budget_prefix": {
            "budget": float(b_keys[0]),
            "k": int(k_small),
            "share_of_users": k_small / n,
        },
        "p10": {
            "distinct_validation_scores": int(np.unique(p10).size),
            "psi_validation_min": float(psi.min()),
            "psi_validation_max": float(psi.max()),
            "psi_validation_sd": float(psi.std()),
            "psi_validation_rows_above_1000_in_absolute_value": int((np.abs(psi) > 1000).sum()),
        },
        "score_distributions": dist,
        "written_utc": now_utc(),
    }
    write_json(val, VALID_JSON)
    log(f"diagnostics written; P9 floors select identical sets: {same_sets}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", required=True, choices=["itt", "tau", "boot", "diag"])
    args = ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    {"itt": stage_itt, "tau": stage_tau, "boot": stage_boot, "diag": stage_diag}[args.stage](cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
