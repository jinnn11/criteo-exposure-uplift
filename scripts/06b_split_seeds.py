#!/usr/bin/env python
"""R6: the headline readouts under two extra split seeds (PREREGISTRATION.md, section 8).

For each extra seed, a new grouped split by feature vector (same shares, another salt),
then only the headline models are refit with the main run's settings and selections:
p_nv (the HT-design propensity, needed to weight the new evaluation set), the reach
models ê and ê⁻, the selected ITT learner (the DR-learner, with its 2-fold cross-fitted
nuisances) and the selected τc learner (the ratio ITT̂*/max(ê, f) with f at the 0.1th
percentile of ê on the new validation fold). No selection is redone. The new evaluation
set is scored once and evaluated with HT-design (primary) and DiM; AIPW-p̂ would need 15
more evaluation nuisance fits per seed and is left out. 500 paired Poisson replicates.

Everything goes to data/robust_cache/r6_seed{i}/ (never the main run's files) and
results/robustness/r6_split_seed{i}.json.

    uv run python scripts/06b_split_seeds.py --seed-index 1
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import time

import numpy as np
import pyarrow.parquet as pq

from ceu import evaluation as E
from ceu import learners as L
from ceu import robustness as RB
from ceu.audit import auc_delong
from ceu.config import RESULTS, load_config, path, set_thread_caps
from ceu.data import FEATURES, parquet_path
from ceu.effects import clip_p
from ceu.io import write_json
from ceu.nuisance import fit_lgb
from ceu.policy_eval import policy_order, tie_break_key
from ceu.provenance import require_committed
from ceu.splits import EVAL, FIT, VAL, assign_split, straddling_groups

OUT = RESULTS / "robustness"
CODE_PATHS = [
    "scripts/06b_split_seeds.py",
    "src/ceu/robustness.py",
    "src/ceu/evaluation.py",
    "src/ceu/learners.py",
    "src/ceu/nuisance.py",
    "src/ceu/splits.py",
    "src/ceu/policy_eval.py",
    "src/ceu/effects.py",
]
U_COLS = ["hy", "cnt", "vis", "ty", "cn"]
BE_COLS = ["hy", "hd_v", "hd_n", "cnt", "vis", "ty", "cn", "d_v", "d_n"]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit_or_load(cache, name, x_fit, y_fit, x_es, y_es, spec, cfg):
    import lightgbm as lgb

    f = cache / f"{name}.txt"
    if f.exists():
        return lgb.Booster(model_file=str(f))
    t0 = time.time()
    b = fit_lgb(x_fit, y_fit, x_es, y_es, spec, cfg["threads"], cfg["seed"], FEATURES)
    b.save_model(str(f), num_iteration=b.best_iteration)
    log(f"{name}: {b.best_iteration} rounds, {time.time() - t0:.0f} s")
    return lgb.Booster(model_file=str(f))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed-index", type=int, required=True, choices=[1, 2])
    args = ap.parse_args()
    git = require_committed(CODE_PATHS)
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    rc = cfg["robustness"]
    i = args.seed_index
    salt = int(rc["r6_split_salts"][i - 1])
    cache = path(f"data/robust_cache/r6_seed{i}")
    cache.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    cols = [*FEATURES, "treatment", "exposure", "visit", "fv_key"]
    table = pq.read_table(parquet_path(), columns=cols)
    x = np.column_stack([table.column(f).to_numpy() for f in FEATURES])
    t = table.column("treatment").to_numpy()
    d = table.column("exposure").to_numpy()
    y = table.column("visit").to_numpy()
    keys = table.column("fv_key").to_numpy()
    del table
    sp = cfg["split"]
    split = assign_split(keys, salt, sp["eval_share"], sp["val_share_of_train"])
    f_, v_, ev = split == FIT, split == VAL, split == EVAL
    split_info = {
        "salt": salt,
        "validation_salt": salt + 1,
        "rows": {"fit": int(f_.sum()), "validation": int(v_.sum()), "evaluation": int(ev.sum())},
        "evaluation_controls": int((ev & (t == 0)).sum()),
        "straddling_groups": straddling_groups(keys, split),
        "overlap_with_main_evaluation_set": None,
    }
    main_split = np.load(path("data/splits/split.npy"))
    split_info["overlap_with_main_evaluation_set"] = float((main_split[ev] == EVAL).mean())
    log(f"seed {i}: split {split_info['rows']}")

    lg = cfg["lightgbm"]
    tb, nv = t == 1, y == 0
    models, diag = {}, {}
    for name, pop, label, spec in (
        ("p_nv", nv, t, lg["propensity_nv"]),
        ("e", tb, d, lg["default"]),
        ("e_minus", tb & nv, d, lg["default"]),
    ):
        b = fit_or_load(
            cache, name, x[f_ & pop], label[f_ & pop], x[v_ & pop], label[v_ & pop], spec, cfg
        )
        models[name] = b
        pv = b.predict(x[v_ & pop])
        diag[name] = {
            "best_iteration": int(b.current_iteration()),
            "validation_auc": auc_delong(label[v_ & pop].astype(float), pv)["auc"],
        }

    # DR-learner with 2-fold cross-fitted nuisances (as in scripts/03_train.py, fit_dr)
    fold = L.two_folds(keys, cfg["learners"]["crossfit_salt"])
    clip = tuple(cfg["propensity_clip"])
    cf = {}
    for name, pop, label, spec in (
        ("m0_cf", t == 0, y, lg["default"]),
        ("m1_cf", tb, y, lg["default"]),
        ("p_nv_cf", nv, t, lg["propensity_nv"]),
    ):
        fo, fn = cache / f"{name}_fit.npy", cache / f"{name}_val.npy"
        if not (fo.exists() and fn.exists()):
            t0 = time.time()
            oof, new, _, info = L.crossfit_two_fold(
                x[f_],
                label[f_],
                fold[f_],
                pop[f_],
                x[v_ & pop],
                label[v_ & pop],
                spec,
                cfg["threads"],
                cfg["seed"],
                x_new=x[v_],
                feature_names=FEATURES,
            )
            np.save(fo, oof)
            np.save(fn, new)
            log(f"{name}: {[r['best_iteration'] for r in info]} rounds, {time.time() - t0:.0f} s")
        cf[name] = (np.load(fo), np.load(fn))
    g_f = L.aipw_pseudo_outcome(
        y[f_], t[f_], cf["m0_cf"][0], cf["m1_cf"][0], clip_p(cf["p_nv_cf"][0], clip)
    )
    g_v = L.aipw_pseudo_outcome(
        y[v_], t[v_], cf["m0_cf"][1], cf["m1_cf"][1], clip_p(cf["p_nv_cf"][1], clip)
    )
    dr = fit_or_load(cache, "dr_learner", x[f_], g_f, x[v_], g_v, lg["pseudo_outcome"], cfg)
    diag["dr_learner"] = {"best_iteration": int(dr.current_iteration())}
    e_val = models["e"].predict(x[v_])
    floor = float(np.percentile(e_val, 0.1))
    del g_f, g_v

    # score the new evaluation set once (features only), then evaluate
    xe = x[ev]
    sc = {
        "p_nv": models["p_nv"].predict(xe),
        "e": models["e"].predict(xe),
        "e_minus": models["e_minus"].predict(xe),
        "dr": dr.predict(xe),
    }
    sc["ratio"] = L.ratio_score(sc["dr"], sc["e"], floor)
    te, ye, de = t[ev], y[ev], d[ev]
    n = int(ev.sum())
    del x, xe
    cols_ = E.build_columns(te, ye, de, sc["p_nv"], sc["p_nv"], sc["p_nv"], sc["p_nv"], [], clip)
    tie = tie_break_key(n, cfg["tie_break_seed"])
    b = cfg["budgets"]
    pol = {"P4": "e", "P4b": "e_minus", "P8": "dr", "P9": "ratio"}
    plans = {}
    for pid, s in pol.items():
        order = policy_order(sc[s], tie)
        g = E.policy_cut_groups(
            order, sc["e"], {}, {}, b["user_fractions"], b["exposure_fractions"], []
        )
        gc = {"u": U_COLS, "be": BE_COLS}
        if pid == "P9":
            g = {"be": g["be"]}
            gc = {"be": BE_COLS}
        plans[pid] = E.make_plan(pid, order, g, gc, cols_)

    reps, chunk = int(rc["reps"]), int(cfg["bootstrap"]["chunk_reps"])
    seed = int(rc["r6_bootstrap_seed"]) + i

    def run(wt):
        return {p: E.prefix_sums(pl, cols_, wt) for p, pl in plans.items()}, E.totals(cols_, wt)

    point = run(np.ones((n, 1)))
    parts = [run(E.poisson_chunk(n, chunk, seed, c)) for c in range(reps // chunk)]
    log(f"bootstrap done ({reps} replicates)")
    boot_sums = {
        p: {g: np.concatenate([pt[0][p][g] for pt in parts]) for g in point[0][p]} for p in pol
    }
    boot_tot = {k: np.concatenate([pt[1][k] for pt in parts]) for k in point[1]}
    i10 = b["exposure_fractions"].index(b["primary_exposure_fraction"])

    def metrics(sums, tot):
        out = {}
        for est in ("ht", "dim"):
            curve = {
                p: E.value_per_user(sums[p]["u"], U_COLS, tot, est, 1) for p in ("P4", "P4b", "P8")
            }
            vp = {p: E.per_exposure(sums[p]["be"], BE_COLS, tot, est, 1)["vpe"] for p in pol}
            out[est] = {
                "h1": {reach: RB.h1_arrays(curve[reach], curve["P8"]) for reach in ("P4", "P4b")},
                "vpe_itt": vp["P8"][:, i10],
                "vpe_tau": vp["P9"][:, i10],
                "g10": vp["P9"][:, i10] - vp["P8"][:, i10],
            }
        return out

    mp, mb = metrics(*point), metrics(boot_sums, boot_tot)
    res = {}
    for est in ("ht", "dim"):
        res[est] = {
            "h1": {
                reach: RB.summarize_h1(mp[est]["h1"][reach], mb[est]["h1"][reach])
                for reach in ("P4", "P4b")
            },
            "h2": {
                k: E.summary(float(mp[est][k][0]), mb[est][k])
                for k in ("g10", "vpe_itt", "vpe_tau")
            },
        }
    write_json(
        {
            "description": "R6: headline readouts on the evaluation set of an extra split seed. "
            "Only the headline models were refit (p_nv, ê, ê⁻, the DR-learner with its "
            "2-fold cross-fitted nuisances; τc* is the ratio ITT̂*/max(ê, f) with f the 0.1th "
            "percentile of ê on this split's validation fold), with the main run's settings and "
            "selections. Estimators: HT-design (ht) and DiM (dim); AIPW-p̂ not computed. "
            f"{reps} paired Poisson replicates over this split's evaluation users. h1: P4 = ê, "
            "P4b = ê⁻; R10 = R(10%), RQ = R_Q; h2: G(10%) = VPE of τc* minus VPE of ITT* at an "
            "exposure budget of 10% of planned exposures (Σ ê over this evaluation set).",
            "seed_index": i,
            "split": split_info,
            "models": diag,
            "tau_floor": floor,
            "n_users": n,
            "replicates": reps,
            "bootstrap_seed": seed,
            "estimates": res,
            "provenance": {**git, "seconds": round(time.time() - t_start)},
        },
        OUT / f"r6_split_seed{i}.json",
    )
    log(f"wrote results/robustness/r6_split_seed{i}.json ({time.time() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
