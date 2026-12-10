"""One replication of the release-pipeline simulation, and the fingerprint that keys its cache.

``run_rep`` samples one release of a grid cell, fits the nuisances as on the real file
(and takes oracle nuisances from the true strata), and computes every Result 0
estimator, the footprint shares, the balance check and the footprint slope. Its output
depends only on the settings in ``rep_settings`` and on the code hashed by
``code_sha256``, so ``scripts/02b_pipeline_sim.py`` caches each replication under that
fingerprint and never reuses a replication computed with other settings or code.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
import zlib

import numpy as np

from ceu import audit as A
from ceu import pipeline_sim as S
from ceu import result0 as R
from ceu.config import ROOT
from ceu.data import _mix64_array
from ceu.effects import bucket_sums, total_sums
from ceu.nuisance import crossfit_lgb

DESIGN_SEED = {3: 103, 8: 108}
VARIANTS = ("per_test", "unequal_arms")
# Files whose code computes a replication; any edit to them changes the fingerprint.
CODE_FILES = [
    "src/ceu/pipeline_sim.py",
    "src/ceu/sim_run.py",
    "src/ceu/result0.py",
    "src/ceu/effects.py",
    "src/ceu/nuisance.py",
]
# Helpers used from ceu.audit and ceu.data (modules that also hold unrelated code).
AUDIT_HELPERS = (A.auc_delong, A.quantile_bins, A.hash_unit, A.grouped_folds, _mix64_array)


def code_sha256() -> str:
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(f.encode())
        h.update((ROOT / f).read_bytes())
    for fn in AUDIT_HELPERS:
        h.update(inspect.getsource(fn).encode())
    return h.hexdigest()


def library_versions() -> dict[str, str]:
    import lightgbm
    import scipy

    return {"numpy": np.__version__, "scipy": scipy.__version__, "lightgbm": lightgbm.__version__}


def rep_settings(
    cfg: dict,
    variant: str,
    K: int,
    q: float,
    rep: int,
    n_release: int,
    targets: dict,
    fit: bool,
    z_target: float | None,
) -> dict:
    """Everything besides the code that determines one replication's output."""
    return {
        "variant": variant,
        "K": K,
        "q": q,
        "rep": rep,
        "n_release": n_release,
        "fit": fit,
        "design_seed": DESIGN_SEED[K],
        "seed": cfg["seed"],
        "threads": cfg["threads"],
        "targets": targets,
        "z_target_x_test_nonvisitors": z_target,
        "lightgbm": {k: cfg["lightgbm"][k] for k in ("propensity_nv", "default")},
        "propensity_clip": cfg["propensity_clip"],
        "r_headline": cfg["r_headline"],
        "crossfit_inner_val_share": cfg["audit"]["crossfit_inner_val_share"],
        "weighted_balance_max_abs_z": cfg["audit"]["weighted_balance_max_abs_z"],
        "libraries": library_versions(),
    }


def fingerprint(settings: dict) -> dict:
    fp = {"settings": settings, "code_sha256": code_sha256()}
    fp["key"] = hashlib.sha256(json.dumps(fp, sort_keys=True).encode()).hexdigest()[:16]
    return fp


def rep_seed(cfg: dict, variant: str, K: int, q: float, rep: int) -> int:
    # The main grid keeps its original seeds; other variants get their own streams.
    tag = f"{K}-{q}-{rep}" if variant == "per_test" else f"{variant}-{K}-{q}-{rep}"
    return zlib.crc32(tag.encode()) + cfg["seed"]


def cell_design(
    variant: str, K: int, q: float, targets: dict, z_target: float | None, n_release: int
) -> tuple[S.Design, S.Params, dict]:
    """The calibrated design of one grid cell."""
    base = S.make_design(K, DESIGN_SEED[K])
    if variant == "per_test":
        par, calib = S.calibrate(base, q, targets)
        return base, par, calib
    if variant == "unequal_arms":
        return S.calibrate_unequal(base, q, targets, z_target, n_release)
    raise ValueError(f"unknown variant {variant!r}")


def post_strata(x: np.ndarray) -> tuple[np.ndarray, int]:
    """x_test x x_act decile cells (the simulation's analogue of f6 x f7)."""
    codes = []
    for j in (1, 0):
        _, inv = np.unique(A.quantile_bins(x[:, j].astype(np.float64)), return_inverse=True)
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


def run_rep(
    cfg,
    K: int,
    q: float,
    rep: int,
    n_release: int,
    targets,
    fit: bool,
    variant: str = "per_test",
    z_target: float | None = None,
) -> dict:
    design, par, calib = cell_design(variant, K, q, targets, z_target, n_release)
    n_orig = S.n_orig_for_release(design, par, q, n_release)
    tr = S.truth(design, par, q, n_orig)
    seed = rep_seed(cfg, variant, K, q, rep)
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
            "p_nv_among_nonvisitors": A.auc_delong(rel.t[nv], o["p_nv"][nv])["auc"],
            "p_all_all_rows": A.auc_delong(rel.t, o["p_all"])["auc"],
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
            "p_nv_among_nonvisitors": A.auc_delong(rel.t[nv], fits["p_nv"][nv])["auc"],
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
