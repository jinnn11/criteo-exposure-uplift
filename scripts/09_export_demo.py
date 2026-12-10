#!/usr/bin/env python
"""Export the budget planner's data (docs/data/curves.json) from the demo sums.

The sums come from ``scripts/06_robustness.py --part sums --pass demo``: prefix sums along
each policy's order at 200 budgets (0.25% to 50% in steps of 0.25%), for every non-visitor
weight r in {1, 5, 20} and three budget modes: a share of users ('u'), a share of planned
exposures ('b') and a share of planned mixed cost, lambda per user plus planned exposures
('m{lambda}'). The bootstrap is the first 500 replicates of the headline draw.

Per policy, mode, r and budget the file holds ``users``, users targeted per 1,000 users of
the (re-weighted) population (point only), and for each of four estimators of policy value
(``ht`` HT-design, the primary; ``dim`` the difference in means; ``aipw`` AIPW-p̂ with the
evaluation nuisances re-calibrated to r; ``htc`` HT-design R2(c), its odds factor corrected
at r), with 2.5 and 97.5 percentiles:
- ``visits``: incremental visits per 1,000 users of the population;
- ``exp``: paid exposures per 1,000 users of the population;
- ``vpe``: incremental visits per 1,000 paid exposures.
The formulas are those of ``ceu.evaluation.per_exposure``. Non-visitors carry weight r in
user counts, exposure counts and totals; HT numerators are unchanged (R2). Aggregates only:
no row-level data.
"""

from __future__ import annotations

import ceu  # noqa: F401  (sets thread caps before numpy loads)

# isort: split
import argparse
import importlib.util
import json
import sys

import numpy as np

from ceu import learners as L
from ceu.config import ROOT, load_config, set_thread_caps
from ceu.provenance import require_committed

CODE_PATHS = ["scripts/09_export_demo.py", "scripts/06_robustness.py", "src/ceu/evaluation.py"]
OUT = ROOT / "docs" / "data" / "curves.json"
NAMES = {
    "P0": "Random",
    "P1": "Baseline μ̂0 (control visit rate)",
    "P3": "Response μ̂1 (treated visit rate)",
    "P4": "Reach ê",
    "P4b": "Reach ê⁻ (fit on non-visitors)",
}


def _robustness_module():
    spec = importlib.util.spec_from_file_location("r06", ROOT / "scripts" / "06_robustness.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _r(x: np.ndarray) -> list:
    """Four significant digits; NaN as null."""
    return [None if not np.isfinite(v) else float(f"{v:.4g}") for v in np.asarray(x, float)]


ESTIMATORS = {
    "ht": "HT-design (primary)",
    "dim": "DiM (difference in means)",
    "aipw": "AIPW-p̂ (covariate-adjusted)",
    "htc": "HT-design R2(c) (odds factor corrected at r)",
}


def metrics(a: np.ndarray, cols: list[str], tot: dict, r: float) -> dict:
    """Per-replicate metrics from prefix sums ``a`` (replicates, cuts, columns): users
    targeted, and incremental visits, paid exposures and VPE under each estimator."""
    c = {k: a[:, :, i] for i, k in enumerate(cols)}
    rc = f"{r:g}"
    n_r = (tot["vis"] + r * (tot["cnt"] - tot["vis"]))[:, None]
    users = c["vis"] + r * (c["cnt"] - c["vis"])
    treated = c["ty"] + r * ((c["cnt"] - c["vis"]) - c["cn"])
    control = (c["vis"] - c["ty"]) + r * c["cn"]
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = c["ty"] / treated - (c["vis"] - c["ty"]) / control
        exposed_share = (c["d_v"] + r * c["d_n"]) / treated
    num = {
        "ht": c["hy"],
        "dim": users * lift,
        "aipw": c[f"gy_r{rc}"],
        "htc": c[f"hy_c{rc}"],
    }
    den = {
        "ht": c["hd_v"] + r * c["hd_n"],
        "dim": users * exposed_share,
        "aipw": c[f"gd_r{rc}"],
        "htc": c[f"hdc{rc}_v"] + r * c[f"hdc{rc}_n"],
    }
    out: dict = {"users": 1000 * users / n_r}
    for e in ESTIMATORS:
        with np.errstate(divide="ignore", invalid="ignore"):
            vpe = np.where(den[e] != 0, 1000 * num[e] / den[e], np.nan)
        out[e] = {"visits": 1000 * num[e] / n_r, "exp": 1000 * den[e] / n_r, "vpe": vpe}
    return out


def build(cfg) -> dict:
    r06 = _robustness_module()
    gp, tp, gb, tb, meta = r06.load_pass(cfg, "demo")
    facts = meta["facts"]
    sel = json.loads((ROOT / "results" / "selection.json").read_text())
    itt, tau = sel["itt"]["selected"], sel["tau"]["selected"]
    names = {
        **NAMES,
        itt: f"ITT* ({L.POLICY_NAMES[itt]})",
        tau: "τc* (per-exposure ratio)",
        **{f"P11_{L.lambda_key(x)}": f"Mixed-cost ranking (λ = {x:g})" for x in facts["lambdas"]},
    }
    curves: dict = {}
    for p, groups in gp.items():
        for g, a_point in groups.items():
            mode, r = g.rsplit("_r", 1)
            cols = facts["group_cols"][p][g]
            mp = metrics(a_point, cols, tp, float(r))
            mb = metrics(gb[p][g], cols, tb, float(r))
            entry: dict = {"users": _r(mp["users"][0])}
            for e in ESTIMATORS:
                entry[e] = {}
                for k in ("visits", "exp", "vpe"):
                    entry[e][k] = _r(mp[e][k][0])
                    with np.errstate(invalid="ignore"):
                        lo, hi = np.nanpercentile(mb[e][k], [2.5, 97.5], axis=0)
                    entry[e][f"{k}_lo"] = _r(lo)
                    entry[e][f"{k}_hi"] = _r(hi)
            curves.setdefault(mode, {}).setdefault(r, {})[p] = entry
    n_rep = int(next(iter(tb.values())).shape[0])
    return {
        "meta": {
            "description": "Budget planner data: estimates on the evaluation set of Criteo "
            "Uplift v2.1 (released file) under four estimators of policy value, per policy, "
            "budget mode, non-visitor weight r and budget, with 95% percentile intervals from a "
            f"paired Poisson bootstrap over users ({n_rep} replicates, the first of the headline "
            "draw). Relative comparisons on Criteo's released (subsampled) data; absolute rates "
            "are not real-world rates.",
            "estimators": ESTIMATORS,
            "primary_estimator": "ht",
            "license": "CC BY-NC-SA 4.0 (derived from the Criteo Uplift Prediction Dataset v2.1)",
            "grid": facts["grid"],
            "r": facts["r"],
            "lambdas": facts["lambdas"],
            "modes": {
                "u": "budget = share of users targeted",
                "b": "budget = share of planned exposures (e-hat at r = 1, the R2 cost model "
                "e_r otherwise)",
                **{
                    f"m{x:g}": f"budget = share of planned mixed cost, {x:g} per user plus "
                    "planned exposures"
                    for x in facts["lambdas"]
                },
            },
            "evaluation_users": facts["n_users"],
            "replicates": n_rep,
            "itt_star": itt,
            "tau_star": tau,
        },
        "policies": {p: names[p] for p in gp},
        "curves": curves,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args()
    cfg = load_config()
    set_thread_caps(cfg["threads"])
    prov = require_committed(CODE_PATHS)
    out = build(cfg)
    out["meta"]["git_head"] = prov.get("git_head")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
