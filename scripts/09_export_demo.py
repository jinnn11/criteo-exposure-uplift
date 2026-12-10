#!/usr/bin/env python
"""Export the budget planner's data (docs/data/curves.json) from the demo sums.

The sums come from ``scripts/06_robustness.py --part sums --pass demo``: HT-design prefix sums
along each policy's order at 200 budgets (0.25% to 50% in steps of 0.25%), for every
non-visitor weight r in {1, 5, 20} and three budget modes: a share of users ('u'), a share of
planned exposures ('b') and a share of planned mixed cost, lambda per user plus planned
exposures ('m{lambda}'). The bootstrap is the first 500 replicates of the headline draw.

Per policy, mode, r and budget the file holds, with 2.5 and 97.5 percentiles:
- ``visits``: incremental visits per 1,000 users of the (re-weighted) population;
- ``exp``: paid exposures per 1,000 users of the population (HT-design estimate);
- ``vpe``: incremental visits per 1,000 paid exposures;
and ``users``, users targeted per 1,000 users of the population (point only). Non-visitors
carry weight r in user counts, exposure counts and totals; HT numerators are unchanged (R2).
Aggregates only: no row-level data.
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


def metrics(a: np.ndarray, cols: list[str], tot: dict, r: float) -> dict[str, np.ndarray]:
    """Per-replicate metrics from prefix sums ``a`` (replicates, cuts, columns)."""
    c = {k: a[:, :, i] for i, k in enumerate(cols)}
    n_r = (tot["vis"] + r * (tot["cnt"] - tot["vis"]))[:, None]
    exp = c["hd_v"] + r * c["hd_n"]
    users = c["vis"] + r * (c["cnt"] - c["vis"])
    with np.errstate(divide="ignore", invalid="ignore"):
        vpe = np.where(exp > 0, 1000 * c["hy"] / exp, np.nan)
    return {
        "visits": 1000 * c["hy"] / n_r,
        "exp": 1000 * exp / n_r,
        "vpe": vpe,
        "users": 1000 * users / n_r,
    }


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
            entry = {}
            for k in ("visits", "exp", "vpe"):
                entry[k] = _r(mp[k][0])
                lo, hi = np.nanpercentile(mb[k], [2.5, 97.5], axis=0)
                entry[f"{k}_lo"] = _r(lo)
                entry[f"{k}_hi"] = _r(hi)
            entry["users"] = _r(mp["users"][0])
            curves.setdefault(mode, {}).setdefault(r, {})[p] = entry
    n_rep = int(next(iter(tb.values())).shape[0])
    return {
        "meta": {
            "description": "Budget planner data: HT-design estimates on the evaluation set of "
            "Criteo Uplift v2.1 (released file), per policy, budget mode, non-visitor weight r "
            "and budget, with 95% percentile intervals from a paired Poisson bootstrap over users "
            f"({n_rep} replicates, the first of the headline draw). Relative comparisons on "
            "Criteo's released (subsampled) data; absolute rates are not real-world rates.",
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
