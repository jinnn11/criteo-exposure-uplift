#!/usr/bin/env python
"""Figures from results/*.json. Today: the draft Result 0 audit figure (figures/audit.png)."""

from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np

from ceu.config import RESULTS
from ceu.data import FEATURES
from ceu.io import read_json
from ceu.plotting import HIGHLIGHT, INK, MUTED, SERIES, save, style

FOREST = [  # (key in audit.json effects.estimates, label)
    ("dim", "Difference in means"),
    ("ht_lgb", "HT-design (primary)"),
    ("ht_lgb_r1", "HT-design, R2(c) r = 1"),
    ("ht_lgb_r20", "HT-design, R2(c) r = 20"),
    ("cupac", "CUPAC"),
    ("lin", "Lin regression"),
    ("aipw_085", "AIPW, p = 0.85"),
    ("aipw_phat", "AIPW, all-rows p"),
    ("poststrat", "Post-strat. f6 x f7"),
]
SIM = [  # (estimator key in pipeline_sim.json, label)
    ("dim", "Difference in means"),
    ("ht_lgb", "HT-design"),
    ("ht_lgb_trueq", "HT-design, corrected at true q"),
    ("aipw_phat", "AIPW, all-rows p"),
    ("cupac", "CUPAC"),
    ("lin", "Lin regression"),
]


def audit_figure() -> None:
    audit = read_json(RESULTS / "audit.json")
    sim = read_json(RESULTS / "pipeline_sim.json")
    style()
    fig, ax = plt.subplots(
        1, 4, figsize=(15, 4.2), gridspec_kw={"width_ratios": [1.1, 1, 1.2, 1.1]}
    )
    # (a) per-feature z by population
    bal = audit["balance"]["features"]
    yy = np.arange(len(FEATURES))
    for i, pop in enumerate(("all_rows", "nonvisitors", "visitors")):
        z = [bal[f][pop]["z"] for f in FEATURES]
        ax[0].scatter(z, yy + (i - 1) * 0.22, s=14, color=SERIES[pop], label=pop.replace("_", " "))
    for v in (-5, 5):
        ax[0].axvline(v, color=MUTED, lw=0.8, ls="--")
    ax[0].axvline(0, color=INK, lw=0.6)
    ax[0].set_yticks(yy, FEATURES)
    ax[0].invert_yaxis()
    ax[0].set_xlabel("Welch z, treated minus control")
    ax[0].set_title("(a) Feature balance by population")
    ax[0].legend(loc="lower right", fontsize=8)
    # (b) footprint test
    fp = audit["footprint"]
    g = np.array([b["mean_G"] for b in fp["binned"]])
    lx = np.array([b["mean_L"] for b in fp["binned"]])
    se = np.array([b["se_L"] for b in fp["binned"]])
    ax[1].errorbar(g, lx, yerr=1.96 * se, fmt="o", ms=3.5, color=SERIES["all_rows"], lw=0.8)
    xs = np.linspace(g.min(), g.max(), 10)
    ax[1].plot(xs, lx.mean() + fp["slope"] * (xs - g.mean()), color=HIGHLIGHT, lw=1)
    lo, hi = fp["slope_ci95"]
    ax[1].text(
        0.03,
        0.95,
        f"slope {fp['slope']:.2f} [{lo:.2f}, {hi:.2f}]",
        transform=ax[1].transAxes,
        color=HIGHLIGHT,
        va="top",
        fontsize=8,
    )
    ax[1].axhline(0, color=MUTED, lw=0.6)
    ax[1].set_xlabel("log[(1 - mu0(x)) / (1 - mu1(x))], 20 bins")
    ax[1].set_ylabel("logit p(x) - logit(0.85)")
    ax[1].set_title("(b) Footprint test, all rows")
    # (c) forest plot of the released-file lift
    est = audit["effects"]["estimates"]
    for i, (k, _lab) in enumerate(FOREST):
        e = est[k]
        c = HIGHLIGHT if k == "ht_lgb" else INK
        ax[2].errorbar(
            100 * e["rel"],
            i,
            xerr=[[100 * (e["rel"] - e["rel_ci95"][0])], [100 * (e["rel_ci95"][1] - e["rel"])]],
            fmt="o",
            ms=4,
            color=c,
            lw=1,
        )
    ax[2].set_yticks(range(len(FOREST)), [lab for _, lab in FOREST])
    ax[2].invert_yaxis()
    ax[2].set_xlabel("Relative visit lift, % (95% bootstrap CI)")
    q = audit["effects"]["F"]["quoted"]
    ax[2].set_title("(c) Released file: lift by estimator")
    ax[2].text(
        0.02,
        -0.2,
        f"Footprint share F ({q['version']}): {100 * q['point']:.0f}% "
        f"[{100 * q['ci95'][0]:.0f}, {100 * q['ci95'][1]:.0f}]; {q['reading']}",
        transform=ax[2].transAxes,
        color=HIGHLIGHT,
        fontsize=7.5,
        va="top",
        wrap=True,
    )
    # (d) simulation bias by q (K = 8, fitted nuisances)
    cells = [c for c in sim["cells"] if c["K"] == 8 and "fitted" in c]
    qs = [c["q"] for c in cells]
    for k, lab in SIM:
        b = [c["fitted"]["bias_vs_truth"][k]["bias_pts"] for c in cells]
        ax[3].plot(
            range(len(qs)),
            b,
            marker="o",
            ms=3.5,
            lw=1,
            label=lab,
            color=HIGHLIGHT if k == "ht_lgb" else None,
        )
    ax[3].axhline(0, color=INK, lw=0.6)
    ax[3].set_xticks(range(len(qs)), [f"{q:g}" for q in qs])
    ax[3].set_xlabel("Share of non-visitors kept, q (8 pooled tests)")
    ax[3].set_ylabel("Bias in relative lift, points")
    ax[3].set_title("(d) Simulated release: bias vs known truth")
    ax[3].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "audit")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default="audit")
    args = ap.parse_args()
    if args.only == "audit":
        audit_figure()
    return 0


if __name__ == "__main__":
    sys.exit(main())
