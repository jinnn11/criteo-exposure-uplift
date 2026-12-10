#!/usr/bin/env python
"""Figures from results/*.json. Today: the draft Result 0 audit figure (figures/audit.png).

Panels: (a) per-feature balance z on all rows, non-visitors and visitors; (b) the
footprint test; (c) the released file's relative visit lift under every estimator;
(d) the same estimators' bias against the known lift on simulated releases (main grid);
(e) the same for the second calibration, when it has run. Panels (c) to (e) share their
rows, and (d) and (e) their x-axis. Every number drawn or printed comes from
results/audit.json or results/pipeline_sim.json.
"""

from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ceu.config import RESULTS
from ceu.data import FEATURES
from ceu.io import read_json
from ceu.plotting import ESTIMATOR_FAMILY, GRID, INK, MUTED, ORDINAL_BLUE, SERIES, save, style
from ceu.report import sim_per_release

# (key in audit.json effects.estimates or None, key in pipeline_sim.json, label, family)
ROWS = [
    ("dim", "dim", "Difference in means", "dim"),
    ("ht_lgb", "ht_lgb", "HT-design (primary)", "design"),
    ("ht_lgb_r20", "ht_lgb_r20", "HT-design, r = 20", "design"),
    ("ht_lgb_r5", "ht_lgb_r5", "HT-design, r = 5", "design"),
    ("ht_lgb_r1", "ht_lgb_r1", "HT-design, r = 1", "design"),
    (None, "ht_lgb_trueq", "HT-design, true rate", "design"),
    ("aipw_phat", "aipw_phat", "AIPW, all-rows p", "adjusted"),
    ("aipw_085", "aipw_085", "AIPW, p = 0.85", "adjusted"),
    ("lin", "lin", "Lin", "adjusted"),
    ("cupac", "cupac", "CUPAC", "adjusted"),
    ("poststrat", "poststrat", "Post-stratified", "adjusted"),
]
POPULATIONS = [("all_rows", "All rows"), ("nonvisitors", "Non-visitors"), ("visitors", "Visitors")]


def _pct(v: float) -> str:
    return f"{100 * v:.0f}%"


def _pct_ci(ci) -> str:
    return f"[{100 * ci[0]:.0f}, {100 * ci[1]:.0f}]"


def panel_balance(ax, audit: dict) -> None:
    bal = audit["balance"]["features"]
    yy = np.arange(len(FEATURES))
    ax.axvspan(-5, 5, color=GRID, alpha=0.6, lw=0, zorder=0)
    ax.axvline(0, color=MUTED, lw=0.6, zorder=1)
    for i, (pop, label) in enumerate(POPULATIONS):
        z = [bal[f][pop]["z"] for f in FEATURES]
        ax.scatter(z, yy + (i - 1) * 0.25, s=22, color=SERIES[pop], label=label, zorder=3, lw=0)
    ax.set_yticks(yy, FEATURES)
    ax.set_ylim(len(FEATURES) - 0.5, -0.5)
    ax.set_xlabel("Welch z, treated minus control (gray band: |z| < 5)")
    ax.set_title("(a) Feature balance by population", loc="left")
    ax.legend(loc="lower left", fontsize=8, handletextpad=0.2)


def panel_footprint(ax, audit: dict) -> None:
    fp = audit["footprint"]
    g = np.array([b["mean_G"] for b in fp["binned"]])
    lx = np.array([b["mean_L"] for b in fp["binned"]])
    se = np.array([b["se_L"] for b in fp["binned"]])
    n = np.array([b["n"] for b in fp["binned"]], dtype=float)
    gc, lc = np.average(g, weights=n), np.average(lx, weights=n)
    xs = np.linspace(g.min(), g.max(), 20)
    ax.plot(xs, lc + 1.0 * (xs - gc), color=MUTED, lw=1, ls="--", label="slope 1 (reference)")
    ax.plot(xs, lc + fp["slope"] * (xs - gc), color=SERIES["all_rows"], lw=2, label="fitted slope")
    ax.errorbar(
        g, lx, yerr=1.96 * se, fmt="o", ms=4, color=INK, lw=0.8, label="20 equal-count bins"
    )
    lo, hi = fp["slope_ci95"]
    ax.text(
        0.03,
        0.97,
        f"slope {fp['slope']:.2f} [{lo:.2f}, {hi:.2f}]\n(supporting evidence only)",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    ax.axhline(0, color=MUTED, lw=0.6)
    ax.set_xlabel("log[(1 - mu0(x)) / (1 - mu1(x))], out-of-fold")
    ax.set_ylabel("logit p(x) - logit(0.85), all-rows propensity")
    ax.set_title("(b) Footprint test, all rows", loc="left")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1), fontsize=7.5)
    # Keep the outermost bins inside the frame, away from panel (c)'s row labels.
    ax.margins(x=0.08, y=0.08)


def panel_forest(ax, audit: dict) -> None:
    est = audit["effects"]["estimates"]
    ax.axvline(100 * est["dim"]["rel"], color=MUTED, lw=0.8, ls="--", zorder=0)
    for i, (k, _sk, _label, fam) in enumerate(ROWS):
        if k is None:
            ax.text(
                100 * est["dim"]["rel"],
                i,
                "not computable: needs the withheld rate",
                ha="center",
                va="center",
                fontsize=7.5,
                color=MUTED,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
            )
            continue
        e = est[k]
        lo, hi = e["rel_ci95"]
        ax.errorbar(
            100 * e["rel"],
            i,
            xerr=[[100 * (e["rel"] - lo)], [100 * (hi - e["rel"])]],
            fmt="o",
            ms=5,
            color=ESTIMATOR_FAMILY[fam],
            lw=1.2,
            capsize=0,
        )
    ax.set_yticks(range(len(ROWS)), [r[2] for r in ROWS])
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.set_xlabel("Relative visit lift on the released file, % (95% CI)")
    ax.set_title("(c) Released file: lift by estimator", loc="left")
    ax.legend(
        handles=[
            Line2D([], [], marker="o", lw=0, color=ESTIMATOR_FAMILY[f], label=lab)
            for f, lab in (
                ("design", "design-based (HT)"),
                ("dim", "difference in means"),
                ("adjusted", "covariate-adjusted"),
            )
        ],
        loc="upper left",
        fontsize=7.5,
        handletextpad=0.2,
    )


def panel_simulation(ax, cells: list[dict], title: str, legend: bool) -> None:
    qs = sorted({c["q"] for c in cells})
    color = dict(zip(qs, ORDINAL_BLUE, strict=True))
    ax.axvline(0, color=MUTED, lw=0.8, zorder=0)
    for i, (_k, sk, _label, _fam) in enumerate(ROWS):
        for c in cells:
            off, mk = (-0.17, "^") if c["K"] == 3 else (0.17, "o")
            ax.scatter(
                c["fitted"]["bias_vs_truth"][sk]["bias_pts"],
                i + off,
                s=20,
                marker=mk,
                color=color[c["q"]],
                lw=0,
                zorder=3,
            )
    ax.set_ylim(len(ROWS) - 0.5, -0.5)
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_xlabel("Bias against the known lift, points (simulated)")
    ax.set_title(title, loc="left")
    if not legend:
        return
    handles = [
        Line2D([], [], marker="s", lw=0, ms=6, color=color[q], label=f"q = {q:g}") for q in qs
    ] + [
        Line2D([], [], marker="^", lw=0, color=MUTED, label="3 pooled tests"),
        Line2D([], [], marker="o", lw=0, color=MUTED, label="8 pooled tests"),
    ]
    ax.legend(
        handles=handles,
        title="share of non-visitors\nkept (simulation)",
        title_fontsize=7.5,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        fontsize=7.5,
        handletextpad=0.2,
    )


def _sim_cells(sim: dict, variant: str | None) -> list[dict]:
    """Fitted-nuisance cells of the main grid (None) or of a second calibration."""
    cells = sim["cells"] if variant is None else sim[variant]["cells"]
    return [c for c in cells if "fitted" in c]


def _share_line(cells: list[dict], what: str) -> str:
    low = lambda qq: qq <= 0.3  # noqa: E731
    f1 = sim_per_release(cells, "ht_lgb_r1", low)
    ft = sim_per_release(cells, "true", low)
    return (
        f"Simulated releases with q <= 0.3 ({what}, {len(f1)} releases, values per release): "
        f"F at r = 1 is {_pct(min(f1))} to {_pct(max(f1))} while the true share is "
        f"{_pct(min(ft))} to {_pct(max(ft))}."
    )


def note_text(audit: dict, sim: dict) -> str:
    F = audit["effects"]["F"]
    v, q = F["versions"], F["quoted"]
    by_r = "; ".join(
        f"{lab} {_pct(v[k]['point'])} {_pct_ci(v[k]['ci95'])}"
        for k, lab in (
            ("ht_lgb", "plain"),
            ("ht_lgb_r20", "r = 20"),
            ("ht_lgb_r5", "r = 5"),
            ("ht_lgb_r1", "r = 1"),
        )
    )
    lines = [
        f"Footprint share F of the covariate adjustment (HT-design, LightGBM p_nv): {by_r}.",
        f"Pre-registered quote, the smallest version among propensity models that pass the "
        f"balance check: {_pct(q['point'])} {_pct_ci(q['ci95'])} ({q['version']}), read as "
        f'"{q["reading"].split(":")[0]}" (rule {q["rule"]}).',
        _share_line(_sim_cells(sim, None), "main grid"),
    ]
    if "unequal_arms" in sim:
        lines.append(_share_line(_sim_cells(sim, "unequal_arms"), "second calibration"))
    lines.append(
        "r is the assumed inverse of q, which Criteo withheld. Simulation panels: bias means "
        "over each cell's releases (fitted nuisances)."
        + (
            " (e): tests enter at unequal arm ratios and only the pooled release is re-balanced,"
            " so one feature's non-visitor imbalance matches the file's largest."
            if "unequal_arms" in sim
            else ""
        )
    )
    return "\n".join(lines)


def audit_figure() -> None:
    audit = read_json(RESULTS / "audit.json")
    sim = read_json(RESULTS / "pipeline_sim.json")
    second = "unequal_arms" in sim
    style()
    n = 5 if second else 4
    fig = plt.figure(figsize=(22.5 if second else 18, 5.6))
    gs = fig.add_gridspec(1, n, width_ratios=[1.0, 1.0, 1.0] + [0.9] * (n - 3), wspace=0.75)
    ax = [fig.add_subplot(gs[0, j]) for j in range(n)]
    panel_balance(ax[0], audit)
    panel_footprint(ax[1], audit)
    panel_forest(ax[2], audit)
    panel_simulation(
        ax[3],
        _sim_cells(sim, None),
        "(d) Simulation, main grid: bias" if second else "(d) Simulated releases: bias",
        legend=not second,
    )
    if second:
        ax[4].sharex(ax[3])
        panel_simulation(
            ax[4],
            _sim_cells(sim, "unequal_arms"),
            "(e) Simulation, second calibration: bias",
            legend=True,
        )
    fig.text(0.1, -0.05, note_text(audit, sim), fontsize=8, va="top", ha="left")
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
