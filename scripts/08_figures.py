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
from matplotlib.ticker import MultipleLocator

from ceu.config import RESULTS
from ceu.data import FEATURES
from ceu.io import read_json
from ceu.plotting import (
    CATEGORICAL,
    ESTIMATOR_FAMILY,
    FIGURES,
    GRID,
    INK,
    MUTED,
    ORDINAL_BLUE,
    SERIES,
    save,
    style,
    text_overlaps,
)
from ceu.report import sim_per_release

# (key in audit.json effects.estimates or None, key in pipeline_sim.json, label, family)
ROWS = [
    ("dim", "dim", "Difference in means", "dim"),
    ("ht_lgb", "ht_lgb", "HT-design (primary)", "design"),
    ("ht_lgb_r20", "ht_lgb_r20", "HT-design, r = 20", "design"),
    ("ht_lgb_r5", "ht_lgb_r5", "HT-design, r = 5", "design"),
    ("ht_lgb_r1", "ht_lgb_r1", "HT-design, r = 1", "design"),
    (None, "ht_lgb_trueq", "HT-design, true rate", "design"),
    ("aipw_phat", "aipw_phat", "AIPW, all-rows p̂", "adjusted"),
    ("aipw_085", "aipw_085", "AIPW, p = 0.85", "adjusted"),
    ("lin", "lin", "Lin", "adjusted"),
    ("cupac", "cupac", "CUPAC", "adjusted"),
    ("poststrat", "poststrat", "Post-stratified", "adjusted"),
]
POPULATIONS = [("all_rows", "All rows"), ("nonvisitors", "Non-visitors"), ("visitors", "Visitors")]


def _pct(v: float) -> str:
    return f"{100 * v:.1f}%"


def _pct_ci(ci) -> str:
    return f"[{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]"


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
    # Under the slope note, clear of the zero line and the fitted line.
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.88), fontsize=7.5)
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
        f"Simulated releases with q ≤ 0.3 ({what}, {len(f1)} releases, values per release): "
        f"F at r = 1 is {_pct(min(f1))} to {_pct(max(f1))} while the true share is "
        f"{_pct(min(ft))} to {_pct(max(ft))}."
    )


PROPENSITY_LABELS = {
    "lgb": "LightGBM",
    "logit": "logistic",
    "sens": "less regularized",
    "const": "constant",
}


def _version_label(version: str) -> str:
    """'ht_logit_r1' -> 'logistic propensity, r = 1'; 'ht_lgb' -> 'LightGBM propensity, plain'."""
    parts = version.split("_")
    r = next((x[1:] for x in parts[2:] if x.startswith("r")), None)
    return f"{PROPENSITY_LABELS.get(parts[1], parts[1])} propensity, " + (
        f"r = {r}" if r else "plain"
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
        f"balance check: {_pct(q['point'])} {_pct_ci(q['ci95'])} ({_version_label(q['version'])}), read as "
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


# ---------------------------------------------------------------------------
# Figure 1 (overview), reach_share, per_exposure and the thumbnail
# ---------------------------------------------------------------------------
NOTE = "#a1221b"  # dark red, used only for the result notes
BOX_FACE = "#f1f4f8"
HAT_ITT = r"$\widehat{\mathrm{ITT}}{}^*$"
# policy id -> (label, colour, line style); a policy keeps its colour in every figure
POLICY = {
    "P8": (r"ITT$^*$ (DR-learner)", CATEGORICAL[0], "-"),
    "P4": (r"Reach $\hat e$", CATEGORICAL[1], "-"),
    "P4b": (r"Reach $\hat e^-$ (fit on non-visitors)", CATEGORICAL[2], "-"),
    "P1": (r"Baseline $\hat\mu_0$", CATEGORICAL[3], "-"),
    "P0": ("Random", INK, (0, (3, 2))),
}
TAU = (r"$\tau_c^*$ (per-exposure ratio)", CATEGORICAL[4])
FOREST = [
    ("dim", "Difference in means", "dim"),
    ("ht_lgb", "HT-design (primary)", "design"),
    ("ht_lgb_r1", "HT-design, r = 1", "design"),
    ("aipw_phat", r"AIPW, all-rows $\hat p$", "adjusted"),
    ("aipw_085", "AIPW, p = 0.85", "adjusted"),
    ("lin", "Lin", "adjusted"),
    ("cupac", "CUPAC", "adjusted"),
    ("poststrat", "Post-stratified", "adjusted"),
]


def _load(name: str) -> dict:
    return read_json(RESULTS / name)


def _m(s: str) -> str:
    """Typographic minus signs in a formatted number."""
    return s.replace("-", "\u2212")


def _ci(s: dict, scale: float = 1.0, nd: int = 1, sign: bool = False, unit: str = "") -> str:
    f = f"{{:+.{nd}f}}" if sign else f"{{:.{nd}f}}"
    lo, hi = s["ci95"]
    point = f.format(scale * s["point"]).replace("-", "−")
    rng = f"{f.format(scale * lo)}, {f.format(scale * hi)}".replace("-", "−")
    return f"{point}{unit} [{rng}]"


def _pt_to_axes(ax, pts: float) -> float:
    """A vertical length in points as a fraction of the axes height."""
    return pts / (ax.get_position().height * ax.figure.get_figheight() * 72)


def _stage(ax, x, y, w, h, head, body, dashed=False) -> None:
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.012",
            facecolor=BOX_FACE,
            edgecolor=MUTED,
            lw=0.9,
            ls=(0, (3, 2)) if dashed else "-",
            transform=ax.transAxes,
            clip_on=False,
        )
    )
    top = y + h - _pt_to_axes(ax, 5)
    ax.text(
        x + w / 2,
        top,
        head,
        ha="center",
        va="top",
        fontsize=8.3,
        weight="bold",
        transform=ax.transAxes,
    )
    ax.text(
        x + w / 2,
        top - _pt_to_axes(ax, 13),
        body,
        ha="center",
        va="top",
        fontsize=7.9,
        transform=ax.transAxes,
        linespacing=1.3,
    )


def _arrow(ax, x0, y0, x1, y1) -> None:
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        xycoords="axes fraction",
        arrowprops={
            "arrowstyle": "-|>",
            "color": MUTED,
            "lw": 1.0,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 10,
        },
    )


def panel_schematic(ax, contract: dict) -> None:
    c = contract["counts"]
    exp_rate = 100 * c["exposed"] / c["treated"]
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("(a) Design and release", loc="left")
    h = 0.25
    y1, y2 = 0.70, 0.36
    w = 0.30
    xs = [0.0, 0.35, 0.70]
    _stage(ax, xs[0], y1, w, h, "Advertiser tests", "users randomized\nto ads or no ads")
    _stage(
        ax,
        xs[1],
        y1,
        w,
        h,
        "Ad auctions",
        f"{exp_rate:.1f}% of treated users\nshown an ad;\ncontrols never",
    )
    _stage(ax, xs[2], y1, w, h, "Outcome window", "visits counted\nover 2 weeks")
    _stage(
        ax,
        0.60,
        y2,
        0.40,
        h,
        "Privacy step",
        "non-visitors subsampled (share\nkept unknown); each test\nre-balanced to 85% treated",
        dashed=True,
    )
    _stage(
        ax,
        0.0,
        y2,
        0.55,
        h,
        "Released file (Criteo Uplift v2.1)",
        f"{c['rows'] / 1e6:.2f}M users with treatment, exposure,\n"
        "visit, conversion and 12 features",
    )
    for a in range(2):
        _arrow(ax, xs[a] + w, y1 + h / 2, xs[a + 1], y1 + h / 2)
    _arrow(ax, xs[2] + w / 2, y1, xs[2] + w / 2, y2 + h)
    _arrow(ax, 0.60, y2 + h / 2, 0.55, y2 + h / 2)
    ye = 0.215
    for x, t in (
        (0.15, r"$\mathrm{ITT}(x)$"),
        (0.325, "="),
        (0.50, r"$e(x)$"),
        (0.665, r"$\times$"),
        (0.83, r"$\tau_c(x)$"),
    ):
        ax.text(x, ye, t, fontsize=15, ha="center", va="center", transform=ax.transAxes)
    for x, t in (
        (0.15, "incremental visits\nper targeted user"),
        (0.50, "reach: chance of\nbeing shown an ad"),
        (0.83, "incremental visits\nper exposed user"),
    ):
        ax.text(
            x,
            ye - _pt_to_axes(ax, 13),
            t,
            fontsize=7.9,
            ha="center",
            va="top",
            color=MUTED,
            transform=ax.transAxes,
            linespacing=1.25,
        )
    ax.text(
        0.0,
        -0.02,
        "The product holds because controls never see an ad and the ad acts only through exposure.",
        fontsize=7.6,
        color=MUTED,
        transform=ax.transAxes,
        va="top",
    )


def _sim_marks(axs, sim: dict) -> None:
    for i, (k, _lab, fam) in enumerate(FOREST):
        col = ESTIMATOR_FAMILY[fam]
        for variant, mk, off in ((None, "o", -0.16), ("unequal_arms", "^", 0.16)):
            for c in _sim_cells(sim, variant):
                b = c["fitted"]["bias_vs_truth"][k]["bias_pts"]
                axs.scatter(
                    b,
                    i + off,
                    s=15,
                    marker=mk,
                    lw=0.8,
                    zorder=3,
                    edgecolor=col,
                    facecolor=col if c["q"] < 1 else "white",
                )


def panel_result0(ax, axs, audit: dict, sim: dict) -> None:
    est = audit["effects"]["estimates"]
    ax.axvline(100 * est["dim"]["rel"], color=GRID, lw=0.9, ls="--", zorder=0)
    for i, (k, _lab, fam) in enumerate(FOREST):
        e = est[k]
        lo, hi = e["rel_ci95"]
        ax.errorbar(
            100 * e["rel"],
            i,
            xerr=[[100 * (e["rel"] - lo)], [100 * (hi - e["rel"])]],
            fmt="o",
            ms=5,
            color=ESTIMATOR_FAMILY[fam],
            lw=1.3,
            capsize=0,
        )
        ax.text(100 * hi + 0.5, i, f"+{100 * e['rel']:.1f}%", va="center", fontsize=7.6)
    ax.set_yticks(range(len(FOREST)), [r[1] for r in FOREST])
    ax.set_ylim(len(FOREST) - 0.5, -0.5)
    lo_all = min(100 * est[k]["rel_ci95"][0] for k, _, _ in FOREST)
    hi_all = max(100 * est[k]["rel_ci95"][1] for k, _, _ in FOREST)
    ax.set_xlim(lo_all - 1.5, hi_all + 4.0)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.set_xlabel("Relative visit lift, %\n(released file, 95% CI)")
    ax.set_title("(b) Result 0: visit lift by estimator", loc="left")
    _sim_marks(axs, sim)
    axs.axvline(0, color=MUTED, lw=0.8, zorder=1)
    axs.xaxis.set_major_locator(MultipleLocator(5))
    axs.tick_params(axis="y", left=False, labelleft=False)
    axs.set_xlabel("Bias, points of lift\n(simulated releases)")
    axs.spines["left"].set_visible(False)
    f = audit["effects"]["F"]
    q, plain = f["quoted"], f["versions"]["ht_lgb"]
    low = lambda qq: qq <= 0.3  # noqa: E731
    cells = _sim_cells(sim, None)
    f1 = sim_per_release(cells, "ht_lgb_r1", low)
    ft = sim_per_release(cells, "true", low)
    y0 = -_pt_to_axes(ax, 52)
    ax.text(
        0.0,
        y0,
        "Right: each estimator's bias against the known lift on simulated releases\n"
        "(● main grid, ▲ second calibration, ○ none dropped, q = 1).",
        transform=ax.transAxes,
        fontsize=7.6,
        color=MUTED,
        va="top",
        linespacing=1.3,
    )
    ax.text(
        0.0,
        y0 - _pt_to_axes(ax, 25),
        f"Footprint share of the adjustment, pre-registered quote (logistic propensity, "
        f'r = 1):\n{_ci(q, 100, 1, unit="%")}, read "near 0%" (A2.4); plain '
        f"HT-design {_ci(plain, 100, 1, unit='%')}.\nIn simulated releases that kept "
        f"at most 30% of non-visitors, the r = 1 share is\n{_m(_pct(min(f1)))} to "
        f"{_m(_pct(max(f1)))} while the true share is {_m(_pct(min(ft)))} to "
        f"{_m(_pct(max(ft)))}.",
        transform=ax.transAxes,
        fontsize=7.6,
        color=NOTE,
        va="top",
        linespacing=1.3,
    )


def _curve(boot: dict, pid: str, est: str = "ht"):
    c = boot["policies"][pid]["curve"][est]
    return np.asarray(c["point"]), np.asarray(c["ci95_lower"]), np.asarray(c["ci95_upper"])


def panel_per_user(ax, boot: dict, head: dict) -> None:
    u = np.asarray(boot["curve_u_pct"], dtype=float)
    for pid in ("P0", "P1", "P4b", "P4", "P8"):
        lab, col, ls = POLICY[pid]
        p, lo, hi = _curve(boot, pid)
        ax.fill_between(u, lo, hi, color=col, alpha=0.16, lw=0)
        ax.plot(u, p, color=col, ls=ls, lw=1.7 if pid == "P8" else 1.3, label=lab)
    ax.axvline(10, color=GRID, lw=0.9, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 100], ["1", "2", "5", "10", "20", "50", "100"])
    ax.set_xlim(1, 100)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Users targeted, % of the evaluation set (log scale)")
    ax.set_ylabel("Incremental visits per 1,000 users\n(HT-design, 95% band)")
    ax.set_title("(c) Targeting per user", loc="left")
    handles, labels = ax.get_legend_handles_labels()
    order = [4, 3, 2, 1, 0]
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper left",
        fontsize=7.6,
        handlelength=2.2,
    )
    r = head["h1"]["by_estimator"]["ht"]["R_10"]
    ax.text(
        0.0,
        -_pt_to_axes(ax, 40),
        "R(10%): the share of ITT*'s gain over random at a 10% user budget that a reach\n"
        f"ranking reproduces (HT-design): ê⁻ {_ci(r['P4b']['share'], 100, unit='%')}, "
        f"ê {_ci(r['P4']['share'], 100, unit='%')}.",
        transform=ax.transAxes,
        fontsize=7.6,
        color=NOTE,
        va="top",
        linespacing=1.3,
    )


def panel_per_exposure(ax, boot: dict, head: dict) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter

    n = boot["n_users"]
    h2 = head["h2"]
    bs = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]
    for pid, (lab, col) in ((h2["itt_star"], POLICY["P8"][:2]), (h2["tau_star"], TAU)):
        pe = boot["policies"][pid]["per_exposure_budget"]["ht"]
        x = np.array([1000 * pe[b]["realized_exposures"]["point"] / n for b in bs])
        y = np.array([pe[b]["value_per_1000_users"]["point"] for b in bs])
        lo = np.array([pe[b]["value_per_1000_users"]["ci95"][0] for b in bs])
        hi = np.array([pe[b]["value_per_1000_users"]["ci95"][1] for b in bs])
        ax.fill_between(x, lo, hi, color=col, alpha=0.16, lw=0)
        ax.plot(x, y, color=col, lw=1.5, marker="o", ms=3.5, label=lab)
        i10 = bs.index("0.1")
        ax.scatter([x[i10]], [y[i10]], s=50, facecolor="white", edgecolor=col, lw=1.4, zorder=4)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 20]))
    ax.set_xticks([0.3, 1, 3, 10, 20], ["0.3", "1", "3", "10", "20"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(bottom=0)
    ax.set_xlabel(
        "Paid exposures per 1,000 users (HT-design, log scale; budgets of 1%\n"
        "to 50% of planned exposures; open circles: 10%)"
    )
    ax.set_ylabel("Incremental visits per 1,000 users\n(HT-design, 95% band)")
    ax.set_title("(d) Targeting per paid exposure", loc="left")
    ax.legend(loc="upper left", fontsize=7.6)
    g = h2["primary"]["G"]
    dec = h2["decision"]
    cells = h2["cells"]
    excl = [k for k, v in dec["cells_ci_sign"].items() if v != 0]
    excl_txt = ", ".join(
        f"{EST_NAME[cells[k]['estimator']]} at r = {cells[k]['r']} "
        f"(which favors {'\u03c4c*' if dec['cells_ci_sign'][k] > 0 else 'ITT*'})"
        for k in excl
    )
    ax.text(
        0.0,
        -_pt_to_axes(ax, 52),
        f"G(10%) = VPE(τc*) − VPE(ITT*) at a 10% exposure budget: "
        f"{_ci(g, 1, 2, sign=True)}\nincremental visits per 1,000 paid exposures "
        f"(HT-design, r = 1). Across estimators and r\n(rule A3): "
        f"{dec['reading'].replace('_', ' ')}. The CI includes 0 in "
        f"{len(dec['failing_cells'])} of {len(dec['cells_ci_sign'])} cells and\n"
        f"excludes it only for {excl_txt}.",
        transform=ax.transAxes,
        fontsize=7.6,
        color=NOTE,
        va="top",
        linespacing=1.3,
    )


def overview_figure() -> None:
    style()
    audit, sim = _load("audit.json"), _load("pipeline_sim.json")
    boot, head, contract = (
        _load("bootstrap_ci.json"),
        _load("headline.json"),
        _load("contract.json"),
    )
    fig = plt.figure(figsize=(12.6, 10.2))
    gs = fig.add_gridspec(
        2, 2, hspace=0.62, wspace=0.30, left=0.08, right=0.98, top=0.96, bottom=0.12
    )
    panel_schematic(fig.add_subplot(gs[0, 0]), contract)
    sub = gs[0, 1].subgridspec(1, 2, width_ratios=[2.3, 1.0], wspace=0.09)
    ax_f = fig.add_subplot(sub[0, 0])
    ax_s = fig.add_subplot(sub[0, 1], sharey=ax_f)
    panel_result0(ax_f, ax_s, audit, sim)
    panel_per_user(fig.add_subplot(gs[1, 0]), boot, head)
    panel_per_exposure(fig.add_subplot(gs[1, 1]), boot, head)
    save(fig, "overview")


EST_NAME = {"ht": "HT-design", "htc": "HT-design R2(c)", "aipw": "AIPW-p̂", "dim": "DiM"}


def reach_share_figure() -> None:
    import pyarrow.parquet as pq

    from ceu.config import path

    style()
    head = _load("headline.json")
    curve = head["h1"]["curve"]
    us = sorted((k for k in curve["ht"] if k[0].isdigit()), key=float)
    fig, (ax, axh) = plt.subplots(
        1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.34}
    )
    x = np.array([100 * float(u) for u in us])
    for pid in ("P4", "P4b"):
        lab, col, _ = POLICY[pid]
        for est, ls, lw in (("ht", "-", 1.6), ("dim", (0, (3, 2)), 1.0)):
            p = np.array([100 * curve[est][u][pid]["point"] for u in us])
            if est == "ht":
                lo = np.array([100 * curve[est][u][pid]["ci95"][0] for u in us])
                hi = np.array([100 * curve[est][u][pid]["ci95"][1] for u in us])
                ax.fill_between(x, lo, hi, color=col, alpha=0.18, lw=0)
            ax.plot(
                x,
                p,
                color=col,
                ls=ls,
                lw=lw,
                marker="o" if est == "ht" else None,
                ms=3.5,
                label=f"{lab}, {'HT-design (95% band)' if est == 'ht' else 'DiM'}",
            )
    ax.axhline(100, color=MUTED, lw=0.8)
    ax.text(x[0], 101.5, "reach as good as ITT*", fontsize=7.6, color=MUTED, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("User budget u, % of users targeted (log scale)")
    ax.set_ylabel("R(u): share of ITT*'s gain over random\nreproduced by a reach ranking, %")
    ax.set_title("(a) Reach share by budget", loc="left")
    lows = [100 * curve["ht"][u][p]["ci95"][0] for u in us for p in ("P4", "P4b")]
    highs = [
        100 * curve[e][u][p]["point"] for u in us for p in ("P4", "P4b") for e in ("ht", "dim")
    ]
    ax.set_ylim(min(lows) - 12, max([*highs, 100]) + 6)
    ax.legend(fontsize=7.4, loc="lower right")
    sc = pq.read_table(path("data/scores/eval_scores.parquet"), columns=["P8_dr_learner", "e"])
    itt = sc.column("P8_dr_learner").to_numpy()
    e = sc.column("e").to_numpy()
    m = (itt > 0) & (e > 0)
    hb = axh.hexbin(
        np.log10(e[m]),
        np.log10(itt[m]),
        gridsize=70,
        bins="log",
        cmap="Blues",
        mincnt=1,
        linewidths=0,
    )
    cb = fig.colorbar(hb, ax=axh, pad=0.02)
    cb.set_label("users per hexagon (log scale)", fontsize=8)
    dg = head["h1"]["diagnostics"]["P4"]
    axh.set_xlabel(r"$\log_{10}\hat e$, predicted reach")
    axh.set_ylabel(r"$\log_{10}$" + HAT_ITT + r" (users with " + HAT_ITT + r" > 0)")
    axh.set_title("(b) Predicted uplift against predicted reach", loc="left")
    r2 = dg["variance_of_log_itt_explained_by_log_e"]
    axh.text(
        0.03,
        0.97,
        r"Spearman $\rho$(" + HAT_ITT + r", $\hat e$) = " + f"{dg['spearman_with_itt_star']:.3f}\n"
        r"$\log\hat e$ explains " + f"{100 * r2['r_squared']:.1f}% of the variance of "
        r"$\log$" + HAT_ITT + f"\n({100 * r2['share']:.1f}% of users have " + HAT_ITT + " > 0)",
        transform=axh.transAxes,
        va="top",
        fontsize=7.6,
        linespacing=1.4,
    )
    save(fig, "reach_share")


def per_exposure_figure() -> None:
    style()
    head, r2, s4 = _load("headline.json"), _load("r2.json"), _load("robustness/s4_calibration.json")
    fig, (ax, axc) = plt.subplots(
        1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.32}
    )
    bs = ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"]
    x = np.array([100 * float(b) for b in bs])
    rs = ["1", "2", "5", "10", "20"]
    cols = dict(zip(rs, ORDINAL_BLUE, strict=True))
    offs = dict(zip(rs, np.linspace(-0.07, 0.07, len(rs)), strict=True))
    for r in rs:
        if r == "1":
            g = [head["h2"]["curve_ht_r1"][b]["G"] for b in bs]
            lab = "1 (primary sets, planned with ê)"
        else:
            g = [r2["by_r"][r]["G_tau_minus_itt"]["ht"][b]["G"] for b in bs]
            lab = f"{r} (sets planned with e_r)"
        xx = x * 10 ** offs[r]
        p = np.array([v["point"] for v in g])
        lo = np.array([v["ci95"][0] for v in g])
        hi = np.array([v["ci95"][1] for v in g])
        ax.errorbar(
            xx,
            p,
            yerr=[p - lo, hi - p],
            color=cols[r],
            marker="o",
            ms=4,
            lw=1.3,
            elinewidth=0.9,
            capsize=0,
            label=lab,
        )
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.axvline(10, color=GRID, lw=0.9, zorder=0)
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{v:g}" for v in x])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel("Exposure budget b, % of planned exposures (log scale)")
    ax.set_ylabel("G(b) = VPE(τc*) − VPE(ITT*), incremental\nvisits per 1,000 paid exposures")
    ax.set_title("(a) Per-exposure ranking minus ITT* ranking", loc="left")
    ax.legend(
        fontsize=7.2,
        loc="lower right",
        title="non-visitor weight r (HT-design)",
        title_fontsize=7.2,
    )
    g = head["h2"]["primary"]["G"]
    ax.text(
        0.03,
        0.97,
        f"G(10%) at r = 1: {_ci(g, 1, 2, sign=True)}",
        transform=ax.transAxes,
        va="top",
        fontsize=7.6,
        color=NOTE,
    )
    t = s4["tau_star"]
    pred = np.array(t["mean_prediction_x1000"])
    obs = t["within_decile"]["ht"]
    o = np.array([v["point"] for v in obs])
    lo = np.array([v["ci95"][0] for v in obs])
    hi = np.array([v["ci95"][1] for v in obs])
    dec = np.arange(1, len(pred) + 1)
    axc.errorbar(
        dec + 0.08,
        o,
        yerr=[o - lo, hi - o],
        fmt="o",
        color=CATEGORICAL[0],
        ms=4.5,
        lw=1.2,
        capsize=0,
        label="observed: HT-design ratio in the decile (95% CI)",
    )
    axc.plot(
        dec - 0.08,
        pred,
        color=TAU[1],
        marker="s",
        ms=4,
        lw=0,
        label="predicted: mean of "
        r"$1000\,\widehat{\mathrm{ITT}}/\max(\hat e, f)$",
    )
    axc.axhline(0, color=MUTED, lw=0.8)
    axc.set_yscale("symlog", linthresh=100)
    axc.set_xticks(dec, [str(d) for d in dec])
    axc.set_xlabel(r"Decile of $\hat\tau_c$ (1 = highest scores)")
    axc.set_ylabel("Incremental visits per 1,000 paid\nexposures (symmetric log scale)")
    axc.set_title(r"(b) Calibration of $\hat\tau_c$ by decile", loc="left")
    axc.set_ylim(min(lo.min(), 0) * 1.6 - 1, max(pred.max(), hi.max()) * 1.8)
    axc.legend(fontsize=7.2, loc="lower right", bbox_to_anchor=(0.99, 0.02))
    save(fig, "per_exposure")


def thumbnail() -> None:
    """1200 x 630 px thumbnail card (figures/thumbnail.png)."""
    style()
    audit, boot, head = _load("audit.json"), _load("bootstrap_ci.json"), _load("headline.json")
    contract = _load("contract.json")
    est = audit["effects"]["estimates"]
    fig = plt.figure(figsize=(12, 6.3), dpi=100)
    fig.text(0.04, 0.935, "Who actually sees the ad?", fontsize=25, weight="bold", va="top")
    fig.text(
        0.04,
        0.835,
        "Exposure-aware uplift targeting and a randomization audit on Criteo's "
        f"uplift data ({contract['counts']['rows'] / 1e6:.2f}M users)",
        fontsize=14,
        color=MUTED,
        va="top",
    )
    ax = fig.add_axes([0.205, 0.22, 0.27, 0.46])
    rows = [
        ("dim", "Difference in means", "dim"),
        ("ht_lgb", "HT-design", "design"),
        ("aipw_phat", "Covariate-adjusted", "adjusted"),
    ]
    for i, (k, _lab, fam) in enumerate(rows):
        e = est[k]
        lo, hi = e["rel_ci95"]
        ax.errorbar(
            100 * e["rel"],
            i,
            xerr=[[100 * (e["rel"] - lo)], [100 * (hi - e["rel"])]],
            fmt="o",
            ms=9,
            color=ESTIMATOR_FAMILY[fam],
            lw=2.2,
            capsize=0,
        )
        ax.text(100 * hi + 0.7, i, f"+{100 * e['rel']:.1f}%", va="center", fontsize=12.5)
    ax.set_yticks(range(3), [r[1] for r in rows], fontsize=12.5)
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(15, 33)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlabel("Relative visit lift, released file, %", fontsize=12)
    ax.set_title("The ad's visit lift by estimator", loc="left", fontsize=13.5)
    ax2 = fig.add_axes([0.60, 0.22, 0.34, 0.46])
    u = np.asarray(boot["curve_u_pct"], dtype=float)
    short = {"P8": r"Uplift model (ITT$^*$)", "P4b": r"Reach only ($\hat e^-$)", "P0": "Random"}
    for pid in ("P8", "P4b", "P0"):
        _lab, col, ls = POLICY[pid]
        p, lo, hi = _curve(boot, pid)
        ax2.fill_between(u, lo, hi, color=col, alpha=0.18, lw=0)
        ax2.plot(u, p, color=col, ls=ls, lw=2.4, label=short[pid])
    ax2.set_xscale("log")
    ax2.set_xticks([1, 10, 100], ["1%", "10%", "100%"])
    ax2.xaxis.set_minor_formatter(plt.NullFormatter())
    ax2.tick_params(labelsize=11)
    ax2.set_xlim(1, 100)
    ax2.set_ylim(bottom=0)
    ax2.set_xlabel("Users targeted", fontsize=12)
    ax2.set_ylabel("Incremental visits\nper 1,000 users", fontsize=12)
    ax2.set_title("Uplift model vs reach-only model", loc="left", fontsize=13.5)
    ax2.legend(fontsize=11, loc="upper left")
    r = head["h1"]["by_estimator"]["ht"]["R_10"]["P4b"]["share"]
    fig.text(
        0.04,
        0.075,
        f"At 10% of users, reach reproduces {_ci(r, 100, unit='%')} of the uplift "
        "model's gain over random.",
        fontsize=11,
        color=NOTE,
    )
    fig.text(
        0.04,
        0.025,
        "Released-file values: relative comparisons, not real-world rates.",
        fontsize=11,
        color=MUTED,
    )
    for a, b in text_overlaps(fig):
        print(f"[thumbnail] text overlap: {a!r} / {b!r}")
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context({"savefig.bbox": "standard"}):
        fig.savefig(FIGURES / "thumbnail.png", dpi=100)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--only",
        default="all",
        choices=["all", "audit", "overview", "reach_share", "per_exposure", "thumbnail"],
    )
    args = ap.parse_args()
    figs = {
        "audit": audit_figure,
        "overview": overview_figure,
        "reach_share": reach_share_figure,
        "per_exposure": per_exposure_figure,
        "thumbnail": thumbnail,
    }
    for name, fn in figs.items():
        if args.only in ("all", name):
            fn()
    return 0


if __name__ == "__main__":
    sys.exit(main())
