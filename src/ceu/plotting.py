"""Shared figure style and saving (vector PDF plus 300-dpi PNG in figures/).

Colors: the first three categorical slots of a palette checked for color-vision
deficiency (all pairs separated), assigned in fixed order; an ordinal one-hue ramp for
ordered values such as the simulation's sampling rate. Text stays in ink colors.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ceu.config import ROOT  # noqa: E402

FIGURES = ROOT / "figures"
INK = "#191919"
MUTED = "#666666"
GRID = "#d9d9d9"
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # slots 1-5
# blue, orange, aqua, yellow, magenta: fixed order, validated for colour-vision deficiency
SERIES = {
    "all_rows": CATEGORICAL[0],
    "nonvisitors": CATEGORICAL[1],
    "visitors": CATEGORICAL[2],
}
ESTIMATOR_FAMILY = {"design": CATEGORICAL[0], "adjusted": CATEGORICAL[1], "dim": INK}
ORDINAL_BLUE = ["#84b9f3", "#519ced", "#2370cd", "#1757ac", "#0e3d7e"]  # light to dark


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
            "text.color": INK,
            "legend.frameon": False,
            "figure.dpi": 100,
            "savefig.bbox": "tight",
        }
    )


def save(fig, name: str, check: bool = True, dpi: int = 300) -> None:
    """PNG (300 dpi unless told otherwise) and PDF in figures/, after printing any
    overlapping text."""
    if check:
        for a, b in text_overlaps(fig):
            print(f"[{name}] text overlap: {a!r} / {b!r}")
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=dpi)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)


def text_overlaps(fig, shrink: float = 1.0) -> list[tuple[str, str]]:
    """Pairs of drawn text artists whose boxes overlap (a layout check, in pixels).

    Tick labels outside their axis' view interval are skipped, since matplotlib does not
    draw them. ``shrink`` trims each box by that many pixels so that touching boxes pass.
    """
    from matplotlib.text import Text

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis, lo_hi in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lo_hi), max(lo_hi)
            for tick in [*axis.get_major_ticks(), *axis.get_minor_ticks()]:
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden.update({id(tick.label1), id(tick.label2)})
    boxes = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip() or id(t) in hidden:
            continue
        bb = t.get_window_extent(renderer)
        if bb.width <= 2 * shrink or bb.height <= 2 * shrink:
            continue
        boxes.append((t.get_text(), bb.expanded(1, 1).padded(-shrink)))
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes[i][1].overlaps(boxes[j][1]):
                out.append((boxes[i][0][:50], boxes[j][0][:50]))
    return out
