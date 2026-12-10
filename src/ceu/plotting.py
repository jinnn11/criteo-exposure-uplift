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
CATEGORICAL = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua (slots 1-3)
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


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=300)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
