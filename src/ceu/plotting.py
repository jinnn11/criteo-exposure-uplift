"""Shared figure style and saving (vector PDF plus 300-dpi PNG in figures/)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ceu.config import ROOT  # noqa: E402

FIGURES = ROOT / "figures"
INK = "#222222"
MUTED = "#8a8a8a"
SERIES = {"all_rows": "#3b6ea8", "nonvisitors": "#d08c2e", "visitors": "#5a9e6f"}
HIGHLIGHT = "#c0392b"


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK,
            "ytick.color": INK,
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
