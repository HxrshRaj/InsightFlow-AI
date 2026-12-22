"""Shared chart styling (static PNGs)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#efefef", "#ffffff"


def axes(n: int = 1, size=(6.2, 4.2)):
    fig, ax = plt.subplots(1, n, figsize=size, facecolor=SURFACE)
    for a in ([ax] if n == 1 else ax):
        a.set_facecolor(SURFACE)
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(GRID)
        a.tick_params(colors=MUTED, labelsize=9)
        a.xaxis.label.set_color(MUTED)
        a.yaxis.label.set_color(MUTED)
    return fig, ax


def save(fig, path):
    path.parent.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)
