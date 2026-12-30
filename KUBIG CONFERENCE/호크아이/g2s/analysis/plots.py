"""Shared figure style for analysis outputs (``fig_<analysis>_<content>.png``).

- ``Agg`` backend (headless Pod), dpi 200, figure closed after saving
- text inside figures is English (no CJK font needed)
- colours: Okabe-Ito without yellow (#F0E442 is hard to see on white) + grey + brown,
  readable with colour-vision deficiency. A group name always gets the same colour
  (``GROUP_COLORS``); ground / satellite differ in colour and line style
- matplotlib is imported inside functions so analysis modules import without it

Spec: repo guide §3-2.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

PALETTE = ("#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#000000", "#8B5A2B", "#999999")
GROUP_COLORS = {
    "E0": "#999999",
    "SH-L2": "#56B4E9", "SH-L4": "#0072B2", "SH-L8": "#000000",
    "SP-L2": "#E69F00", "SP-L4": "#D55E00",
    "G2S4": "#009E73", "G4S2": "#CC79A7", "G0S4": "#8B5A2B",
}
BRANCH_COLORS = {"shared": "#000000", "ground": "#0072B2", "satellite": "#D55E00", "pair": "#009E73"}
BRANCH_LINESTYLES = {"shared": "-", "ground": "--", "satellite": ":", "pair": "-."}
FIG_NAME = re.compile(r"^fig_[A-Za-z0-9_\-]+\.png$")
DPI = 200


def set_style() -> None:
    """Select the ``Agg`` backend and the common rcParams."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": DPI, "font.size": 9, "axes.titlesize": 10,
        "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
        "legend.fontsize": 8, "legend.frameon": False,
    })


def group_colors(names: list[str]) -> dict[str, str]:
    """Colour per group: ``GROUP_COLORS`` for known names, unused palette colours (in order)
    for the rest."""
    used = {GROUP_COLORS[n] for n in names if n in GROUP_COLORS}
    spare = [c for c in PALETTE if c not in used]
    out = {}
    for n in names:
        if n in GROUP_COLORS:
            out[n] = GROUP_COLORS[n]
        else:
            out[n] = spare.pop(0) if spare else "#999999"
    return out


def facet_axes(n: int, ncols: int = 4, panel: tuple[float, float] = (3.0, 2.4)) -> tuple[Any, list[Any]]:
    """Figure with ``n`` panels on a grid sharing x and y axes; unused cells are hidden."""
    import matplotlib.pyplot as plt
    if n < 1:
        raise ValueError("facet_axes needs at least one panel")
    ncols = min(ncols, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(panel[0] * ncols, panel[1] * nrows),
                             sharex=True, sharey=True, squeeze=False)
    flat = list(axes.ravel())
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def save_figure(fig: Any, out_dir: Path, name: str) -> Path:
    """Save ``fig`` as ``out_dir / name`` (PNG, dpi 200), close it and return the path.
    ``name`` must look like ``fig_<...>.png``."""
    import matplotlib.pyplot as plt
    if not FIG_NAME.match(name):
        plt.close(fig)
        raise ValueError(f"figure name must match fig_<name>.png, got {name!r}")
    path = Path(out_dir) / name
    try:
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path
