"""One visual system for every figure of the paper.

Colours: a validated categorical palette (colour-blind safe on adjacent pairs),
always paired with a second cue (marker shape, line style or a direct label).
Text is never coloured. Fonts: Computer Modern, to match the LaTeX body.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BLUE = "#257de0"     # RAVEN / belief head / the method
ORANGE = "#f47230"   # uniform determinisation / the competing variant
AQUA = "#00b894"     # oracle / hand-written rule / third series
GREY = "#8c8c8c"     # baselines (greedy, parity, chance)
INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SEQ = ["#eaf2fc", "#c3dbf6", "#8fbcef", "#559ae6", "#257de0", "#1a5aa6", "#103a6e"]  # one hue, light -> dark
SEATS = ["#e8b417", "#d9443b", "#2b6fcf", "#2e9a52"]  # the game's pawn colours (yellow, red, blue, green)

TEXT_W = 6.5   # \textwidth of the paper, inches (a4, 2.2 cm margins)
COL_W = 3.15   # half width


def setup():
    import logging
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    import warnings
    warnings.filterwarnings("ignore", message="Glyph .* missing")
    names = {f.name for f in font_manager.fontManager.ttflist}
    serif = ["CMU Serif", "Latin Modern Roman", "cmr10", "DejaVu Serif"]
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [s for s in serif if s in names] or ["DejaVu Serif"],
        "mathtext.fontset": "cm", "axes.unicode_minus": False, "axes.formatter.use_mathtext": True,
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 4.5, "lines.solid_capstyle": "round",
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.titlepad": 6,
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def panel_title(ax, letter: str, text: str):
    ax.set_title(rf"$\bf{{({letter})}}$ {text}", loc="left")


def pct_axis(ax, axis="y"):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: f"{v * 100:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


def parity(ax, y=0.25, label="parity (25%)", horizontal=True, where="right"):
    if horizontal:
        ax.axhline(y, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=1)
        if label:
            right = where == "right"
            ax.annotate(label, xy=(1 if right else 0, y), xycoords=("axes fraction", "data"),
                        xytext=(-2 if right else 2, 3), textcoords="offset points", ha="right" if right else "left",
                        va="bottom", fontsize=7, color=INK2, zorder=6)
    else:
        ax.axvline(y, color=GREY, lw=0.9, ls=(0, (4, 3)), zorder=1)
        if label:
            ax.annotate(label, xy=(y, 1), xycoords=("data", "axes fraction"), xytext=(3, -2),
                        textcoords="offset points", ha="left", va="top", fontsize=7, color=INK2)


def save(fig, out_dir, name: str):
    from pathlib import Path
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png")
    plt.close(fig)
    return out_dir / f"{name}.pdf"
