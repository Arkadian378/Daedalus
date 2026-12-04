"""Vector drawing of a Labyrinth position with matplotlib (for the paper)."""
from __future__ import annotations

import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, FancyArrowPatch

from . import style

TILE_BG = "#f4efe6"
TILE_EDGE = "#d8cfbf"
PATH = "#c4b494"
FIXED_BG = "#ebe3d3"


def _xy(r, c):
    return c + 0.5, 6.5 - r


def draw_tile(ax, x, y, mask, fixed=False, treasure=-1, collected=False, heat=None, label_ids=True, alpha=1.0):
    """Tile centred at (x, y). ``heat``: value in [0,1] colours the treasure (belief)."""
    from labyrinth.tiles import E, N, S, W
    ax.add_patch(FancyBboxPatch((x - 0.46, y - 0.46), 0.92, 0.92, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=FIXED_BG if fixed else TILE_BG, ec=TILE_EDGE, lw=0.5, alpha=alpha, zorder=1))
    for bit, dx, dy in ((N, 0, 1), (E, 1, 0), (S, 0, -1), (W, -1, 0)):
        if mask & bit:
            ax.plot([x, x + 0.46 * dx], [y, y + 0.46 * dy], color=PATH, lw=5.2, solid_capstyle="butt",
                    alpha=alpha, zorder=2)
    ax.add_patch(Circle((x, y), 0.105, fc=PATH, ec="none", alpha=alpha, zorder=2))
    if treasure >= 0 and not collected:
        if heat is None:
            fc, ec, r = "white", style.INK2, 0.19
        else:
            fc = _seq(heat)
            ec, r = (style.INK if heat > 0.25 else style.INK2), 0.15 + 0.13 * np.sqrt(heat)
        ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=0.6, alpha=alpha, zorder=4))
        if label_ids:
            dark = heat is not None and heat > 0.45
            ax.text(x, y, str(treasure), ha="center", va="center", fontsize=5.2,
                    color="white" if dark else style.INK, zorder=5, alpha=alpha)


def _seq(v):
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("raven", style.SEQ)
    return cm(float(np.clip(v, 0, 1)))


def seq_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("raven", style.SEQ)


def draw_board(ax, state, heat: dict | None = None, highlight: int | None = None, trail_of: int | None = None,
               show_spare=True, show_slots=True, pawns=True, label_ids=True, dim_pawns_except=None):
    """``heat``: treasure id -> belief probability (normalised to the max for colour)."""
    from labyrinth.tiles import FIXED_TILES, START_CORNERS
    collected = set(state.collected_treasures())
    hmax = max(heat.values()) if heat else 1.0
    for r in range(7):
        for c in range(7):
            x, y = _xy(r, c)
            t = int(state.treasure[r, c])
            h = None
            if heat is not None and t >= 0:
                h = heat.get(t, 0.0) / max(hmax, 1e-9)
            draw_tile(ax, x, y, int(state.board[r, c]), (r, c) in FIXED_TILES, t, t in collected, h, label_ids)
            if highlight is not None and t == highlight:
                ax.add_patch(Circle((x, y), 0.36, fc="none", ec=style.INK, lw=1.0, ls=(0, (2, 1.5)), zorder=6))
    for p, (r, c) in enumerate(START_CORNERS[: state.num_players]):
        x, y = _xy(r, c)
        ax.add_patch(FancyBboxPatch((x - 0.38, y - 0.38), 0.76, 0.76, boxstyle="round,pad=0,rounding_size=0.06",
                                    fc="none", ec=style.SEATS[p], lw=1.2, zorder=3))
    if trail_of is not None:
        q = trail_of
        pts = [tuple(int(v) for v in state.trail[k, q]) for k in range(state.trail.shape[0] - 1, -1, -1)
               if state.trail[k, q][0] >= 0] + [tuple(int(v) for v in state.pos[q])]
        for (r0, c0), (r1, c1) in zip(pts[:-1], pts[1:]):
            if (r0, c0) == (r1, c1):
                continue
            ax.add_patch(FancyArrowPatch(_xy(r0, c0), _xy(r1, c1), arrowstyle="-|>,head_length=3.5,head_width=2.2",
                                         mutation_scale=1, lw=1.3, color=style.SEATS[q],
                                         connectionstyle="arc3,rad=0.18", zorder=7, shrinkA=4, shrinkB=7))
        for (r0, c0) in pts[:-1]:
            ax.add_patch(Circle(_xy(r0, c0), 0.09, fc="white", ec=style.SEATS[q], lw=1.0, zorder=7))
    if pawns:
        offs = [(-0.17, 0.17), (0.17, 0.17), (0.17, -0.17), (-0.17, -0.17)]
        for p in range(state.num_players):
            x, y = _xy(*state.pos[p])
            dx, dy = offs[p]
            a = 1.0 if dim_pawns_except is None or p == dim_pawns_except else 0.35
            ax.add_patch(Circle((x + dx, y + dy), 0.13, fc=style.SEATS[p], ec="white", lw=0.9, zorder=8, alpha=a))
    if show_slots:
        from labyrinth.tiles import NUM_SLOTS, slot_info
        for s in range(NUM_SLOTS):
            side, line = slot_info(s)
            if side == "top":
                x, y, d = line + 0.5, 7.08, (0, -1)
            elif side == "bottom":
                x, y, d = line + 0.5, -0.08, (0, 1)
            elif side == "left":
                x, y, d = -0.08, 6.5 - line, (1, 0)
            else:
                x, y, d = 7.08, 6.5 - line, (-1, 0)
            used = s == (state.last_slot + 6) % 12 if state.last_slot >= 0 else False
            tri = np.array([[d[0] * 0.12, d[1] * 0.12], [-d[1] * 0.1 - d[0] * 0.06, d[0] * 0.1 - d[1] * 0.06],
                            [d[1] * 0.1 - d[0] * 0.06, -d[0] * 0.1 - d[1] * 0.06]]) + [x, y]
            ax.add_patch(Polygon(tri, closed=True, fc="#d0d0d0" if used else style.INK2, ec="none", zorder=3))
    if show_spare:
        x, y = 7.95, 3.5
        t = int(state.spare_treasure)
        h = None
        if heat is not None and t >= 0:
            h = heat.get(t, 0.0) / max(hmax, 1e-9)
        draw_tile(ax, x, y, int(state.spare), False, t, t in collected, h, label_ids)
        ax.text(x, y - 0.62, "spare", ha="center", va="top", fontsize=6.5, color=style.INK2)
    ax.set_xlim(-0.25, 8.55 if show_spare else 7.25)
    ax.set_ylim(-0.25, 7.25)
    ax.set_aspect("equal")
    ax.axis("off")
