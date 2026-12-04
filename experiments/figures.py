"""All figures of the paper, from the JSON results of the pipeline."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import style
from .common import read_jsonl, wilson
from .style import AQUA, BLUE, GREY, INK, INK2, ORANGE, plt

style.setup()


# ----------------------------------------------------------------- helpers
def _forest(ax, rows, x_key="win_rate", lo_key="ci_low", hi_key="ci_high", colors=None, markers=None,
            label_fmt="{:.1%}"):
    """Horizontal dot-and-whisker plot. rows: list of (label, result dict)."""
    ys = np.arange(len(rows))[::-1]
    for y, (lab, r), col, mk in zip(ys, rows, colors or [BLUE] * len(rows), markers or ["o"] * len(rows)):
        if not r or not r.get("games"):
            ax.text(0.01, y, "not run", va="center", fontsize=7, color=INK2, transform=ax.get_yaxis_transform())
            continue
        x, lo, hi = r[x_key], r.get(lo_key, r[x_key]), r.get(hi_key, r[x_key])
        ax.plot([lo, hi], [y, y], color=col, lw=2.0, solid_capstyle="round", alpha=0.45, zorder=3)
        ax.plot([x], [y], marker=mk, color=col, ms=6.5, mec="white", mew=1.0, zorder=4, ls="none")
        ax.annotate(r.get("text") or label_fmt.format(x), xy=(hi, y), xytext=(5, 0), textcoords="offset points", va="center",
                    fontsize=7, color=INK)
    ax.set_yticks(ys)
    ax.set_yticklabels([lab for lab, _ in rows])
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.4)


def _ma(y, w):
    y = np.asarray(y, float)
    out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - w + 1): i + 1]
        seg = seg[~np.isnan(seg)]
        if len(seg):
            out[i] = seg.mean()
    return out


# ---------------------------------------------------------- training curves
def _load_metrics(path):
    rows = {}
    for r in read_jsonl(path):
        if "iteration" in r:
            rows[int(r["iteration"])] = r  # resumed runs: keep the last row of each iteration
    return [rows[k] for k in sorted(rows)]


def fig_training(runs: list[tuple[str, Path]], out_dir, eval_games=48, window=5):
    """runs: [(label, metrics.jsonl)], concatenated on one iteration axis (az2 then az3)."""
    series, offset, bounds = [], 0, []
    for label, path in runs:
        m = _load_metrics(path)
        if not m:
            continue
        for r in m:
            series.append({**r, "x": offset + r["iteration"], "run": label})
        bounds.append((label, offset, offset + m[-1]["iteration"]))
        offset += m[-1]["iteration"]
    if not series:
        return None
    X = np.array([r["x"] for r in series])
    g = lambda k: np.array([r.get(k, np.nan) if r.get(k) is not None else np.nan for r in series], float)

    fig, axes = plt.subplots(2, 3, figsize=(style.TEXT_W, 3.9))
    axes = axes.ravel()

    def shade(ax):
        for i, (lab, a, b) in enumerate(bounds):
            if i >= 1:  # fine-tuning runs: shaded, labelled at the top right of their span
                ax.axvspan(a + 0.5, b + 0.5, color="#eef3fb", zorder=0, lw=0)
                ax.annotate(lab, xy=(b + 0.5, 1.0), xycoords=("data", "axes fraction"), ha="right",
                            va="top", fontsize=6.5, color=INK2, xytext=(-2, -1), textcoords="offset points")

    def evalplot(ax, key, col, mk, lab):
        y = g(key)
        ok = ~np.isnan(y)
        if not ok.any():
            return
        lo, hi = zip(*[wilson(v * eval_games, eval_games) for v in y[ok]])
        ax.fill_between(X[ok], lo, hi, color=col, alpha=0.10, lw=0, zorder=1)
        ax.plot(X[ok], y[ok], ls="none", marker=mk, ms=3, color=col, alpha=0.45, zorder=2)
        ax.plot(X[ok], _ma(y[ok], max(1, window // 2 + 1)), color=col, lw=1.6, zorder=3, label=lab)

    ax = axes[0]
    shade(ax)
    evalplot(ax, "mcts_win_rate_vs_greedy", BLUE, "o", "network + search")
    evalplot(ax, "net_win_rate_vs_greedy", GREY, "s", "network alone")
    style.parity(ax, label="parity", where="left")
    style.pct_axis(ax)
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1] * 1.15))
    ax.set_ylabel("win rate vs. 3 greedy")
    style.panel_title(ax, "a", "Strength")
    ax.legend(loc="upper left", handlelength=1.4, ncol=1)

    ax = axes[1]
    shade(ax)
    evalplot(ax, "mcts_cards_frac_vs_greedy", BLUE, "o", "network + search")
    evalplot(ax, "net_cards_frac_vs_greedy", GREY, "s", "network alone")
    style.pct_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("own cards collected")
    style.panel_title(ax, "b", "Progress in the game")

    ax = axes[2]
    shade(ax)
    for key, col, ls, lab in (("value_loss", BLUE, "-", "value (MSE)"), ("score_loss", AQUA, (0, (4, 2)), "score (MSE)")):
        y = g(key)
        if (~np.isnan(y)).any():
            ax.plot(X, y, color=col, alpha=0.25, lw=0.8)
            ax.plot(X, _ma(y, window), color=col, ls=ls, label=lab)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_ylabel("loss")
    style.panel_title(ax, "c", "Value and score heads")
    ax.legend(loc="upper right", handlelength=1.8)

    ax = axes[3]
    shade(ax)
    for key, col, ls, lab in (("policy_loss", BLUE, "-", "policy (CE)"), ("kl_search_vs_net", ORANGE, (0, (4, 2)), r"KL$(\pi_{\rm search}\,\Vert\,\pi_{\rm net})$")):
        y = g(key)
        if (~np.isnan(y)).any():
            ax.plot(X, y, color=col, alpha=0.25, lw=0.8)
            ax.plot(X, _ma(y, window), color=col, ls=ls, label=lab)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.45)
    ax.set_ylabel("nats")
    ax.set_xlabel("iteration")
    style.panel_title(ax, "d", "Policy distillation")
    ax.legend(loc="upper right", handlelength=1.8)

    ax = axes[4]
    shade(ax)
    y = g("belief_top1")
    if (~np.isnan(y)).any():
        ax.plot(X, y, color=BLUE, alpha=0.25, lw=0.8)
        ax.plot(X, _ma(y, window), color=BLUE, label="belief head top-1")
    y = g("net_best_eq_search_best")
    if (~np.isnan(y)).any():
        ax.plot(X, y, color=ORANGE, alpha=0.25, lw=0.8)
        ax.plot(X, _ma(y, window), color=ORANGE, ls=(0, (4, 2)), label="net top move = search's")
    style.pct_axis(ax)
    ax.set_ylim(0, 1)
    ax.set_xlabel("iteration")
    style.panel_title(ax, "e", "Belief and agreement")
    ax.legend(loc="center left", handlelength=1.8)

    ax = axes[5]
    shade(ax)
    y = g("game_length_turns")
    if (~np.isnan(y)).any():
        ax.plot(X, y, color=GREY, alpha=0.35, lw=0.8)
        ax.plot(X, _ma(y, window), color=INK2)
    ax.set_ylabel("turns per self-play game")
    ax.set_xlabel("iteration")
    style.panel_title(ax, "f", "Game length")
    for a in axes:
        a.set_xlim(X.min() - 0.5, X.max() + 0.5)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    return style.save(fig, out_dir, "fig_training")


# ---------------------------------------------------------------- main table
def fig_main(rows: list[tuple[str, dict]], out_dir):
    rows = [(l, r) for l, r in rows if r]
    if not rows:
        return None
    cols = [GREY if "reedy" in l else (BLUE if "Raven" in l or "RAVEN" in l else AQUA) for l, _ in rows]
    mks = ["D" if c == GREY else ("o" if c == BLUE else "s") for c in cols]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(style.TEXT_W, 0.32 * len(rows) + 0.9),
                                 gridspec_kw={"width_ratios": [1.35, 1]}, sharey=True)
    _forest(a1, rows, colors=cols, markers=mks)
    style.parity(a1, horizontal=False)
    style.pct_axis(a1, "x")
    a1.set_xlim(0, max(0.5, max(r.get("ci_high", 0) for _, r in rows) + 0.08))
    a1.set_xlabel("win rate vs. 3 greedy players (95% Wilson CI)")
    style.panel_title(a1, "a", "Winning")
    crow = [(l, {**r, "lo": r["cards_frac"], "hi": r["cards_frac"]}) for l, r in rows]
    _forest(a2, crow, x_key="cards_frac", lo_key="lo", hi_key="hi", colors=cols, markers=mks)
    style.pct_axis(a2, "x")
    a2.set_xlim(0, 1.12)
    a2.set_xlabel("own cards collected (mean)")
    style.panel_title(a2, "b", "Collecting")
    fig.tight_layout(w_pad=1.5)
    return style.save(fig, out_dir, "fig_main")


# ------------------------------------------------------------------ ablation
def fig_ablation(rows: list[tuple[str, dict, tuple | None]], out_dir):
    """rows: (label, result, paired difference vs default (d, lo, hi) or None)."""
    rows = [x for x in rows if x[1]]
    if not rows:
        return None
    palette = {"default": BLUE, "uniform": ORANGE, "oracle": AQUA}
    cols, mks = [], []
    for l, _, _ in rows:
        k = "oracle" if "racle" in l else ("uniform" if "niform" in l else "default")
        cols.append(palette[k] if k != "default" or "default" in l else "#559ae6")
        mks.append({"oracle": "^", "uniform": "s"}.get(k, "o"))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(style.TEXT_W, 0.34 * len(rows) + 0.95),
                                 gridspec_kw={"width_ratios": [1.25, 1]}, sharey=True)
    _forest(a1, [(l, r) for l, r, _ in rows], colors=cols, markers=mks)
    style.parity(a1, horizontal=False)
    style.pct_axis(a1, "x")
    a1.set_xlim(0, max(0.5, max(r.get("ci_high", 0) for _, r, _ in rows) + 0.08))
    a1.set_xlabel("win rate vs. 3 greedy (95% Wilson CI)")
    style.panel_title(a1, "a", "Win rate")
    drows = []
    for l, r, d in rows:
        drows.append((l, {"games": 1, "d": d[0], "lo": d[1], "hi": d[2]} if d else None))
    _forest(a2, [(l, x if x else {"games": 1, "d": 0, "lo": 0, "hi": 0, "text": "reference"}) for l, x in drows],
            x_key="d", lo_key="lo", hi_key="hi", colors=cols, markers=mks, label_fmt="{:+.1%}")
    drows = [(l, x if x else {"d": 0, "lo": 0, "hi": 0}) for l, x in drows]
    a2.axvline(0, color=GREY, lw=0.9, ls=(0, (4, 3)))
    style.pct_axis(a2, "x")
    lim = max([abs(v) for _, x in drows for v in (x["lo"], x["hi"])] + [0.05]) + 0.04
    a2.set_xlim(-lim, lim + 0.03)
    a2.set_xlabel("difference from default, same boards (paired 95% CI)")
    style.panel_title(a2, "b", "Paired difference")
    fig.tight_layout(w_pad=1.5)
    return style.save(fig, out_dir, "fig_ablation")


# ------------------------------------------------------------------- scaling
def fig_scaling(curves: dict[str, list[dict]], out_dir, measured_pooled: tuple | None = None):
    """curves: label -> list of results with 'sims'."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(style.TEXT_W, 2.35), gridspec_kw={"width_ratios": [1.5, 1]})
    spec = [(BLUE, "o", "-"), (ORANGE, "s", (0, (4, 2))), (AQUA, "^", ":")]
    allx = []
    for (lab, rs), (col, mk, ls) in zip(curves.items(), spec):
        rs = sorted([r for r in rs if r and r.get("games")], key=lambda r: r["sims"])
        if not rs:
            continue
        x = np.array([r["sims"] for r in rs])
        allx += list(x)
        y = np.array([r["win_rate"] for r in rs])
        lo = np.array([r["ci_low"] for r in rs])
        hi = np.array([r["ci_high"] for r in rs])
        a1.fill_between(x, lo, hi, color=col, alpha=0.10, lw=0)
        a1.plot(x, y, color=col, ls=ls, marker=mk, mec="white", mew=0.8, ms=5.5, label=lab)
        if not a2.lines:  # the cost does not depend on the belief: one series
            a2.plot(x, [r["think_s_per_decision"] for r in rs], color=INK2, marker="o", mec="white", mew=0.8, ms=5.5)
    if not allx:
        plt.close(fig)
        return None
    ticks = sorted(set(allx))
    for a in (a1, a2):
        a.set_xscale("log", base=2)
        a.set_xticks(ticks)
        a.set_xticklabels([str(t) for t in ticks])
        a.minorticks_off()
        a.set_xlabel("simulations per decision")
    style.parity(a1)
    style.pct_axis(a1)
    a1.set_ylim(0, max(0.5, a1.get_ylim()[1]))
    a1.set_ylabel("win rate vs. 3 greedy")
    a1.legend(loc="upper left", handlelength=2.2)
    style.panel_title(a1, "a", "Thinking longer")
    a2.set_yscale("log")
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    a2.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a2.yaxis.set_minor_formatter(NullFormatter())
    a2.set_ylabel("seconds per decision")
    style.panel_title(a2, "b", "Cost")
    fig.tight_layout(w_pad=1.5)
    return style.save(fig, out_dir, "fig_scaling")


# ---------------------------------------------------------------------- gate
def fig_gate(gate: dict, out_dir, new="az3", old="az2"):
    if not gate or not gate.get("h2h"):
        return None
    fig, axes = plt.subplots(1, 3, figsize=(style.TEXT_W, 1.9), gridspec_kw={"width_ratios": [1, 1.25, 1]})
    a = axes[0]
    h = gate["h2h"]
    a.bar([0], [h["win_rate"]], width=0.55, color=BLUE, zorder=3)
    a.errorbar([0], [h["win_rate"]], yerr=[[h["win_rate"] - h["ci_low"]], [h["ci_high"] - h["win_rate"]]],
               color=INK, lw=1, capsize=3, zorder=4)
    a.text(0, h["ci_high"] + 0.01, f"{h['win_rate']:.1%}", ha="center", va="bottom", fontsize=7)
    style.parity(a, label="parity", where="left")
    a.set_xticks([0])
    a.set_xticklabels([f"{new} vs. 3x {old}"])
    a.set_xlim(-0.7, 0.7)
    a.set_ylim(0, max(0.45, h["ci_high"] + 0.08))
    style.pct_axis(a)
    a.grid(axis="x", visible=False)
    style.panel_title(a, "a", "Head to head")
    a = axes[1]
    rows = [(old, gate.get("old_vs_greedy")), (new, gate.get("new_vs_greedy"))]
    for i, (lab, r) in enumerate(rows):
        if not r:
            continue
        col = BLUE if lab == new else "#8fbcef"
        a.bar([i], [r["win_rate"]], width=0.55, color=col, zorder=3)
        a.errorbar([i], [r["win_rate"]], yerr=[[r["win_rate"] - r["ci_low"]], [r["ci_high"] - r["win_rate"]]],
                   color=INK, lw=1, capsize=3, zorder=4)
        a.text(i, r["ci_high"] + 0.01, f"{r['win_rate']:.1%}", ha="center", va="bottom", fontsize=7)
    style.parity(a, label=None)
    a.set_xticks([0, 1])
    a.set_xticklabels([old, new])
    a.set_ylim(0, 0.6)
    style.pct_axis(a)
    a.grid(axis="x", visible=False)
    style.panel_title(a, "b", "Against 3 greedy")
    a = axes[2]
    vals = [(lab, r["turns"]) for lab, r in rows if r]
    for i, (lab, v) in enumerate(vals):
        a.bar([i], [v], width=0.55, color=BLUE if lab == new else "#8fbcef", zorder=3)
        a.text(i, v, f"{v:.1f}", ha="center", va="bottom", fontsize=7)
    a.set_xticks(range(len(vals)))
    a.set_xticklabels([l for l, _ in vals])
    a.set_ylabel("turns per game")
    a.grid(axis="x", visible=False)
    style.panel_title(a, "c", "Game length")
    fig.tight_layout(w_pad=1.6)
    return style.save(fig, out_dir, "fig_gate")


# ------------------------------------------------------------ belief curve
def fig_belief_curve(settings: dict[str, dict], out_dir):
    settings = {k: v for k, v in settings.items() if v and v.get("bins")}
    if not settings:
        return None
    nc = len(settings)
    fig, axes = plt.subplots(2, nc, figsize=(style.TEXT_W if nc > 1 else style.COL_W * 1.2, 3.6),
                             sharex=True, sharey="row", squeeze=False)
    for j, (title, s) in enumerate(settings.items()):
        b = s["bins"]
        x = np.arange(len(b))
        for i, top in enumerate(("top1", "top3")):
            a = axes[i, j]
            for key, col, mk, ls, lab in (("net", BLUE, "o", "-", "belief head"),
                                           ("rule", ORANGE, "s", (0, (4, 2)), "moved-closer rule"),
                                           ("uniform", GREY, "D", ":", "uniform")):
                y = np.array([v[f"{key}_{top}"] for v in b])
                se = np.array([v.get(f"{key}_{top}_se", 0.0) for v in b])
                if key != "uniform":
                    a.fill_between(x, y - 1.96 * se, y + 1.96 * se, color=col, alpha=0.12, lw=0)
                a.plot(x, y, color=col, ls=ls, marker=mk, ms=4.5, mec="white", mew=0.7, label=lab)
            style.pct_axis(a)
            a.set_ylim(0, None)
            if j == 0:
                a.set_ylabel(f"top-{top[-1]} accuracy")
            if i == 0:
                letter = "abcd"[j]
                style.panel_title(a, letter, f"{title}  (n = {s['queries']:,} queries)")
            if i == 1:
                a.set_xticks(x)
                a.set_xticklabels([v["label"] for v in b])
                a.set_xlabel("opponent moves observed since its last collection")
        if j == 0:
            axes[0, 0].legend(loc="upper left", handlelength=2.2)
    fig.tight_layout(h_pad=0.8, w_pad=1.2)
    return style.save(fig, out_dir, "fig_belief_curve")


# ---------------------------------------------------------- qualitative
def fig_qualitative(example: dict, net_path: str, out_dir, device="cpu"):
    if not example:
        return None
    import torch
    from labyrinth.env import LabyrinthEnv
    from labyrinth.observation import encode
    from labyrinth.tiles import TREASURE_NAMES
    from train.model import obs_config_from_args
    from .agents import load_net
    from .board_draw import draw_board, seq_cmap
    net, args = load_net(net_path, device)
    cfg = obs_config_from_args(args)
    env = LabyrinthEnv(obs_config=cfg, max_turns=400)
    env.reset(seed=example["seed"] + example["g"])
    states = {}
    for i, a in enumerate(example["actions"]):
        if i in (example["step_before"], example["step_after"]):
            states[i] = env.state.clone()
        if i > example["step_after"]:
            break
        env.step(a)
    o, q, t = example["o"], example["q"], example["t"]
    beliefs = {}
    for k, s in states.items():
        ob = encode(s, o, cfg, 400)
        T = lambda key, dt: torch.as_tensor(ob[key][None], dtype=dt)
        with torch.no_grad():
            _, _, bl = net.cpu().forward_full(T("planes", torch.float32), T("vector", torch.float32),
                                              T("action_mask", torch.bool))
        i = (q - o) % s.num_players
        beliefs[k] = torch.softmax(bl[0, i - 1].float(), -1).numpy()
    sb, sa = example["step_before"], example["step_after"]
    fig = plt.figure(figsize=(style.TEXT_W, 2.45))
    seat_name = ["yellow", "red", "blue", "green"]
    for j, (k, lab) in enumerate(((sb, "Before"), (sa, "Two moves later"))):
        ax = fig.add_axes([0.0 + 0.33 * j, 0.02, 0.31, 0.86])
        heat = {tt: float(beliefs[k][tt]) for tt in range(24)}
        draw_board(ax, states[k], heat=heat, highlight=t, trail_of=q if j == 1 else None)
        style.panel_title(ax, "ab"[j], f"{lab}: P(true target) = {beliefs[k][t]:.0%}")
    ax = fig.add_axes([0.79, 0.2, 0.2, 0.63])
    top = list(np.argsort(-(beliefs[sb] + beliefs[sa]))[:6])
    if t not in top:
        top[-1] = t
    top = sorted(top, key=lambda x: -beliefs[sa][x])
    y = np.arange(len(top))[::-1]
    ax.barh(y + 0.19, [beliefs[sb][x] for x in top], height=0.36, color="#c3dbf6", label="before", zorder=3)
    bars = ax.barh(y - 0.19, [beliefs[sa][x] for x in top], height=0.36, color=BLUE, label="two moves later",
                   zorder=3)
    for b, x in zip(bars, top):
        if x == t:
            b.set_edgecolor(INK)
            b.set_linewidth(0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{TREASURE_NAMES[x]} ({x})" + ("  true" if x == t else "") for x in top], fontsize=6.8)
    for lab, x in zip(ax.get_yticklabels(), top):
        if x == t:
            lab.set_fontweight("bold")
    ax.tick_params(axis="y", length=0, colors=INK)
    ax.grid(axis="y", visible=False)
    style.pct_axis(ax, "x")
    ax.set_xlabel(f"{seat_name[o]}'s belief about {seat_name[q]}")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=1.0, columnspacing=0.8,
              fontsize=6.8, borderaxespad=0.2)
    ax.set_title(r"$\bf{(c)}$ Belief over treasures", loc="left", pad=16)
    return style.save(fig, out_dir, "fig_qualitative")


def fig_board(seed: int, out_dir):
    from labyrinth.env import LabyrinthEnv
    from .board_draw import draw_board
    env = LabyrinthEnv()
    env.reset(seed=seed)
    fig, ax = plt.subplots(figsize=(style.COL_W, style.COL_W * 0.9))
    draw_board(ax, env.state)
    return style.save(fig, out_dir, "fig_board")
