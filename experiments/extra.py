"""The three reviewer experiments, in one command, on the same 200 boards as the paper.

    python -m experiments.extra                # everything (resumable: rerun the same command to continue)
    python -m experiments.extra --plan         # only the time estimate
    python -m experiments.extra --quick        # few-minute smoke test of the whole chain (*_quick folders)
    python -m experiments.extra --tables-only  # rewrite the tables from the games already played

Stages (``--only`` / ``--skip`` take a comma-separated subset):

1. ``nonet``     the same IS-MCTS with *no network* (hand-written prior and value) at RAVEN's budget and at a
                 larger one, against 3 greedy: how much comes from the search and how much from the model.
2. ``joint``     Algorithm 1 with exact joint sampling of the opponents' targets (distinct treasures) instead of
                 the sequential draw, paired with the sequential rows; plus an offline measure of how far apart
                 the two distributions are on real game states (total variation).
3. ``opponents`` a second scripted opponent: every agent against 3 *defensive greedy* players.
4. ``fullobs``   the full-observability regime (opponents' current targets public, future cards still hidden):
                 the search agents with the true targets, against greedy and against defensive greedy players
                 that also see the targets.

Game records go to the same folder as ``run_all`` (``runs/paper/games``): the rows already played by the paper
pipeline (RAVEN 128 sims, its ablation, the raw network, greedy) are *reused*, not replayed, and all new rows are
paired with them (game g = board seed+g, agent in seat g % 4). Tables: ``paper/generated/tab_nonet.tex``,
``tab_joint.tex``, ``tab_opponents.tex``, ``tab_fullobs.tex`` and the macros ``results_extra.tex``.
Numbers: ``runs/paper/results_extra.json``.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

STAGES = ["nonet", "joint", "opponents", "fullobs"]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=123000)
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available)")
    ap.add_argument("--net", default="runs/az2/latest.pt", help="RAVEN's network (same path string as run_all)")
    ap.add_argument("--tag", default="az2", help="name of that network in the game files (az2 as in run_all)")
    ap.add_argument("--sims", type=int, default=128, help="RAVEN's simulations (paper: 128)")
    ap.add_argument("--nonet-sims", default="128,512",
                    help="budgets of the search without network (the first one should equal --sims)")
    ap.add_argument("--no-nonet-uniform", action="store_true",
                    help="skip the row with a fully uniform prior (also over the moves)")
    ap.add_argument("--nonet-rollout", type=int, default=0,
                    help="if > 0, adds a row with D-turn playouts (random insertion, greedy move) before the "
                         "value function; about 3x slower")
    ap.add_argument("--joint-eps", default="0.1,0", help="belief mixing values of the joint-vs-sequential ablation")
    ap.add_argument("--tv-games", type=int, default=30, help="greedy games whose states feed the TV measure")
    ap.add_argument("--defgreedy-lam", type=float, default=0.3,
                    help="weight of defence for the defensive greedy (units: Manhattan steps per unit of threat)")
    ap.add_argument("--out", default="runs/paper")
    ap.add_argument("--paper-dir", default="paper/generated")
    ap.add_argument("--only", default=None, help=f"comma-separated subset of {STAGES}")
    ap.add_argument("--skip", default="", help="comma-separated stages to skip")
    ap.add_argument("--plan", action="store_true", help="print the time estimate and exit")
    ap.add_argument("--tables-only", action="store_true", help="play nothing; tables from what is played")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (few games, few simulations)")
    a = ap.parse_args(argv)
    if a.quick:
        a.games, a.sims, a.nonet_sims, a.tv_games = 8, 8, "8,16", 2
        a.out, a.paper_dir = a.out + "_quick", a.paper_dir + "_quick"
    if a.device is None:
        try:
            import torch
            a.device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            a.device = "cpu"
    return a


def _eps_flag(e: float) -> str:
    """Spec flag and name suffix exactly as run_all writes them (so the games are reused)."""
    return "" if abs(e - 0.1) < 1e-12 else f":eps={e:g}"


def _name(flag: str) -> str:
    return flag.replace(":", "_").replace("=", "")


def build_plan(a):
    """(stage, key, match name, agent, opponent). Names and specs of the rows shared with run_all are identical."""
    M, T, S = a.net, a.tag, a.sims
    nn = [int(x) for x in a.nonet_sims.split(",") if x]
    D = f"defgreedy:lam={a.defgreedy_lam:g}" if abs(a.defgreedy_lam - 0.3) > 1e-12 else "defgreedy"
    Do = D + ":oracle"
    raven, net, ism = f"mcts:{M}:{S}", f"net:{M}", f"ismcts:{nn[0]}"
    P = []
    # 1. search without network
    P += [("nonet", "raven", f"{T}_mcts{S}", raven, "greedy"),
          ("nonet", "net", f"{T}_net", net, "greedy"),
          ("nonet", "greedy", "greedy", "greedy", "greedy")]
    for s in nn:
        P.append(("nonet", f"ismcts{s}", f"ismcts{s}", f"ismcts:{s}", "greedy"))
    if not a.no_nonet_uniform:
        P.append(("nonet", f"ismcts{nn[0]}_uniform", f"ismcts{nn[0]}_uniform", f"ismcts:{nn[0]}:uniform", "greedy"))
    if a.nonet_rollout > 0:
        R = a.nonet_rollout
        P.append(("nonet", f"ismcts{nn[0]}_rollout", f"ismcts{nn[0]}_rollout{R}", f"ismcts:{nn[0]}:rollout={R}",
                  "greedy"))
    # 2. exact joint sampling vs the sequential draw of Algorithm 1
    for e in [float(x) for x in a.joint_eps.split(",") if x]:
        f = _eps_flag(e)
        P.append(("joint", f"seq:{e:g}", f"{T}_mcts{S}{_name(f)}", f"mcts:{M}:{S}{f}", "greedy"))
        P.append(("joint", f"joint:{e:g}", f"{T}_mcts{S}{_name(f)}_joint", f"mcts:{M}:{S}{f}:joint", "greedy"))
    # 3. a second scripted opponent
    dn, don = _name(":" + D)[1:], _name(":" + Do)[1:]
    P += [("opponents", "greedy", f"greedy_vs_{dn}", "greedy", D),
          ("opponents", "defgreedy", f"{dn}_vs_{dn}", D, D),
          ("opponents", "defgreedy_vs_greedy", f"{dn}_vs_greedy", D, "greedy"),
          ("opponents", "net", f"{T}_net_vs_{dn}", net, D),
          ("opponents", "ismcts", f"ismcts{nn[0]}_vs_{dn}", ism, D),
          ("opponents", "raven", f"{T}_mcts{S}_vs_{dn}", raven, D)]
    # 4. full observability (current targets public)
    P += [("fullobs", "raven:full:greedy", f"{T}_mcts{S}_oracle", f"mcts:{M}:{S}:oracle", "greedy"),
          ("fullobs", "ismcts:full:greedy", f"ismcts{nn[0]}_oracle", f"ismcts:{nn[0]}:oracle", "greedy"),
          ("fullobs", "greedy:full:def", f"greedy_vs_{don}", "greedy", Do),
          ("fullobs", "ismcts:full:def", f"ismcts{nn[0]}_oracle_vs_{don}", f"ismcts:{nn[0]}:oracle", Do),
          ("fullobs", "raven:full:def", f"{T}_mcts{S}_oracle_vs_{don}", f"mcts:{M}:{S}:oracle", Do)]
    return P


# ---------------------------------------------------------------- estimate
def calibrate(a):
    from experiments.matches import play_game
    import torch
    torch.set_num_threads(1)
    out = {}
    if Path(a.net).exists():
        s = 4 if a.quick else 16
        r = play_game((0, f"mcts:{a.net}:{s}", "greedy", a.seed, 400, a.device))
        out["mcts"] = (r["think_s"] / s, max(10, r["decisions"]))
    s = 4 if a.quick else 16
    r = play_game((0, f"ismcts:{s}", "greedy", a.seed, 400, "cpu"))
    out["ismcts"] = (r["think_s"] / s, max(10, r["decisions"]))
    r = play_game((0, "defgreedy", "defgreedy", a.seed, 400, "cpu"))
    out["defgreedy"] = (r["think_s"], max(10, r["decisions"]))
    return out


def estimate(a, plan, out):
    from experiments.agents import parse
    from experiments.common import read_jsonl
    cal = calibrate(a)
    est, seen = {}, set()
    for stage, key, name, agent, opp in plan:
        if name in seen:
            continue
        seen.add(name)
        done = len({r["g"] for r in read_jsonl(out / "games" / f"{name}.jsonl")
                    if r.get("agent") == agent and r.get("opponent") == opp and r.get("seed") == a.seed
                    and r.get("layout", "1v3") == "1v3" and r["g"] < a.games})
        d = parse(agent)
        dec = cal.get("ismcts", (0, 70))[1]
        cost = 0.01
        if d["kind"] in ("mcts", "ismcts") and d["kind"] in cal:
            per, dec = cal[d["kind"]]
            cost = d["sims"] * per * (1.4 if d["kind"] == "ismcts" and d.get("rollout") else 1.0)
            if d["kind"] == "ismcts" and d.get("rollout"):
                cost *= 3
        if parse(opp)["kind"] == "defgreedy":
            cost += 3 * cal["defgreedy"][0]
        est[name] = (stage, (a.games - done) * dec * (cost + 0.005) / (a.workers * 0.85), done >= a.games)
    return est


# ---------------------------------------------------------------- TV measure
def tv_measure(a, eps_list):
    """How far the sequential draw of Algorithm 1 is from the exact joint distribution, on real states:
    the observer's belief at every shift decision of ``--tv-games`` games between 4 greedy players."""
    import numpy as np
    from experiments.agents import load_net
    from experiments.baselines import joint_target_distribution, sequential_target_distribution
    from labyrinth.agents import GreedyAgent
    from labyrinth.env import LabyrinthEnv
    from labyrinth.tiles import HOME, NUM_TREASURES
    from train.mcts import MCTS
    from train.model import obs_config_from_args
    net, args = load_net(a.net, "cpu")
    if not getattr(net, "belief_trained", False):
        return None
    cfg = obs_config_from_args(args)
    res = {}
    for e in eps_list:
        m = MCTS(net, obs_config=cfg, belief=True, belief_eps=e, device="cpu")
        tv, tvm, n = [], [], 0
        for g in range(a.tv_games):
            env = LabyrinthEnv(obs_config=cfg)
            env.reset(seed=a.seed + g)
            ags = [GreedyAgent(a.seed + 7 * g + p) for p in range(4)]
            while True:
                s, p = env.state, env.current_player
                if s.phase == 0 and s.turn % 2 == 0:  # every other turn is plenty
                    b = m.opponent_beliefs(s, p)
                    known = set(s.collected_treasures())
                    if s.target(p) != HOME:
                        known.add(s.target(p))
                    unseen = [t for t in range(NUM_TREASURES) if t not in known]
                    opps = [q for q in b if s.found[q] < len(s.decks[q])]
                    if len(opps) >= 2:
                        J = joint_target_distribution(unseen, [b[q] for q in opps])
                        Q = sequential_target_distribution(unseen, [b[q] for q in opps])
                        tv.append(0.5 * np.abs(J - Q).sum())
                        k = len(opps)
                        marg = [max(0.5 * np.abs(J.sum(tuple(x for x in range(k) if x != j))
                                                 - Q.sum(tuple(x for x in range(k) if x != j))).sum()
                                    for j in range(k))]
                        tvm.append(marg[0])
                        n += 1
                a_ = ags[p].act(env.observe(p), env.state, p)
                _, _, term, trunc, _ = env.step(a_)
                if term or trunc:
                    break
        res[f"{e:g}"] = {"states": n, "tv_joint_mean": float(np.mean(tv)) if tv else float("nan"),
                         "tv_joint_p95": float(np.percentile(tv, 95)) if tv else float("nan"),
                         "tv_marginal_max_mean": float(np.mean(tvm)) if tvm else float("nan")}
        print(f"     eps={e:g}: {n} states, TV(joint, sequential) mean {res[f'{e:g}']['tv_joint_mean']:.4f}"
              f" (95th pct {res[f'{e:g}']['tv_joint_p95']:.4f}); worst per-opponent marginal TV mean "
              f"{res[f'{e:g}']['tv_marginal_max_mean']:.4f}", flush=True)
    return res


# ---------------------------------------------------------------- LaTeX
def _num_word(x) -> str:
    w = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]
    return "".join(w[int(c)] if c.isdigit() else ("Pt" if c == "." else "") for c in str(x))


def write_tables(R: dict, a, pdir: Path) -> list[str]:
    from experiments.latex import _ci, _d, _p
    pdir.mkdir(parents=True, exist_ok=True)
    hdr = f"% generated by experiments/extra.py -- do not edit by hand (seed {a.seed})\n"
    files, mac = [], [hdr]
    S, nn = a.sims, [int(x) for x in a.nonet_sims.split(",") if x]
    seeds = f"seeds {a.seed}--{a.seed + a.games - 1}"

    def ok(r):
        return bool(r and r.get("games"))

    def row(label, r, d=None, bold=False):
        if not ok(r):
            return None
        cells = [label, str(r["games"]), _p(r["win_rate"]), _ci(r), _d(d) if d is not None else "--",
                 _p(r["cards_frac"]), f"{r['turns']:.1f}"]
        if bold:
            cells = [f"\\textbf{{{c}}}" for c in cells]
        return " & ".join(cells) + " \\\\"

    def macro(name, r, d=None):
        if ok(r):
            mac.append(f"\\newcommand{{\\resX{name}Win}}{{{_p(r['win_rate'])}}}")
            mac.append(f"\\newcommand{{\\resX{name}CI}}{{{_ci(r)}}}")
            mac.append(f"\\newcommand{{\\resX{name}Cards}}{{{_p(r['cards_frac'])}}}")
        if d:
            mac.append(f"\\newcommand{{\\resX{name}Delta}}{{{100 * d[0]:+.1f}}}")
            mac.append(f"\\newcommand{{\\resX{name}DeltaCI}}{{[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]}}")

    def table(fname, colhead, rows, caption, label):
        rows = [r for r in rows if r]
        if not rows:
            return
        body = "\n".join(rows).replace("@@MID@@ \\\\", "\\midrule")
        txt = (hdr + "\\begin{table}[t]\n\\centering\\small\n\\resizebox{\\linewidth}{!}{%\n"
               "\\begin{tabular}{lrrccrr}\n\\toprule\n" + colhead + " \\\\\n\\midrule\n" + body +
               "\n\\bottomrule\n\\end{tabular}}\n\\caption{" + caption + "}\n\\label{" + label + "}\n\\end{table}\n")
        (pdir / fname).write_text(txt, encoding="utf-8")
        files.append(fname)

    head = "{} & Games & Win rate & 95\\% CI & $\\Delta$ vs.\\ {} (pts) & Cards & Turns"
    mid = "@@MID@@ \\\\"

    # 1 ---- no network
    n1 = R.get("nonet") or {}
    if n1:
        rows = [row("Greedy (reference)", n1.get("greedy", [None])[0]),
                row("az2 network, no search", (n1.get("net") or [None])[0], (n1.get("net") or [None, None])[1]),
                row(f"\\RAVEN{{}} (az2 + IS-MCTS, {S} sims)", (n1.get("raven") or [None])[0], bold=True), mid]
        for s in nn:
            r, d = n1.get(f"ismcts{s}") or (None, None)
            rows.append(row(f"IS-MCTS, no network, {s} sims", r, d))
        r, d = n1.get(f"ismcts{nn[0]}_uniform") or (None, None)
        rows.append(row(f"IS-MCTS, no network, {nn[0]} sims, uniform prior", r, d))
        r, d = n1.get(f"ismcts{nn[0]}_rollout") or (None, None)
        rows.append(row(f"IS-MCTS, no network, {nn[0]} sims, {a.nonet_rollout}-turn playouts", r, d))
        table("tab_nonet.tex", head.format("Agent (vs.\\ 3 greedy)", "\\RAVEN{}"), rows,
              "Search without a network. The IS-MCTS rows run exactly \\RAVEN{}'s search (single-observer tree, "
              "max$^n$ backups, batched insertion expansion, PUCT, tree reuse) with the network replaced by a "
              "hand-written prior (uniform over insertions, distance to the target over moves) and a hand-written "
              "value (cards found plus closeness to the current target, through a softmax), with uniform "
              f"determinisations. Same boards ({seeds}); $\\Delta$ is the paired difference from \\RAVEN{{}} with a "
              "95\\% bootstrap interval.", "tab:nonet")
        for k, (r, d) in n1.items():
            macro("Nonet" + "".join(_num_word(c) if c.isdigit() else c.title() for c in k.replace("_", "")), r, d)

    # 2 ---- joint sampling
    j = R.get("joint") or {}
    if j.get("rows"):
        rows = []
        for e, (rs, rj, d) in j["rows"].items():
            el = f"$\\varepsilon={e}$" + (" (default)" if e == "0.1" else "")
            rows.append(row(f"Sequential draw (Alg.~\\ref{{alg:det}}), {el}", rs))
            rows.append(row(f"Exact joint sampling, {el}", rj, d))
            macro("JointSeq" + _num_word(e), rs)
            macro("Joint" + _num_word(e), rj, d)
            rows.append(mid)
        if rows and rows[-1] == mid:
            rows.pop()
        tv = j.get("tv") or {}
        tvs = "; ".join(f"$\\varepsilon={e}$: mean {v['tv_joint_mean']:.3f} over {v['states']} states"
                        for e, v in tv.items() if v.get("states"))
        for e, v in tv.items():
            if v.get("states"):
                mac.append(f"\\newcommand{{\\resXTv{_num_word(e)}}}{{{v['tv_joint_mean']:.3f}}}")
                mac.append(f"\\newcommand{{\\resXTvMarg{_num_word(e)}}}{{{v['tv_marginal_max_mean']:.3f}}}")
        table("tab_joint.tex", head.format(f"Determinisation of \\RAVEN{{}} (az2, {S} sims, vs.\\ 3 greedy)",
                                           "sequential"), rows,
              "Exact joint sampling of the opponents' current targets, $P(g_1,\\dots,g_k)\\propto\\prod_j "
              "\\tilde b_j(g_j)$ restricted to distinct unseen treasures, against the sequential draw of "
              f"\\cref{{alg:det}}. Same boards ({seeds}); $\\Delta$ is the paired difference from the sequential row "
              "with the same $\\varepsilon$." + (f" Total-variation distance between the two distributions on states "
                                                 f"of greedy games: {tvs}." if tvs else ""), "tab:joint")

    # 3 ---- defensive greedy / 4 ---- full observability: one table each
    o = R.get("opponents") or {}
    if o:
        lab = {"greedy": "Greedy", "defgreedy": "Defensive greedy", "net": "az2 network, no search",
               "ismcts": f"IS-MCTS, no network, {nn[0]} sims", "raven": f"\\RAVEN{{}} ({S} sims)"}
        rows = []
        for k in ("greedy", "defgreedy", "net", "ismcts", "raven"):
            r, d = o.get(k) or (None, None)
            rows.append(row(lab[k], r, d, bold=(k == "raven")))
            macro("Def" + k.title(), r, d)
        r = (o.get("defgreedy_vs_greedy") or (None, None))[0]
        macro("DefVsGreedy", r)
        extra = (f" For reference, one defensive greedy against three greedy players wins {_p(r['win_rate'])} "
                 f"{_ci(r)}." if ok(r) else "")
        table("tab_opponents.tex", head.format("Agent (vs.\\ 3 defensive greedy)", "3 greedy"), rows,
              "A second scripted opponent. The defensive greedy moves like greedy but chooses its insertion to "
              f"trade up to {10 * a.defgreedy_lam:g} steps of its own progress for shrinking the regions the "
              "opponents' pawns can reach (it never sees their targets). Same boards "
              f"({seeds}); $\\Delta$ is the paired difference of the same agent from its games against 3 greedy."
              + extra, "tab:opponents")
    fo = R.get("fullobs") or {}
    if fo:
        lab = {"raven:full:greedy": f"\\RAVEN{{}} ({S} sims), vs.\\ 3 greedy",
               "ismcts:full:greedy": f"IS-MCTS no network ({nn[0]} sims), vs.\\ 3 greedy",
               "greedy:full:def": "Greedy, vs.\\ 3 defensive greedy",
               "ismcts:full:def": f"IS-MCTS no network ({nn[0]} sims), vs.\\ 3 defensive greedy",
               "raven:full:def": f"\\RAVEN{{}} ({S} sims), vs.\\ 3 defensive greedy"}
        rows = []
        for k in ("raven:full:greedy", "ismcts:full:greedy", mid, "greedy:full:def", "ismcts:full:def",
                  "raven:full:def"):
            if k == mid:
                rows.append(mid)
                continue
            r, d = fo.get(k) or (None, None)
            rows.append(row(lab[k], r, d))
            macro("Full" + "".join(x.title() for x in k.split(":")), r, d)
        table("tab_fullobs.tex", head.format("Full observability (current targets public)", "partial"), rows,
              "The full-observability regime of the benchmark: every player's \\emph{current} target is public "
              "(future cards stay hidden). The search agents sample the true current targets instead of "
              "determinising them; the defensive greedy opponents push the true targets out of reach. $\\Delta$ is "
              "the paired difference from the same agent and opponents under the official partial observability, "
              f"on the same boards ({seeds}): it measures the price of the hidden information.", "tab:fullobs")
    (pdir / "results_extra.tex").write_text("\n".join(mac) + "\n", encoding="utf-8")
    files.append("results_extra.tex")
    return files


# ---------------------------------------------------------------- pipeline
def main(argv=None):
    a = parse_args(argv)
    sys.path.insert(0, str(Path.cwd()))
    from experiments.common import fmt_time, paired_bootstrap, read_json, write_json
    from experiments.matches import Runner, summarize
    out, pdir = Path(a.out), Path(a.paper_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = build_plan(a)
    skip = [s for s in a.skip.split(",") if s]
    stages = [s for s in (a.only.split(",") if a.only else STAGES) if s not in skip]
    have_net = Path(a.net).exists()
    print(f"[extra] seed {a.seed} | {a.games} games per match | workers {a.workers} | device {a.device}")
    print(f"[extra] network {a.net}  {'OK' if have_net else 'MISSING: its rows are skipped'}")
    if not have_net:
        plan = [p for p in plan if a.net not in p[3] and a.net not in p[4]]
    if not a.tables_only:
        est = estimate(a, [p for p in plan if p[0] in stages], out)
        tot = sum(v[1] for v in est.values())
        print("\n[extra] estimated time (games already played are not counted):")
        for st in stages:
            sub = [(n, s, dn) for n, (g, s, dn) in est.items() if g == st]
            if sub:
                print(f"  {st:10s} {fmt_time(sum(s for _, s, _ in sub)):>8s}")
                for n, s, dn in sub:
                    print(f"     {n:44s} {fmt_time(s):>8s}{'   (already played)' if dn else ''}")
        print(f"  {'TOTAL':10s} {fmt_time(tot):>8s}   (rough: +-50%)\n")
        if a.plan:
            return
    runner = Runner(out, a.workers, a.device, a.seed)
    R = read_json(out / "results_extra.json", {}) or {}
    t0 = time.time()

    def match(p):
        _, _, name, agent, opp = p
        if a.tables_only:
            recs = runner.records(name, agent, opp, a.games)
            s = summarize(recs)
            s.update({"name": name, "agent": agent, "opponent": opp})
            return s if recs else None
        return runner.match(name, agent, opp, a.games)

    def wins(p):
        return {r["g"]: r["win"] for r in runner.records(p[2], p[3], p[4], a.games)}

    def delta(p, q):
        x, y = wins(p), wins(q)
        c = sorted(set(x) & set(y))
        return paired_bootstrap([x[g] for g in c], [y[g] for g in c], seed=a.seed) if c else None

    def save():
        try:
            files = write_tables(R, a, pdir)
        except Exception as e:  # never lose the games because of a table
            print(f"[extra] LaTeX tables: {type(e).__name__}: {e}")
            files = []
        write_json(out / "results_extra.json", R)
        return files

    by = lambda st: {p[1]: p for p in plan if p[0] == st}
    nn0 = a.nonet_sims.split(",")[0]
    try:
        for i, st in enumerate(stages, 1):
            print(f"\n==================== [{i}/{len(stages)}] {st} ====================", flush=True)
            t = time.time()
            P = by(st)
            if st == "nonet":
                res = {k: match(p) for k, p in P.items()}
                ref = P.get("raven")
                R["nonet"] = {k: (res[k], delta(p, ref) if ref and k not in ("raven", "greedy") else None)
                              for k, p in P.items()}
                if ref:
                    for k in R["nonet"]:
                        if k.startswith("ismcts") and R["nonet"][k][1]:
                            d = R["nonet"][k][1]
                            print(f"     {k} - RAVEN: {100 * d[0]:+.1f} pts [{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
            elif st == "joint":
                res = {k: match(p) for k, p in P.items()}
                rows = {}
                for k in P:
                    if k.startswith("seq:"):
                        e = k[4:]
                        jk = f"joint:{e}"
                        d = delta(P[jk], P[k]) if jk in P else None
                        rows[e] = (res[k], res.get(jk), d)
                        if d:
                            print(f"     eps={e}: joint - sequential {100 * d[0]:+.1f} pts "
                                  f"[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
                R["joint"] = {"rows": rows, "tv": (R.get("joint") or {}).get("tv")}
                if have_net and not a.tables_only and not R["joint"]["tv"]:
                    print("  offline: distance between the sequential and the exact joint distributions")
                    R["joint"]["tv"] = tv_measure(a, [float(x) for x in a.joint_eps.split(",") if x])
            elif st == "opponents":
                res = {k: match(p) for k, p in P.items()}
                ref_vs_greedy = {"greedy": ("nonet", "greedy"), "net": ("nonet", "net"),
                                 "ismcts": ("nonet", f"ismcts{nn0}"), "raven": ("nonet", "raven"),
                                 "defgreedy": ("opponents", "defgreedy_vs_greedy")}
                R["opponents"] = {}
                for k, p in P.items():
                    q = ref_vs_greedy.get(k)
                    q = by(q[0]).get(q[1]) if q else None
                    if q and not a.tables_only and not runner.records(q[2], q[3], q[4], a.games):
                        match(q)  # the paired reference against 3 greedy (normally already played)
                    R["opponents"][k] = (res[k], delta(p, q) if q else None)
            elif st == "fullobs":
                res = {k: match(p) for k, p in P.items()}
                partial = {"raven:full:greedy": ("nonet", "raven"), "ismcts:full:greedy": ("nonet", f"ismcts{nn0}"),
                           "greedy:full:def": ("opponents", "greedy"), "ismcts:full:def": ("opponents", "ismcts"),
                           "raven:full:def": ("opponents", "raven")}
                R["fullobs"] = {}
                for k, p in P.items():
                    q = by(partial[k][0]).get(partial[k][1])
                    if q and not a.tables_only and not runner.records(q[2], q[3], q[4], a.games):
                        match(q)
                    R["fullobs"][k] = (res[k], delta(p, q) if q else None)
                    d = R["fullobs"][k][1]
                    if d and res[k]:
                        print(f"     {k}: full {res[k]['win_rate']:.1%}, full - partial {100 * d[0]:+.1f} pts "
                              f"[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
            save()
            print(f"  [{st}] done in {fmt_time(time.time() - t)}", flush=True)
    except KeyboardInterrupt:
        print("\n[extra] interrupted. Games played so far are saved: run the same command again to continue.")
        runner.close(terminate=True)
        save()
        return
    runner.close()
    files = save()
    print(f"\n[extra] finished in {fmt_time(time.time() - t0)}")
    print(f"[extra] tables and macros: {pdir}/ ({', '.join(files)})")
    print(f"[extra] all numbers: {out / 'results_extra.json'}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
