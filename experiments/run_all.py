"""Every evaluation, ablation and figure of the paper, in order, in one command.

    python -m experiments.run_all                 # the whole thing (resumable: rerun to continue)
    python -m experiments.run_all --plan          # only print the time estimate
    python -m experiments.run_all --quick         # 5-minute smoke test of the whole chain
    python -m experiments.run_all --figures-only  # redraw figures/tables from the games already played

All matches use the same boards: game g is board ``--seed + g`` (default 123000),
with the agent in seat g % 4. Results: ``runs/paper/`` (one JSON line per game,
results.json); figures and LaTeX tables: ``paper/generated/``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import sys
import time
from pathlib import Path

import numpy as np

STAGES = ["board", "training", "variants", "main", "ablation", "scaling", "gate", "belief", "belief_vs_raven", "az2_vs_bc",
          "humans"]
DEFAULT_SKIP = ["gate", "humans"]  # run with --only gate / --only humans when needed


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=123000, help="first board seed (game g uses seed+g)")
    ap.add_argument("--games", type=int, default=200, help="games per match (vs greedy)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default=None, help="cuda | cpu (default: cuda if available). "
                    "If the GPU gives errors with many workers, use --device cpu")
    ap.add_argument("--bc", default="runs/bc2/final.pt", help="imitation network")
    ap.add_argument("--ppo", default="runs/selfplay/final.pt",
                    help="PPO self-play network (rows of the main table; skipped if missing; "
                         "falls back to latest.pt in the same folder)")
    ap.add_argument("--no-ppo-mcts", action="store_true", help="only the raw PPO network (skips its ~1h search row)")
    ap.add_argument("--variants-games", type=int, default=300, help="greedy games per rule variant")
    ap.add_argument("--az2", default="runs/az2/latest.pt")
    ap.add_argument("--az3", default="runs/az3/latest.pt")
    ap.add_argument("--main", default="az2", choices=["az2", "az3"], help="network used for ablation, scaling, belief")
    ap.add_argument("--h0", default=None, help="optional: network trained with --history 0 (ablation row)")
    ap.add_argument("--sims", type=int, default=128, help="simulations of RAVEN in the main table and ablation")
    ap.add_argument("--bc-sims", type=int, default=64)
    ap.add_argument("--sims-list", default="16,32,64,128,256,512", help="scaling curve")
    ap.add_argument("--scaling-uniform", default="16,64,128,512",
                    help="points of the uniform-determinisation curve ('' to skip)")
    ap.add_argument("--h2h-games", type=int, default=200)
    ap.add_argument("--h2h-sims", type=int, default=64,
                    help="simulations of every player in the matches between search agents "
                         "(gate, belief_vs_raven, az2_vs_bc)")
    ap.add_argument("--bvr-games", type=int, default=200,
                    help="belief_vs_raven: games per direction (1 belief vs 3 uniform, 1 uniform vs 3 belief)")
    ap.add_argument("--azbc-games", type=int, default=200,
                    help="az2_vs_bc: games of the 2v2 match (every board twice, seats swapped)")
    ap.add_argument("--azbc-1v3-games", type=int, default=100,
                    help="az2_vs_bc: games per direction of the 1v3 matches (0 skips them)")
    ap.add_argument("--probe-games", type=int, default=100)
    ap.add_argument("--probe-sims", type=int, default=32, help="search of the RAVEN players in the belief probe")
    ap.add_argument("--train-runs", default="az2=runs/az2/metrics.jsonl,az3=runs/az3/metrics.jsonl")
    ap.add_argument("--train-eval-games", type=int, default=48, help="games per evaluation point during training")
    ap.add_argument("--games-dir", default="games", help="games against humans recorded by the app")
    ap.add_argument("--out", default="runs/paper")
    ap.add_argument("--paper-dir", default="paper/generated")
    ap.add_argument("--only", default=None, help=f"comma-separated subset of {STAGES}")
    ap.add_argument("--skip", default=None, help=f"comma-separated stages to skip (default: {DEFAULT_SKIP}; '' runs all)")
    ap.add_argument("--plan", action="store_true", help="print the time estimate and exit")
    ap.add_argument("--figures-only", action="store_true", help="play nothing: redraw from what is already played")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test (few games, few simulations)")
    a = ap.parse_args(argv)
    if a.quick:
        a.games, a.h2h_games, a.probe_games = 8, 8, 4
        a.bvr_games, a.azbc_games, a.azbc_1v3_games = 4, 4, 4
        a.variants_games = 6
        a.sims, a.bc_sims, a.h2h_sims, a.probe_sims = 8, 8, 4, 4
        a.sims_list, a.scaling_uniform = "4,8,16", "4,16"
        a.out, a.paper_dir = a.out + "_quick", a.paper_dir + "_quick"
    if not Path(a.ppo).exists() and (Path(a.ppo).parent / "latest.pt").exists():
        a.ppo = str(Path(a.ppo).parent / "latest.pt")
    if a.device is None:
        import torch
        a.device = "cuda" if torch.cuda.is_available() else "cpu"
    return a


# ----------------------------------------------------------------- the plan
def build_plan(a):
    """Every match of the pipeline: (stage, result key, name, agent, opponent, games[, layout])."""
    nets = {"bc": a.bc, "ppo": a.ppo, "az2": a.az2, "az3": a.az3}
    have = {k: Path(v).exists() for k, v in nets.items()}
    M = nets[a.main]
    plan = [("main", "greedy", "greedy", "greedy", "greedy", a.games),
            ("main", "random", "random", "random", "greedy", a.games)]
    for tag, sims in (("bc", a.bc_sims), ("ppo", a.bc_sims), ("az2", a.sims), ("az3", a.sims)):
        if have[tag]:
            plan.append(("main", f"{tag}_net", f"{tag}_net", f"net:{nets[tag]}", "greedy", a.games))
            if not (tag == "ppo" and a.no_ppo_mcts):
                plan.append(("main", f"{tag}_mcts", f"{tag}_mcts{sims}", f"mcts:{nets[tag]}:{sims}", "greedy",
                             a.games))
    if have[a.main]:
        S = a.sims
        for key, flag in (("belief", ""), ("nobelief", ":nobelief"), ("eps0", ":eps=0"), ("eps0.5", ":eps=0.5"),
                          ("oracle", ":oracle")):
            plan.append(("ablation", key, f"{a.main}_mcts{S}{flag.replace(':', '_').replace('=', '')}",
                         f"mcts:{M}:{S}{flag}", "greedy", a.games))
        if a.h0 and Path(a.h0).exists():
            plan.append(("ablation", "h0", f"h0_mcts{S}", f"mcts:{a.h0}:{S}", "greedy", a.games))
        for s in [int(x) for x in a.sims_list.split(",") if x]:
            plan.append(("scaling", f"belief:{s}", f"{a.main}_mcts{s}", f"mcts:{M}:{s}", "greedy", a.games))
        for s in [int(x) for x in a.scaling_uniform.split(",") if x]:
            plan.append(("scaling", f"uniform:{s}", f"{a.main}_mcts{s}_nobelief", f"mcts:{M}:{s}:nobelief",
                         "greedy", a.games))
    H = a.h2h_sims
    if have[a.main]:
        # the opponent model against interacting opponents: copies of Raven itself, same network, same budget
        bel, uni = f"mcts:{M}:{H}", f"mcts:{M}:{H}:nobelief"
        plan.append(("belief_vs_raven", "belief_vs_uniform", f"bvr_{a.main}_{H}_belief_vs_3uniform", bel, uni,
                     a.bvr_games))
        plan.append(("belief_vs_raven", "uniform_vs_belief", f"bvr_{a.main}_{H}_uniform_vs_3belief", uni, bel,
                     a.bvr_games))
    if have[a.main] and have["bc"]:
        # is expert iteration needed beyond imitation + search? same budget, head to head
        az, bc = f"mcts:{M}:{H}", f"mcts:{a.bc}:{H}"
        plan.append(("az2_vs_bc", "2v2", f"azbc_{a.main}_vs_bc_{H}_2v2", az, bc, a.azbc_games, "2v2"))
        if a.azbc_1v3_games > 0:
            plan.append(("az2_vs_bc", "az_vs_3bc", f"azbc_{a.main}_vs_3bc_{H}", az, bc, a.azbc_1v3_games))
            plan.append(("az2_vs_bc", "bc_vs_3az", f"azbc_bc_vs_3{a.main}_{H}", bc, az, a.azbc_1v3_games))
    if have["az2"] and have["az3"]:
        plan.append(("gate", "h2h", f"gate_az3_vs_az2_{a.h2h_sims}", f"mcts:{a.az3}:{a.h2h_sims}",
                     f"mcts:{a.az2}:{a.h2h_sims}", a.h2h_games))
    return plan, have


def calibrate(a, M):
    """Time one game of the main network on this machine (single process)."""
    from experiments.matches import play_game
    sims = 32 if not a.quick else 4
    print(f"[plan] timing one game (mcts {sims} sims, 1 process) ...", flush=True)
    import torch
    torch.set_num_threads(1)
    r = play_game((0, f"mcts:{M}:{sims}", "greedy", a.seed, 400, a.device))
    per_sim = r["think_s"] / sims
    print(f"[plan] {r['think_s']:.2f} s per decision at {sims} sims, {r['decisions']} decisions per game", flush=True)
    return per_sim, max(10, r["decisions"])


def estimate(a, plan, out, with_probe=True):
    """Seconds for each match not yet played (parallel efficiency ~0.85)."""
    from experiments.agents import parse
    from experiments.common import read_jsonl
    M = {"az2": a.az2, "az3": a.az3}[a.main]
    if not Path(M).exists():
        return {}, 0
    per_sim, dec = calibrate(a, M)
    est, seen = {}, set()
    for stage, key, name, agent, opp, games, *lay in plan:
        if name in seen:
            continue
        seen.add(name)
        layout = lay[0] if lay else "1v3"
        done = len({r["g"] for r in read_jsonl(out / "games" / f"{name}.jsonl")
                    if r.get("agent") == agent and r.get("opponent") == opp and r.get("seed") == a.seed
                    and r.get("layout", "1v3") == layout and r["g"] < games})
        d = parse(agent)
        cost = (d.get("sims", 0) * per_sim) if d["kind"] == "mcts" else 0.02
        if parse(opp)["kind"] == "mcts":
            cost *= 4  # every seat searches
        sec = (games - done) * dec * (cost + 0.01) / (a.workers * 0.85)
        est[name] = (stage, sec)
    if with_probe:
        est["belief_probe"] = ("belief", a.probe_games * 2 * dec * (4 * a.probe_sims * per_sim + 0.05)
                               / (a.workers * 0.85))
    return est, sum(v for _, v in est.values())


def print_plan(est, total):
    from experiments.common import fmt_time
    by = {}
    for name, (stage, sec) in est.items():
        by.setdefault(stage, []).append((name, sec))
    print("\n[plan] estimated time (games already played are not counted):")
    for st in STAGES:
        if st in by:
            print(f"  {st:15s} {fmt_time(sum(s for _, s in by[st])):>8s}")
            for n, s in by[st]:
                print(f"     {n:38s} {fmt_time(s):>8s}")
    print(f"  {'TOTAL':15s} {fmt_time(total):>8s}   (rough: +-50%; the real ETA is printed during each match)\n")


# --------------------------------------------------------------- pipeline
def main(argv=None):
    a = parse_args(argv)
    sys.path.insert(0, str(Path.cwd()))
    from experiments import belief_probe, figures, humans, latex
    from experiments.common import binom_test, fmt_time, paired_bootstrap, read_json, write_json
    from experiments.matches import Runner, summarize

    out, pdir = Path(a.out), Path(a.paper_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig_dir, tab_dir = pdir / "figures", pdir
    plan, have = build_plan(a)
    skip = DEFAULT_SKIP if a.skip is None and not a.only else (a.skip or "").split(",")
    stages = [s for s in (a.only.split(",") if a.only else STAGES) if s not in skip]
    print(f"[paper] seed {a.seed} | {a.games} games per match | workers {a.workers} | device {a.device}")
    for k, v in (("bc", a.bc), ("ppo", a.ppo), ("az2", a.az2), ("az3", a.az3)):
        print(f"[paper] {k:4s} {v}  {'OK' if have[k] else 'MISSING (its rows are skipped)'}")

    if not a.figures_only:
        est, total = estimate(a, [p for p in plan if p[0] in stages], out, "belief" in stages)
        if "variants" in stages and not (out / "variants.json").exists():
            est["variants"] = ("variants", a.variants_games * 4 * 0.15)
            total += est["variants"][1]
        if est:
            print_plan(est, total)
        if a.plan:
            return
    write_json(out / "config.json", {**vars(a), "python": platform.python_version()})

    runner = Runner(out, a.workers, a.device, a.seed)
    R = read_json(out / "results.json", {}) or {}
    t_start = time.time()
    M = {"az2": a.az2, "az3": a.az3}[a.main]
    cfg = {"seed": a.seed, "games": a.games, "sims": a.sims, "bc_sims": a.bc_sims, "main_tag": a.main,
           "new_tag": "az3", "old_tag": "az2", "h2h_sims": a.h2h_sims, "probe_games": a.probe_games,
           "probe_sims": a.probe_sims, "train_eval_games": a.train_eval_games, "rel": pdir.name,
           "bvr_games": a.bvr_games, "azbc_games": a.azbc_games, "azbc_1v3_games": a.azbc_1v3_games}

    def match(p):
        stage, key, name, agent, opp, games, *lay = p
        layout = lay[0] if lay else "1v3"
        if a.figures_only:
            recs = runner.records(name, agent, opp, games, layout)
            s = summarize(recs)
            s.update({"name": name, "agent": agent, "opponent": opp})
            return s if recs else None
        return runner.match(name, agent, opp, games, layout)

    def per_game(p):
        _, _, name, agent, opp, games, *lay = p
        return runner.records(name, agent, opp, games, lay[0] if lay else "1v3")

    def paired_delta(p, q):
        """Win rate of p minus win rate of q on the same game indices (same boards and seats)."""
        x = {r["g"]: r["win"] for r in per_game(p)}
        y = {r["g"]: r["win"] for r in per_game(q)}
        common = sorted(set(x) & set(y))
        return paired_bootstrap([x[g] for g in common], [y[g] for g in common], seed=a.seed) if common else None

    def redraw():
        """Figures and tables from everything available so far."""
        files = []
        try:
            files += latex.write_all(R, cfg, tab_dir)
            files += latex.write_figures(R, cfg, tab_dir)
        except Exception as e:  # never lose the games because of a figure
            print(f"[paper] LaTeX tables: {type(e).__name__}: {e}")
        write_json(out / "results.json", R)
        return files

    def stage_header(s, i):
        print(f"\n==================== [{i}/{len(stages)}] {s} ====================", flush=True)

    try:
        for i, st in enumerate(stages, 1):
            stage_header(st, i)
            t = time.time()
            if st == "board":
                f = figures.fig_board(a.seed, fig_dir)
                print(f"  figure: {f}")
            elif st == "training":
                runs = []
                for item in a.train_runs.split(","):
                    if "=" in item:
                        lab, path = item.split("=", 1)
                        if Path(path).exists():
                            runs.append((lab, Path(path)))
                        else:
                            print(f"  {path} not found: {lab} left out of the training figure")
                f = figures.fig_training(runs, fig_dir, eval_games=a.train_eval_games)
                print(f"  figure: {f}")
            elif st == "variants":
                from experiments import variants
                vf = out / "variants.json"
                cached = read_json(vf)
                if cached and cached.get("games") == a.variants_games and cached.get("seed") == a.seed:
                    R["variants"] = cached["results"]
                elif a.figures_only:
                    print("  not played yet: skipped")
                    continue
                else:
                    R["variants"] = variants.run(a.variants_games, a.seed)
                    write_json(vf, {"games": a.variants_games, "seed": a.seed, "results": R["variants"]})
                redraw()
            elif st == "main":
                R["main"] = {}
                for p in [p for p in plan if p[0] == "main"]:
                    R["main"][p[1]] = match(p)
                    redraw()
                labels = {"greedy": "Greedy (reference)", "random": "Random", "ppo_net": "PPO net",
                          "ppo_mcts": f"PPO + MCTS {a.bc_sims}", "bc_net": "Imitation net", "bc_mcts": f"Imitation + MCTS {a.bc_sims}",
                          "az2_net": "az2 net", "az2_mcts": f"Raven az2 ({a.sims} sims)", "az3_net": "az3 net",
                          "az3_mcts": f"Raven az3 ({a.sims} sims)"}
                f = figures.fig_main([(labels[k], v) for k, v in R["main"].items() if v], fig_dir)
                print(f"  figure: {f}")
            elif st == "ablation":
                abl = [p for p in plan if p[0] == "ablation"]
                if not abl:
                    print("  main network missing: skipped")
                    continue
                res = {p[1]: match(p) for p in abl}
                base = {r["g"]: r["win"] for r in per_game(abl[0])}
                R["ablation"] = {}
                for p in abl:
                    other = {r["g"]: r["win"] for r in per_game(p)}
                    common = sorted(set(base) & set(other))
                    d = None if p[1] == "belief" or not common else paired_bootstrap(
                        [other[g] for g in common], [base[g] for g in common], seed=a.seed)
                    R["ablation"][p[1]] = (res[p[1]], d)
                redraw()
                labels = {"belief": r"Belief, $\varepsilon$ = 0.1 (default)", "nobelief": "Uniform determinisation",
                          "eps0": r"Belief, $\varepsilon$ = 0", "eps0.5": r"Belief, $\varepsilon$ = 0.5", "oracle": "Oracle targets",
                          "h0": "No trail planes (h=0)"}
                f = figures.fig_ablation([(labels[k], r, d) for k, (r, d) in R["ablation"].items()], fig_dir)
                print(f"  figure: {f}")
            elif st == "scaling":
                sc = [p for p in plan if p[0] == "scaling"]
                if not sc:
                    print("  main network missing: skipped")
                    continue
                curves = {"learned belief": [], "uniform determinisation": []}
                for p in sc:
                    r = match(p)
                    if r:
                        r["sims"] = int(p[1].split(":")[1])
                        curves["learned belief" if p[1].startswith("belief") else "uniform determinisation"].append(r)
                    R["scaling"] = curves
                    redraw()
                f = figures.fig_scaling(curves, fig_dir)
                print(f"  figure: {f}")
            elif st == "gate":
                gp = [p for p in plan if p[0] == "gate"]
                if not gp:
                    print("  az2 or az3 missing: skipped")
                    continue
                h2h = match(gp[0])
                mn = R.get("main") or {}
                ng, og = mn.get("az3_mcts"), mn.get("az2_mcts")
                g = {"h2h": h2h, "new_vs_greedy": ng, "old_vs_greedy": og}
                if h2h and ng and og:
                    x, y, z = h2h["win_rate"], ng["win_rate"], og["win_rate"]
                    if x >= 0.30 and y >= z - 0.03:
                        g["verdict"], g["verdict_short"] = "USA AZ3", "az3 replaces az2."
                    elif x < 0.25 or y < z - 0.05:
                        g["verdict"], g["verdict_short"] = "TIENI AZ2", "az2 is kept."
                    else:
                        g["verdict"], g["verdict_short"] = "PAREGGIO", ("within the noise of the game; az2 is kept "
                                                                        "unless az3 finishes in fewer turns.")
                    print(f"  verdict: {g['verdict']}  (h2h {x:.1%}, az3 vs greedy {y:.1%}, az2 vs greedy {z:.1%},"
                          f" turns az3 {ng['turns']:.1f} / az2 {og['turns']:.1f})")
                R["gate"] = g
                redraw()
                f = figures.fig_gate(g, fig_dir)
                print(f"  figure: {f}")
            elif st == "belief":
                if not have[a.main]:
                    print("  main network missing: skipped")
                    continue
                settings = {"greedy": "greedy", "raven": f"mcts:{M}:{a.probe_sims}"}
                R["belief"] = {}
                for key, players in settings.items():
                    name = f"belief_{key}"
                    if a.figures_only:
                        R["belief"][key] = belief_probe.summarize(
                            belief_probe.load(out, name, players, M, a.seed, a.probe_games))
                    else:
                        R["belief"][key] = belief_probe.run(runner, name, players, M, a.probe_games)
                    o = R["belief"][key].get("overall")
                    if o:
                        print(f"     {name}: top-1 head {o['net_top1']:.1%} | rule {o['rule_top1']:.1%} | "
                              f"uniform {o['uniform_top1']:.1%}")
                redraw()
                f = figures.fig_belief_curve({"Opponents: greedy": R["belief"].get("greedy"),
                                              f"Opponents: Raven ({a.probe_sims} sims)": R["belief"].get("raven")},
                                             fig_dir)
                print(f"  figure: {f}")
                ex = belief_probe.pick_example(belief_probe.load(out, "belief_raven", settings["raven"], M, a.seed,
                                                                 a.probe_games))
                if ex:
                    write_json(out / "qualitative_example.json", {k: v for k, v in ex.items() if k != "actions"})
                    f = figures.fig_qualitative(ex, M, fig_dir)
                    print(f"  figure: {f}  (game {ex['g']}, seed {ex['seed'] + ex['g']})")
            elif st == "belief_vs_raven":
                bp = [p for p in plan if p[0] == "belief_vs_raven"]
                if not bp:
                    print("  main network missing: skipped")
                    continue
                res = {p[1]: match(p) for p in bp}
                d = paired_delta(bp[0], bp[1])
                out_r = {**res, "delta": d, "sims": a.h2h_sims, "net": a.main}
                for k, r in res.items():
                    if r and r.get("games"):
                        out_r[f"p_{k}"] = binom_test(r["wins"], r["games"], 0.25)
                R["belief_vs_raven"] = out_r
                redraw()
                bu, ub = res.get("belief_vs_uniform"), res.get("uniform_vs_belief")
                if bu and ub and bu.get("games") and ub.get("games"):
                    print(f"  1 belief vs 3 uniform: {bu['win_rate']:.1%} (parity 25%, p={out_r['p_belief_vs_uniform']:.3f})"
                          f" | 1 uniform vs 3 belief: {ub['win_rate']:.1%} (p={out_r['p_uniform_vs_belief']:.3f})")
                    if d:
                        print(f"  difference (belief seat - uniform seat): {100 * d[0]:+.1f} pts "
                              f"[{100 * d[1]:+.1f}, {100 * d[2]:+.1f}]")
            elif st == "az2_vs_bc":
                zp = [p for p in plan if p[0] == "az2_vs_bc"]
                if not zp:
                    print(f"  {a.main} or the imitation network missing: skipped")
                    continue
                res = {p[1]: match(p) for p in zp}
                out_r = {**res, "sims": a.h2h_sims, "net": a.main}
                t2 = res.get("2v2")
                if t2 and t2.get("games") and t2.get("decided"):
                    out_r["p_2v2"] = binom_test(t2["wins"], t2["decided"], 0.5)
                    print(f"  2v2: {a.main} side {t2['win_rate']:.1%}, imitation side {t2['opp_win_rate']:.1%}; "
                          f"{a.main} share of decided games {t2['share']:.1%} "
                          f"[{t2['share_ci_low']:.1%}, {t2['share_ci_high']:.1%}] (parity 50%, p={out_r['p_2v2']:.3f})")
                one = [p for p in zp if p[1] in ("az_vs_3bc", "bc_vs_3az")]
                if len(one) == 2:
                    out_r["delta_1v3"] = paired_delta(one[0], one[1])
                    for k in ("az_vs_3bc", "bc_vs_3az"):
                        r = res.get(k)
                        if r and r.get("games"):
                            out_r[f"p_{k}"] = binom_test(r["wins"], r["games"], 0.25)
                R["az2_vs_bc"] = out_r
                redraw()
            elif st == "humans":
                R["humans"] = humans.summarize(Path(a.games_dir))
                h = R["humans"]
                print(f"  {h['games']} games with humans found in {a.games_dir}/" +
                      (f": Raven won {h['raven_wins']}, expected {h['raven_expected']:.1f} at parity" if h["games"] else ""))
                for c in h.get("configs", []):
                    print(f"     {c['label'].replace(chr(92) + 'RAVEN{}', 'Raven'):34s} {c['games']:3d} games  "
                          f"Raven {c['raven_rate']:.0%} (parity {c['raven_parity']:.0%})  "
                          f"humans {c['human_rate']:.0%} (parity {c['human_parity']:.0%})")
                redraw()
            print(f"  [{st}] done in {fmt_time(time.time() - t)}", flush=True)
    except KeyboardInterrupt:
        print("\n[paper] interrupted. Games played so far are saved: run the same command again to continue.")
        runner.close(terminate=True)
        redraw()
        return
    runner.close()
    files = redraw()
    print(f"\n[paper] finished in {fmt_time(time.time() - t_start)}")
    print(f"[paper] figures: {fig_dir}/   tables and macros: {tab_dir}/ ({', '.join(files)})")
    print(f"[paper] all numbers: {out / 'results.json'}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
