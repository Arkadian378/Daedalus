"""How well does the opponent model read the opponents? (Figure: belief vs. moves observed.)

Games are played by four identical players (greedy, or RAVEN with a short
search). At the start of every turn, every seat's belief head is asked about
every opponent's *current* target, and the answer is scored against the truth
as a function of how many moves that opponent has made since its last
collection. Two baselines see exactly the same public information:

* uniform: every treasure that is still possible is equally likely;
* "moved closer": rank the possible treasures by how much the opponent's pawn
  got closer to them over its remembered moves (the same trail the network
  sees), ties broken by current distance.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from .common import fmt_time, read_jsonl

KMAX = 6  # moves-observed bins: 0..KMAX-1 and ">= KMAX"


def _expected_topk(better: int, ties: int, k: int) -> float:
    """P(true item in the top k) when ``better`` items score strictly higher and
    ``ties`` others score the same (random tie-break)."""
    return float(np.clip((k - better) / (ties + 1), 0.0, 1.0))


def _rule_rank(state, q: int, cand: list[int], history: int):
    """Scores (progress, -current distance) of every candidate treasure for opponent q."""
    pos = tuple(int(x) for x in state.pos[q])
    start = None
    for k in range(history - 1, -1, -1):  # oldest remembered move first
        r, c = (int(x) for x in state.trail[k, q])
        if r >= 0:
            start = (r, c)
            break
    loc = {int(state.treasure[r, c]): (r, c) for r in range(7) for c in range(7) if state.treasure[r, c] >= 0}
    scores = {}
    for t in cand:
        if t not in loc:  # on the spare tile: unreachable this turn
            scores[t] = (-99.0, -99.0)
            continue
        d_now = abs(pos[0] - loc[t][0]) + abs(pos[1] - loc[t][1])
        prog = 0.0 if start is None else abs(start[0] - loc[t][0]) + abs(start[1] - loc[t][1]) - d_now
        scores[t] = (prog, -float(d_now))
    return scores


def play_probe_game(job):
    import torch
    from labyrinth.env import LabyrinthEnv
    from labyrinth.observation import encode
    from .agents import load_net, make_agent
    from train.model import obs_config_from_args
    g, players, net_path, seed0, max_turns, device = job
    t0 = time.perf_counter()
    net, args = load_net(net_path, device)
    dev = next(net.parameters()).device
    cfg = obs_config_from_args(args)
    hist = max(1, cfg.history)
    env = LabyrinthEnv(obs_config=cfg, max_turns=max_turns)
    env.reset(seed=seed0 + g)
    agents = [make_agent(players, seed0 + g * 4 + p, device, max_turns) for p in range(4)]
    n = 4
    since = [0] * n
    snaps, actions = [], []  # (step, state info for every observer)
    while True:
        s = env.state
        if s.phase == 0:
            collected = set(s.collected_treasures())
            for o in range(n):
                own = s.target(o)
                cand = [t for t in range(24) if t not in collected and t != own]
                for i in range(1, n):
                    q = (o + i) % n
                    tt = s.target(q)
                    if not 0 <= tt < 24 or tt not in cand:
                        continue
                    sc = _rule_rank(s, q, cand, hist)
                    me = sc[tt]
                    better = sum(1 for t in cand if sc[t] > me)
                    ties = sum(1 for t in cand if t != tt and sc[t] == me)
                    snaps.append({"step": len(actions), "turn": int(s.turn), "o": o, "i": i, "q": q, "t": tt,
                                  "k": since[q], "nc": len(cand),
                                  "rule1": _expected_topk(better, ties, 1), "rule3": _expected_topk(better, ties, 3),
                                  "obs": encode(s, o, cfg, max_turns)})
        p = env.current_player
        a = agents[p].act(env.observe(p), env.state, p)
        before = int(env.state.found[p])
        phase = env.state.phase
        actions.append(int(a))
        _, _, term, trunc, _ = env.step(a)
        if phase == 1:
            since[p] = 0 if env.state.found[p] > before else since[p] + 1
        if term or trunc:
            break
    rows = []
    with torch.no_grad():
        for b in range(0, len(snaps), 256):
            chunk = snaps[b:b + 256]
            t = lambda k, dt: torch.as_tensor(np.stack([x["obs"][k] for x in chunk]), dtype=dt, device=dev)
            _, _, bl = net.forward_full(t("planes", torch.float32), t("vector", torch.float32),
                                        t("action_mask", torch.bool))
            P = torch.softmax(bl.float(), -1).cpu().numpy()
            for x, pr in zip(chunk, P):
                pb = pr[x["i"] - 1]
                pt = float(pb[x["t"]])
                rank = int((pb > pt).sum())
                rows.append([x["step"], x["turn"], x["o"], x["q"], x["t"], x["k"], x["nc"], pt, rank,
                             x["rule1"], x["rule3"]])
    return {"g": g, "players": players, "net": net_path, "seed": seed0, "actions": actions,
            "winner": int(env.state.winner), "rows": rows, "wall_s": time.perf_counter() - t0}


COLS = ["step", "turn", "o", "q", "t", "k", "nc", "p_true", "rank", "rule1", "rule3"]


def run(runner, name: str, players: str, net_path: str, games: int) -> dict:
    path = runner.out / "games" / f"{name}.jsonl"
    done = {r["g"] for r in read_jsonl(path)
            if r.get("players") == players and r.get("net") == net_path and r.get("seed") == runner.seed}
    todo = [g for g in range(games) if g not in done]
    if todo:
        print(f"  -> {name}: belief of {net_path} on games of 4x {players} ({len(todo)} games)", flush=True)
        jobs = [(g, players, net_path, runner.seed, runner.max_turns, runner.device) for g in todo]
        t0, k = time.time(), 0
        with open(path, "a", encoding="utf-8") as f:
            for r in runner.pool.imap_unordered(play_probe_game, jobs):
                f.write(json.dumps(r) + "\n")
                f.flush()
                k += 1
                el = time.time() - t0
                sys.stdout.write(f"\r     {k}/{len(todo)} games  {fmt_time(el)} elapsed, "
                                 f"~{fmt_time(el / k * (len(todo) - k))} left   ")
                sys.stdout.flush()
        print(flush=True)
    return summarize(load(runner.out, name, players, net_path, runner.seed, games))


def load(out: Path, name, players, net_path, seed, games) -> list[dict]:
    recs = {r["g"]: r for r in read_jsonl(Path(out) / "games" / f"{name}.jsonl")
            if r.get("players") == players and r.get("net") == net_path and r.get("seed") == seed and r["g"] < games}
    return [recs[g] for g in sorted(recs)]


def summarize(recs: list[dict]) -> dict:
    rows = np.array([row for r in recs for row in r["rows"]], float).reshape(-1, len(COLS))
    c = {k: i for i, k in enumerate(COLS)}
    out = {"games": len(recs), "queries": int(len(rows)), "bins": []}
    if not len(rows):
        return out
    kb = np.minimum(rows[:, c["k"]], KMAX)
    for k in range(KMAX + 1):
        m = kb == k
        if not m.any():
            continue
        r = rows[m]
        nc = r[:, c["nc"]]
        net1 = (r[:, c["rank"]] < 1).astype(float)
        net3 = (r[:, c["rank"]] < 3).astype(float)
        out["bins"].append({
            "k": k, "label": f"$\\geq${KMAX}" if k == KMAX else str(k), "n": int(m.sum()),
            "net_top1": float(net1.mean()), "net_top3": float(net3.mean()),
            "net_top1_se": float(net1.std() / np.sqrt(len(net1))), "net_top3_se": float(net3.std() / np.sqrt(len(net3))),
            "net_nll": float(-np.log(np.maximum(r[:, c["p_true"]], 1e-9)).mean()),
            "rule_top1": float(r[:, c["rule1"]].mean()), "rule_top3": float(r[:, c["rule3"]].mean()),
            "rule_top1_se": float(r[:, c["rule1"]].std() / np.sqrt(len(r))),
            "rule_top3_se": float(r[:, c["rule3"]].std() / np.sqrt(len(r))),
            "uniform_top1": float((1 / nc).mean()), "uniform_top3": float((np.minimum(3, nc) / nc).mean()),
            "uniform_nll": float(np.log(nc).mean())})
    allnet = (rows[:, c["rank"]] < 1).astype(float)
    out["overall"] = {"net_top1": float(allnet.mean()), "net_top3": float((rows[:, c["rank"]] < 3).mean()),
                      "rule_top1": float(rows[:, c["rule1"]].mean()), "rule_top3": float(rows[:, c["rule3"]].mean()),
                      "uniform_top1": float((1 / rows[:, c["nc"]]).mean()),
                      "net_nll": float(-np.log(np.maximum(rows[:, c["p_true"]], 1e-9)).mean()),
                      "uniform_nll": float(np.log(rows[:, c["nc"]]).mean())}
    return out


def pick_example(recs: list[dict]):
    """Most telling moment for the qualitative figure: the same observer looks at the
    same opponent (same target) before and after two of its moves; the belief in the
    true target rises the most and ends as the top guess."""
    best, c = None, {k: i for i, k in enumerate(COLS)}
    for r in recs:
        by = {}
        for row in r["rows"]:
            by.setdefault((int(row[c["o"]]), int(row[c["q"]]), int(row[c["t"]])), []).append(row)
        for (o, q, t), rows in by.items():
            ks = {int(x[c["k"]]): x for x in rows}
            for k0, a in ks.items():
                b = ks.get(k0 + 2)
                if b is None or b[c["rank"]] != 0 or b[c["turn"]] <= a[c["turn"]]:
                    continue
                gain = b[c["p_true"]] - a[c["p_true"]]
                score = gain + 0.1 * (k0 == 0)
                if best is None or score > best[0]:
                    best = (score, {"g": r["g"], "seed": r["seed"], "actions": r["actions"], "o": o, "q": q, "t": t,
                                    "step_before": int(a[c["step"]]), "step_after": int(b[c["step"]]),
                                    "p_before": float(a[c["p_true"]]), "p_after": float(b[c["p_true"]])})
    return None if best is None else best[1]
