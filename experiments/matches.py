"""Matches with per-game records, resumable at game granularity.

Each match writes one JSON line per game in ``<out>/games/<name>.jsonl``. If the
pipeline is interrupted, the games already played are kept and only the
missing ones are played again. Every agent faces the same boards: game ``g``
uses board seed ``seed + g`` and the agent sits in seat ``g % 4``.
"""
from __future__ import annotations

import multiprocessing as mp
import signal
import sys
import time
from pathlib import Path

import numpy as np

from .common import fmt_time, read_jsonl, wilson


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    import torch
    torch.set_num_threads(1)


def seats_for(g: int, layout: str = "1v3") -> tuple[int, list[int]]:
    """(board index, seats of ``agent``) for game g.

    * ``1v3``: board g, the agent in seat g % 4 (the opponent in the other three).
    * ``2v2``: the two specs alternate around the table (A B A B). Every board is
      played twice with the seats swapped: game 2k uses board k with the agent in
      seats 0 and 2, game 2k+1 the same board with the agent in seats 1 and 3.
    """
    if layout == "2v2":
        return g // 2, [g % 2, g % 2 + 2]
    return g, [g % 4]


def play_game(job):
    """One game: ``agent`` in its seats (see :func:`seats_for`), ``opponent`` in the others."""
    from labyrinth.env import LabyrinthEnv
    from .agents import make_agent, obs_config_for
    g, agent_spec, opp_spec, seed0, max_turns, device = job[:6]
    layout = job[6] if len(job) > 6 else "1v3"
    t_start = time.perf_counter()
    cfg = obs_config_for(agent_spec, device)
    env = LabyrinthEnv(obs_config=cfg, max_turns=max_turns)
    board, seats = seats_for(g, layout)
    agents = [make_agent(agent_spec if p in seats else opp_spec, seed0 + g * 4 + p, device, max_turns)
              for p in range(4)]
    env.reset(seed=seed0 + board)
    think, decisions = [], 0
    while True:
        p = env.current_player
        t = time.perf_counter()
        a = agents[p].act(env.observe(p), env.state, p)
        if p in seats:
            think.append(time.perf_counter() - t)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            s = env.state
            frac = [s.found[q] / len(s.decks[q]) for q in range(4)]
            r = {"g": g, "agent": agent_spec, "opponent": opp_spec, "seed": seed0, "seat": seats[0],
                 "win": int(s.winner in seats), "winner": int(s.winner),
                 "cards": float(np.mean([frac[q] for q in seats])),
                 "opp_cards": float(np.mean([frac[q] for q in range(4) if q not in seats])),
                 "turns": int(s.turn), "truncated": bool(trunc),
                 "think_s": float(np.mean(think)) if think else 0.0, "decisions": len(think),
                 "wall_s": time.perf_counter() - t_start}
            if layout != "1v3":
                r.update({"layout": layout, "seats": seats, "board": board,
                          "opp_win": int(s.winner >= 0 and s.winner not in seats)})
            return r


def summarize(recs: list[dict]) -> dict:
    if not recs:
        return {"games": 0}
    w = np.array([r["win"] for r in recs], float)
    lo, hi = wilson(w.sum(), len(w))
    by_seat = [[r["win"] for r in recs if r["seat"] == s] for s in range(4)]
    return {"games": len(recs), "wins": int(w.sum()), "win_rate": float(w.mean()), "ci_low": lo, "ci_high": hi,
            "win_rate_by_seat": [float(np.mean(x)) if x else float("nan") for x in by_seat],
            "cards_frac": float(np.mean([r["cards"] for r in recs])),
            "opp_cards_frac": float(np.mean([r["opp_cards"] for r in recs])),
            "turns": float(np.mean([r["turns"] for r in recs])),
            "truncated": int(sum(r["truncated"] for r in recs)),
            "think_s_per_decision": float(np.mean([r["think_s"] for r in recs])),
            "wall_s_per_game": float(np.mean([r.get("wall_s", 0.0) for r in recs])),
            **_two_sides(recs)}


def _two_sides(recs: list[dict]) -> dict:
    """2v2 only: the other side's wins and the agent's share of the decided games."""
    if not recs or recs[0].get("layout") != "2v2":
        return {}
    w = sum(r["win"] for r in recs)
    o = sum(r.get("opp_win", 0) for r in recs)
    lo, hi = wilson(o, len(recs))
    dec = w + o
    slo, shi = wilson(w, dec) if dec else (float("nan"), float("nan"))
    return {"layout": "2v2", "opp_wins": int(o), "opp_win_rate": o / len(recs), "opp_ci_low": lo, "opp_ci_high": hi,
            "decided": int(dec), "share": w / dec if dec else float("nan"), "share_ci_low": slo, "share_ci_high": shi}


class Runner:
    def __init__(self, out: Path, workers: int, device: str, seed: int, max_turns: int = 400):
        self.out, self.workers, self.device, self.seed, self.max_turns = Path(out), workers, device, seed, max_turns
        (self.out / "games").mkdir(parents=True, exist_ok=True)
        self._pool = None
        self.sec_per_unit = None  # measured wall seconds per (game x relative cost), for the ETA

    @property
    def pool(self):
        if self._pool is None:
            self._pool = mp.get_context("spawn").Pool(self.workers, initializer=_worker_init)
        return self._pool

    def close(self, terminate=False):
        if self._pool is not None:
            (self._pool.terminate if terminate else self._pool.close)()
            self._pool.join()
            self._pool = None

    def records(self, name: str, agent: str, opponent: str, games: int, layout: str = "1v3") -> list[dict]:
        recs = {r["g"]: r for r in read_jsonl(self.out / "games" / f"{name}.jsonl")
                if r.get("agent") == agent and r.get("opponent") == opponent and r.get("seed") == self.seed
                and r.get("layout", "1v3") == layout and r["g"] < games}
        return [recs[g] for g in sorted(recs)]

    def match(self, name: str, agent: str, opponent: str = "greedy", games: int = 200, layout: str = "1v3") -> dict:
        done = {r["g"] for r in self.records(name, agent, opponent, games, layout)}
        todo = [g for g in range(games) if g not in done]
        path = self.out / "games" / f"{name}.jsonl"
        if todo:
            vs = "2x {}  vs  2x ".format(agent) if layout == "2v2" else f"{agent}  vs  3x "
            print(f"  -> {name}: {vs}{opponent}   ({len(todo)} games to play"
                  f"{f', {len(done)} already done' if done else ''})", flush=True)
            jobs = [(g, agent, opponent, self.seed, self.max_turns, self.device, layout) for g in todo]
            t0, n = time.time(), 0
            with open(path, "a", encoding="utf-8") as f:
                import json
                for r in self.pool.imap_unordered(play_game, jobs):
                    f.write(json.dumps(r) + "\n")
                    f.flush()
                    n += 1
                    el = time.time() - t0
                    eta = el / n * (len(todo) - n)
                    sys.stdout.write(f"\r     {n}/{len(todo)} games  {fmt_time(el)} elapsed, ~{fmt_time(eta)} left   ")
                    sys.stdout.flush()
            print(flush=True)
        recs = self.records(name, agent, opponent, games, layout)
        s = summarize(recs)
        s.update({"name": name, "agent": agent, "opponent": opponent, "seed": self.seed})
        if not recs:
            return s
        extra = (f"  | other side {s['opp_win_rate']:.1%}, share of decided games {s['share']:.1%}"
                 if layout == "2v2" else "")
        print(f"     {name}: win {s['win_rate']:.1%} [{s['ci_low']:.1%}, {s['ci_high']:.1%}]  "
              f"cards {s['cards_frac']:.1%}  turns {s['turns']:.0f}  ({s['games']} games){extra}", flush=True)
        return s
