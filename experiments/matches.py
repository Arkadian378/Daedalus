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


def play_game(job):
    """One game: ``agent`` in seat g % 4, ``opponent`` in the other seats."""
    from labyrinth.env import LabyrinthEnv
    from .agents import make_agent, obs_config_for
    g, agent_spec, opp_spec, seed0, max_turns, device = job
    t_start = time.perf_counter()
    cfg = obs_config_for(agent_spec, device)
    env = LabyrinthEnv(obs_config=cfg, max_turns=max_turns)
    seat = g % 4
    agents = [make_agent(agent_spec if p == seat else opp_spec, seed0 + g * 4 + p, device, max_turns)
              for p in range(4)]
    env.reset(seed=seed0 + g)
    think, decisions = [], 0
    while True:
        p = env.current_player
        t = time.perf_counter()
        a = agents[p].act(env.observe(p), env.state, p)
        if p == seat:
            think.append(time.perf_counter() - t)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            s = env.state
            return {"g": g, "agent": agent_spec, "opponent": opp_spec, "seed": seed0, "seat": seat,
                    "win": int(s.winner == seat), "winner": int(s.winner),
                    "cards": float(s.found[seat] / len(s.decks[seat])),
                    "opp_cards": float(np.mean([s.found[q] / len(s.decks[q]) for q in range(4) if q != seat])),
                    "turns": int(s.turn), "truncated": bool(trunc),
                    "think_s": float(np.mean(think)) if think else 0.0, "decisions": len(think),
                    "wall_s": time.perf_counter() - t_start}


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
            "wall_s_per_game": float(np.mean([r.get("wall_s", 0.0) for r in recs]))}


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

    def records(self, name: str, agent: str, opponent: str, games: int) -> list[dict]:
        recs = {r["g"]: r for r in read_jsonl(self.out / "games" / f"{name}.jsonl")
                if r.get("agent") == agent and r.get("opponent") == opponent and r.get("seed") == self.seed
                and r["g"] < games}
        return [recs[g] for g in sorted(recs)]

    def match(self, name: str, agent: str, opponent: str = "greedy", games: int = 200) -> dict:
        done = {r["g"] for r in self.records(name, agent, opponent, games)}
        todo = [g for g in range(games) if g not in done]
        path = self.out / "games" / f"{name}.jsonl"
        if todo:
            print(f"  -> {name}: {agent}  vs  3x {opponent}   ({len(todo)} games to play"
                  f"{f', {len(done)} already done' if done else ''})", flush=True)
            jobs = [(g, agent, opponent, self.seed, self.max_turns, self.device) for g in todo]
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
        recs = self.records(name, agent, opponent, games)
        s = summarize(recs)
        s.update({"name": name, "agent": agent, "opponent": opponent, "seed": self.seed})
        print(f"     {name}: win {s['win_rate']:.1%} [{s['ci_low']:.1%}, {s['ci_high']:.1%}]  "
              f"cards {s['cards_frac']:.1%}  turns {s['turns']:.0f}  ({s['games']} games)", flush=True)
        return s
