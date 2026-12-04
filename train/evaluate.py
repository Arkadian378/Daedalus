"""Head-to-head evaluation: one agent (rotating seat) vs. three opponents.

Agent specs:
    greedy | random | net:PATH | mcts:PATH[:SIMS[:nobelief][:gumbel]]

    ``nobelief`` makes the search sample opponents' targets uniformly even if
    the network has a trained opponent model (ablation).

    python -m train.evaluate --agent mcts:runs/bc/final.pt:200 --opponent greedy --games 100
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import signal
import time

import numpy as np
import torch

from labyrinth.agents import GreedyAgent, RandomAgent
from labyrinth.env import LabyrinthEnv
from labyrinth.observation import ObservationConfig

_NETS = {}


def _load(path, device):
    """Load on ``device``, falling back to the CPU if the GPU cannot be opened."""
    from train.model import load_checkpoint
    try:
        return load_checkpoint(path, device)
    except Exception:
        if device == "cpu":
            raise
        return load_checkpoint(path, "cpu")


def _ignore_sigint():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process


def make_agent(spec: str, seed: int, device: str = "cpu"):
    kind, *rest = spec.split(":")
    if kind == "greedy":
        return GreedyAgent(seed)
    if kind == "random":
        return RandomAgent(seed)
    from train.mcts import MCTSAgent, NetAgent
    from train.model import load_checkpoint, obs_config_from_args
    path = rest[0]
    if path not in _NETS:
        _NETS[path] = _load(path, device)
    net, args = _NETS[path]
    device = next(net.parameters()).device
    cfg = obs_config_from_args(args)
    if kind == "net":
        return NetAgent(net, seed=seed, obs_config=cfg, device=device)
    if kind == "mcts":
        sims = int(rest[1]) if len(rest) > 1 else 200
        return MCTSAgent(net, sims=sims, obs_config=cfg, seed=seed, belief="nobelief" not in rest[2:], device=device,
                         root="gumbel" if "gumbel" in rest[2:] else "puct")
    raise ValueError(f"unknown agent spec {spec!r}")


def obs_config_for(spec: str, device: str = "cpu") -> ObservationConfig:
    kind, *rest = spec.split(":")
    if kind in ("net", "mcts"):
        from train.model import load_checkpoint, obs_config_from_args
        if rest[0] not in _NETS:
            _NETS[rest[0]] = _load(rest[0], device)
        return obs_config_from_args(_NETS[rest[0]][1])
    return ObservationConfig()


_VERSION = [None]


def play(job):
    torch.set_num_threads(1)
    g, agent_spec, opp_spec, seed0, max_turns, device, *ver = job
    if ver and ver[0] != _VERSION[0]:  # same checkpoint path, new weights: drop cached nets
        _NETS.clear()
        _VERSION[0] = ver[0]
    cfg = obs_config_for(agent_spec, device)
    env = LabyrinthEnv(obs_config=cfg, max_turns=max_turns)
    seat = g % 4
    agents = [make_agent(agent_spec if p == seat else opp_spec, seed0 + g * 4 + p, device) for p in range(4)]
    obs, _ = env.reset(seed=seed0 + g)
    think = []
    while True:
        p = env.current_player
        t = time.perf_counter()
        a = agents[p].act(env.observe(p), env.state, p)
        if p == seat:
            think.append(time.perf_counter() - t)
        obs, r, term, trunc, _ = env.step(a)
        if term or trunc:
            s = env.state
            return {"seat": seat, "win": int(s.winner == seat), "cards": s.found[seat] / len(s.decks[seat]),
                    "turns": s.turn, "truncated": bool(trunc), "think_s": float(np.mean(think))}


def run(agent, opponent, games=48, workers=None, seed=123_000, max_turns=400, device="cpu", pool=None, version=None):
    """``device``: where the workers run the networks ("cuda" puts every worker's
    copy on the GPU; the game logic stays on the CPU).
    ``pool``: reuse an existing process pool (training passes its self-play pool, so no
    new processes have to open extra GPU contexts). ``version`` invalidates the
    workers' cached networks when the file at the same path has changed."""
    jobs = [(g, agent, opponent, seed, max_turns, device, version) for g in range(games)]
    if pool is not None:
        res = pool.map(play, jobs)
    else:
        with mp.get_context("spawn").Pool(workers or mp.cpu_count(), initializer=_ignore_sigint) as p:
            res = p.map(play, jobs)
    w = np.array([r["win"] for r in res], float)
    ci = 1.96 * np.sqrt(w.mean() * (1 - w.mean()) / len(w))
    return {
        "agent": agent, "opponent": opponent, "games": games,
        "win_rate": float(w.mean()), "ci95": float(ci),
        "win_rate_by_seat": [float(np.mean([r["win"] for r in res if r["seat"] == s])) for s in range(4)],
        "cards_frac": float(np.mean([r["cards"] for r in res])),
        "turns": float(np.mean([r["turns"] for r in res])),
        "think_s_per_decision": float(np.mean([r["think_s"] for r in res])),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--opponent", default="greedy")
    ap.add_argument("--games", type=int, default=48)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=123_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    print(json.dumps(run(a.agent, a.opponent, a.games, a.workers, a.seed, device=a.device), indent=2))
