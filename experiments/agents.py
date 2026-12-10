"""Agent specs used by the paper pipeline (a superset of train.evaluate's).

    greedy | random | net:PATH | mcts:PATH:SIMS[:FLAG...]
    defgreedy[:lam=X][:oracle]            defensive greedy (experiments/baselines.py)
    ismcts:SIMS[:rollout=D][:oracle][:uniform]   the same IS-MCTS without any network
                                          (uniform = uniform prior also over the moves)

Flags of ``mcts`` (any order):
    nobelief   uniform determinisation (opponent model off)
    eps=X      uniform mixing of the belief used by the search (default 0.1)
    oracle     the search knows every opponent's *current* target (upper bound;
               future cards stay hidden)
    gumbel     Gumbel root instead of PUCT
    joint      exact joint sampling of the opponents' targets instead of the
               sequential draw of Algorithm 1 (ablation)
"""
from __future__ import annotations

import os

import numpy as np

_NETS: dict = {}


def load_net(path: str, device: str = "cpu"):
    """Cached load; reloads if the file changed on disk. Falls back to the CPU
    if this process cannot open the GPU."""
    from train.model import load_checkpoint
    key = (path, os.path.getmtime(path), device)
    if key not in _NETS:
        for k in [k for k in _NETS if k[0] == path]:
            del _NETS[k]
        try:
            _NETS[key] = load_checkpoint(path, device)
        except Exception:
            if device == "cpu":
                raise
            _NETS[key] = load_checkpoint(path, "cpu")
    return _NETS[key]


def obs_config_for(spec: str, device: str = "cpu"):
    from labyrinth.observation import ObservationConfig
    from train.model import obs_config_from_args
    d = parse(spec)
    if d["kind"] in ("net", "mcts"):
        return obs_config_from_args(load_net(d["path"], device)[1])
    return ObservationConfig()


def _oracle_mcts_class():
    from train.mcts import MCTS

    class OracleMCTS(MCTS):
        """Search that samples opponents' current targets from the truth."""

        def opponent_beliefs(self, s, player):
            n, out = s.num_players, {}
            for i in range(1, n):
                p = (player + i) % n
                t = s.target(p)
                if 0 <= t < 24:
                    v = np.zeros(24)
                    v[t] = 1.0
                    out[p] = v
            return out

    return OracleMCTS


def parse(spec: str) -> dict:
    kind, *rest = spec.split(":")
    d = {"kind": kind}
    if kind in ("net", "mcts"):
        # a Windows path like C:\runs\x.pt contains ':'; glue a drive letter back
        if len(rest) > 1 and len(rest[0]) == 1 and rest[1][:1] in ("\\", "/"):
            rest = [rest[0] + ":" + rest[1]] + rest[2:]
        d["path"] = rest[0]
        if kind == "mcts":
            d["sims"] = int(rest[1]) if len(rest) > 1 else 128
            flags = rest[2:]
            d["belief"] = "nobelief" not in flags
            d["oracle"] = "oracle" in flags
            d["root"] = "gumbel" if "gumbel" in flags else "puct"
            d["eps"] = 0.1
            d["joint"] = "joint" in flags
            for f in flags:
                if f.startswith("eps="):
                    d["eps"] = float(f[4:])
    elif kind == "ismcts":
        d["sims"] = int(rest[0]) if rest else 128
        d["oracle"] = "oracle" in rest[1:]
        d["hprior"] = "uniform" not in rest[1:]
        d["rollout"] = 0
        for f in rest[1:]:
            if f.startswith("rollout="):
                d["rollout"] = int(f[8:])
    elif kind == "defgreedy":
        d["oracle"] = "oracle" in rest
        d["lam"] = 0.3
        for f in rest:
            if f.startswith("lam="):
                d["lam"] = float(f[4:])
    return d


def make_agent(spec: str, seed: int, device: str = "cpu", max_turns: int = 400):
    from labyrinth.agents import GreedyAgent, RandomAgent
    d = parse(spec)
    if d["kind"] == "greedy":
        return GreedyAgent(seed)
    if d["kind"] == "random":
        return RandomAgent(seed)
    if d["kind"] == "defgreedy":
        from .baselines import DefensiveGreedyAgent
        return DefensiveGreedyAgent(seed, lam=d["lam"], oracle=d["oracle"])
    if d["kind"] == "ismcts":
        from .baselines import HeuristicMCTSAgent
        return HeuristicMCTSAgent(sims=d["sims"], rollout=d["rollout"], oracle=d["oracle"], seed=seed,
                                  max_turns=max_turns, heuristic_prior=d["hprior"])
    from train.mcts import MCTSAgent, NetAgent
    from train.model import obs_config_from_args
    net, args = load_net(d["path"], device)
    dev = next(net.parameters()).device
    cfg = obs_config_from_args(args)
    if d["kind"] == "net":
        return NetAgent(net, seed=seed, obs_config=cfg, device=dev, max_turns=max_turns)
    if d["kind"] == "mcts":
        ag = MCTSAgent(net, sims=d["sims"], obs_config=cfg, seed=seed, belief=d["belief"], belief_eps=d["eps"],
                       device=dev, root=d["root"], max_turns=max_turns)
        if d["oracle"] and d["joint"]:
            raise ValueError("oracle and joint cannot be combined (the oracle has no distribution to sample)")
        if d["oracle"]:
            ag.mcts.__class__ = _oracle_mcts_class()
            ag.mcts.belief = True
        if d["joint"]:
            from .baselines import joint_mcts_class
            ag.mcts.__class__ = joint_mcts_class()
        return ag
    raise ValueError(f"unknown agent spec {spec!r}")


def search_cost(spec: str) -> float:
    """Rough relative cost of one decision (simulations; nets and scripts ~free)."""
    d = parse(spec)
    return {"mcts": float(d.get("sims", 0)), "ismcts": float(d.get("sims", 0)) * 1.5,
            "net": 0.3, "defgreedy": 0.1}.get(d["kind"], 0.02)
