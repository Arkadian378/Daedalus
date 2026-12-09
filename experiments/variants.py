"""Rule variants of the environment: number of players and deck size.

Only scripted players (no network, no GPU): greedy self-play on fresh boards, to
show how game length, seat advantage and branching change across the family of
tasks that the same engine provides. A few minutes on one CPU core.
"""
from __future__ import annotations

import time

import numpy as np

# (players, cards per player): the official game is 4 x 6; 2 x 12 and 3 x 8 use the whole deck of 24
CONFIGS = [(2, 12), (3, 8), (4, 6), (4, 3)]


def _one_config(n: int, cards: int, games: int, seed: int, branch_games: int = 10, max_turns: int = 400):
    from labyrinth.agents import GreedyAgent, RandomAgent
    from labyrinth.core import PHASE_SHIFT
    from labyrinth.env import LabyrinthEnv
    from labyrinth.tiles import canonical_rotations
    env = LabyrinthEnv(num_players=n, cards_per_player=cards, max_turns=max_turns)
    lengths, winners, trunc, turn_b, t0 = [], [], 0, [], time.perf_counter()
    for g in range(games):
        obs, _ = env.reset(seed=seed + g)
        agents = [GreedyAgent(seed + g * 8 + p) for p in range(n)]
        while True:
            s, p = env.state, env.current_player
            if g < branch_games and s.phase == PHASE_SHIFT:
                tot = 0
                for slot in s.legal_slots():
                    for rot in canonical_rotations(s.spare):
                        s2 = s.clone()
                        s2.apply_shift(slot, rot)
                        tot += int(s2.reachable(p).sum())
                turn_b.append(tot)
            obs, _, term, tr, _ = env.step(agents[p].act(obs, env.state, p))
            if term or tr:
                lengths.append(env.state.turn)
                winners.append(env.state.winner)
                trunc += int(tr)
                break
    # one greedy against random players, rotating seat
    gw = 0
    for g in range(games // 2):
        seat = g % n
        obs, _ = env.reset(seed=seed + 50_000 + g)
        agents = [GreedyAgent(g) if q == seat else RandomAgent(seed + g * 8 + q) for q in range(n)]
        while True:
            p = env.current_player
            obs, _, term, tr, _ = env.step(agents[p].act(obs, env.state, p))
            if term or tr:
                gw += int(env.state.winner == seat)
                break
    seat = [float(np.mean([w == q for w in winners])) for q in range(n)]
    return {"players": n, "cards": cards, "games": games, "length_mean": float(np.mean(lengths)),
            "length_std": float(np.std(lengths)), "truncated": trunc, "seat_win_rate": seat,
            "first_seat_ratio": seat[0] * n, "turn_branching_mean": float(np.mean(turn_b)) if turn_b else None,
            "greedy_vs_random": gw / max(1, games // 2), "seconds": time.perf_counter() - t0}


def run(games: int, seed: int, configs=CONFIGS, log=print):
    out = []
    for n, c in configs:
        r = _one_config(n, c, games, seed)
        log(f"     {n} players x {c} cards: {r['length_mean']:.1f} +- {r['length_std']:.1f} turns, "
            f"first seat wins {r['seat_win_rate'][0]:.0%} (parity {1 / n:.0%}), "
            f"greedy vs random {r['greedy_vs_random']:.0%}, {r['seconds']:.0f}s")
        out.append(r)
    return out
