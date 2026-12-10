"""Tests of the agents used by experiments/extra.py (search without network, joint sampling, defensive greedy)."""
import numpy as np

from experiments.baselines import (DefensiveGreedyAgent, HeuristicMCTSAgent, determinize_joint, heuristic_value,
                                   joint_target_distribution, sequential_target_distribution)
from labyrinth.core import GameState
from labyrinth.env import LabyrinthEnv
from labyrinth.observation import ObservationConfig, encode


def test_joint_equals_sequential_for_uniform_beliefs():
    un = list(range(20))
    b = [np.full(24, 1 / 24)] * 3
    J, S = joint_target_distribution(un, b), sequential_target_distribution(un, b)
    assert abs(J.sum() - 1) < 1e-9 and abs(S.sum() - 1) < 1e-9
    assert np.abs(J - S).max() < 1e-12


def test_joint_differs_from_sequential_for_peaked_beliefs():
    un = list(range(6))
    b1 = np.zeros(24); b1[[0, 1]] = [0.9, 0.1]
    b2 = np.zeros(24); b2[[0, 2]] = [0.9, 0.1]
    J = joint_target_distribution(un, [b1, b2])
    S = sequential_target_distribution(un, [b1, b2])
    # exact joint: weights (0,2)=.09, (1,0)=.09, (1,2)=.01, so both seats are equally likely to hold
    # treasure 0; the sequential draw gives it to the first seat 90% of the time
    assert abs(J[0, 2] - .09 / .19) < 1e-9 and abs(J[1, 0] - .09 / .19) < 1e-9
    assert abs(S[0, 2] - 0.9) < 1e-9
    assert np.all(J[np.eye(6, dtype=bool)] == 0)


def test_determinize_joint_keeps_observation():
    rng = np.random.default_rng(0)
    s = GameState.new_game(4, rng=rng)
    for _ in range(6):  # a few random turns
        s.step(int(rng.choice(np.flatnonzero(s.legal_action_mask()))))
    probs = {q: rng.dirichlet([0.3] * 24) for q in (1, 2, 3)}
    cfg = ObservationConfig()
    o = encode(s, 0, cfg, 400)
    cache = {}
    for _ in range(20):
        d = determinize_joint(s, 0, rng, probs, cache)
        o2 = encode(d, 0, cfg, 400)
        assert all(np.array_equal(o[k], o2[k]) for k in o)
        assert sorted(sum(d.decks, [])) == sorted(sum(s.decks, []))
        cur = [d.target(q) for q in (1, 2, 3)]
        assert len(set(cur)) == 3


def test_heuristic_value_is_zero_sum():
    s = GameState.new_game(4, rng=np.random.default_rng(1))
    v = heuristic_value(s)
    assert abs(v.sum()) < 1e-5 and v.max() <= 1 and v.min() >= -1 / 3 - 1e-6


def test_new_agents_play_legal_moves():
    env = LabyrinthEnv()
    env.reset(seed=5)
    agents = [HeuristicMCTSAgent(sims=4, seed=0), DefensiveGreedyAgent(1), DefensiveGreedyAgent(2, oracle=True),
              HeuristicMCTSAgent(sims=4, seed=3, oracle=True)]
    for _ in range(40):
        p = env.current_player
        obs = env.observe(p)
        a = agents[p].act(obs, env.state, p)
        assert obs["action_mask"][a]
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
