import json
import time

import numpy as np

from labyrinth.env import LabyrinthEnv
from labyrinth.play.server import Session


def test_real_cards_game_and_replay(tmp_path):
    seats = [{"name": f"G{i}", "kind": "greedy"} for i in range(4)]
    s = Session(seats, "greedy", tmp_path, seed=5, agent_delay=0, real_cards=True)
    deal = np.random.default_rng(1).permutation(24).reshape(4, 6)
    s.set_card(0, int(deal[0][0]))
    s.set_card(0, int(deal[1][0]))
    s.undo_card()  # a wrong card can be taken back while dealing
    for p in range(4):
        for k in range(s.known[p], 6):
            s.set_card(p, int(deal[p][k]))
    assert not s.needs_card(0)
    t0 = time.time()
    while not s.env.state.done and time.time() - t0 < 60:
        time.sleep(0.01)
    with s.lock:  # the agent thread saves the result under this lock
        s.closed = True
        rec = json.loads(s.path.read_text())
    assert rec["result"] is not None
    for p, d in enumerate(rec["result"]["decks"]):
        assert d == list(deal[p][: len(d)])
    env = LabyrinthEnv(num_players=4, max_turns=10_000)
    env.reset(seed=rec["seed"])
    for e in rec["events"]:
        if e["phase"] == "card":
            env.state.decks[e["seat"]][e["index"]] = e["card"]
        else:
            env.step(e["action"])
    assert env.state.winner == rec["result"]["winner"]
