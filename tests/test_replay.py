import json
from pathlib import Path

import numpy as np

from labyrinth.core import GameState
from labyrinth.replay.game import rebuild


def _record(seed=5, turns=25):
    rng = np.random.default_rng(seed)
    st = GameState.new_game(4, rng=np.random.default_rng(seed))
    rec = {"id": "t", "seed": seed, "num_players": 4, "real_cards": False,
           "seats": [{"name": f"P{i}", "kind": "random"} for i in range(4)],
           "initial_state": st.to_dict(), "events": [], "result": None}
    while not st.done and st.turn < turns:
        a = int(rng.choice(np.flatnonzero(st.legal_action_mask())))
        p, ph = st.current, "shift" if st.phase == 0 else "move"
        st.step(a)
        rec["events"].append({"seat": p, "phase": ph, "action": a, "found_after": st.found.tolist()})
    return rec, st


def test_rebuild_matches_engine():
    rec, st = _record()
    out = rebuild(rec)
    assert not out["warnings"]
    last = out["frames"][-1]
    assert last["board"] == st.board.astype(int).tolist()
    assert last["pos"] == st.pos.astype(int).tolist()
    assert last["found"] == st.found.tolist()
    assert len(out["frames"]) == len(out["events"]) + 1


def test_rebuild_without_seed_infers_captures():
    rec, st = _record(seed=11, turns=60)
    rec["seed"] = None
    out = rebuild(rec)
    assert out["frames"][-1]["found"] == st.found.tolist()
