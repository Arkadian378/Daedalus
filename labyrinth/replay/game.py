"""Rebuild every position of a recorded game with the rules engine.

A game file written by :mod:`labyrinth.play.server` stores the initial position
and the list of actions. Here each action is applied again with
:class:`labyrinth.core.GameState`, so the replay shows exactly what the engine
computed during the game (pushed lines, pawns carried along, captured cards).

Treasure decks are taken, in order of preference, from the final result, from
the game seed (on-screen cards) or from the cards entered at the table; the
cards that were never revealed stay unknown. Captures are always checked
against ``found_after`` recorded in the file.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import GameState, decode_move, decode_shift
from ..tiles import HOME, NUM_TREASURES, TREASURE_NAMES

UNKNOWN = 99  # placeholder card: matches no treasure on the board


def _initial_state(rec: dict) -> GameState:
    ini = rec["initial_state"]
    n = int(rec.get("num_players") or len(ini["pos"]))
    sizes = ini.get("deck_sizes") or [NUM_TREASURES // n] * n
    decks = _known_decks(rec, n, sizes)
    st = GameState(
        board=np.array(ini["board"], dtype=np.uint8),
        treasure=np.array(ini["treasure"], dtype=np.int8),
        spare=int(ini["spare"]),
        spare_treasure=int(ini["spare_treasure"]),
        pos=np.array(ini["pos"], dtype=np.int64),
        decks=decks,
        found=np.array(ini.get("found") or [0] * n, dtype=np.int64),
        current=int(ini.get("current", 0)),
        phase=int(ini.get("phase", 0)),
        last_slot=int(ini.get("last_slot", -1)),
        turn=int(ini.get("turn", 0)),
        winner=int(ini.get("winner", -1)),
    )
    return st


def _known_decks(rec: dict, n: int, sizes: list[int]) -> list[list[int]]:
    res = rec.get("result") or {}
    decks = [[UNKNOWN] * int(sizes[p]) for p in range(n)]
    if res.get("decks"):
        for p, d in enumerate(res["decks"][:n]):
            for k, t in enumerate(d[: len(decks[p])]):
                decks[p][k] = int(t)
        return decks
    if not rec.get("real_cards") and rec.get("seed") is not None:
        # on-screen cards: the deal comes from the seed, as in play/server.py
        rng = np.random.default_rng(int(rec["seed"]))
        try:
            g = GameState.new_game(n, None, rng)
            if g.board.astype(int).tolist() == rec["initial_state"]["board"]:
                return [list(map(int, d)) for d in g.decks]
        except ValueError:
            pass
        targets = rec["initial_state"].get("targets") or []
        for p, t in enumerate(targets[:n]):
            if t is not None and t >= 0:
                decks[p][0] = int(t)
    return decks


def _snapshot(st: GameState) -> dict:
    n = st.num_players
    targets = []
    for p in range(n):
        k = int(st.found[p])
        if k >= len(st.decks[p]):
            targets.append(HOME)
        else:
            t = st.decks[p][k]
            targets.append(int(t) if t != UNKNOWN else None)
    return {
        "board": st.board.astype(int).tolist(),
        "treasure": st.treasure.astype(int).tolist(),
        "spare": int(st.spare),
        "spare_treasure": int(st.spare_treasure),
        "pos": st.pos.astype(int).tolist(),
        "found": st.found.astype(int).tolist(),
        "current": int(st.current),
        "phase": int(st.phase),
        "last_slot": int(st.last_slot),
        "turn": int(st.turn),
        "winner": int(st.winner),
        "targets": targets,
        "collected_by": [[int(t) for t in st.decks[p][: int(st.found[p])]] for p in range(n)],
    }


def rebuild(rec: dict) -> dict:
    """Return ``{meta, events, frames, warnings}``; ``frames[i]`` is the position
    before ``events[i]`` and ``frames[-1]`` the position after the last one."""
    st = _initial_state(rec)
    n = st.num_players
    frames, events, warnings = [], [], []
    for ev in rec.get("events", []):
        if ev.get("phase") == "card":  # physical card entered at the table
            p, k = int(ev["seat"]), int(ev["index"])
            if k < len(st.decks[p]):
                st.decks[p][k] = int(ev["card"])
            continue
        if st.done:
            warnings.append(f"action after the end of the game (event {len(events)}) ignored")
            break
        seat, action = int(ev["seat"]), int(ev["action"])
        if seat != st.current:
            warnings.append(f"event {len(events)}: seat {seat} played but it was seat {st.current}'s turn")
        found_after = ev.get("found_after")
        if ev["phase"] == "move" and found_after is not None:
            r, c = decode_move(action)
            k = int(st.found[seat])
            if int(found_after[seat]) > k and k < len(st.decks[seat]):
                t = int(st.treasure[r, c])  # the card captured here was this treasure
                if t >= 0 and st.decks[seat][k] != t:
                    if st.decks[seat][k] != UNKNOWN:
                        warnings.append(f"event {len(events)}: deck of seat {seat} corrected ({st.decks[seat][k]} -> {t})")
                    if t in st.decks[seat]:  # keep the deck a permutation
                        j = st.decks[seat].index(t)
                        st.decks[seat][j] = st.decks[seat][k]
                    st.decks[seat][k] = t
        frames.append(_snapshot(st))
        info = {"seat": seat, "who": ev.get("who", f"P{seat}"), "kind": ev.get("kind", ""),
                "phase": ev["phase"], "action": action, "think_s": ev.get("think_s"),
                "time": ev.get("time"), "turn": int(st.turn), "collected": None, "won": False}
        try:
            if ev["phase"] == "shift":
                slot, rot = decode_shift(action)
                info["slot"], info["rotation"] = slot, rot
                st.apply_shift(slot, rot)
            else:
                r, c = decode_move(action)
                info["cell"] = [r, c]
                out = st.apply_move(r, c)
                info["collected"], info["won"] = out["collected"], out["won"]
        except (ValueError, RuntimeError) as e:
            frames.pop()
            warnings.append(f"event {len(events)} ({ev['phase']} {action}) rejected by the engine: {e}")
            break
        if found_after is not None and st.found.astype(int).tolist() != [int(x) for x in found_after]:
            warnings.append(f"event {len(events)}: found {st.found.tolist()} but the file says {found_after}")
        events.append(info)
    frames.append(_snapshot(st))
    seats = rec.get("seats") or [{"name": f"P{p}", "kind": "?"} for p in range(n)]
    meta = {
        "id": rec.get("id"), "started": rec.get("started"), "seed": rec.get("seed"),
        "num_players": n, "seats": [{"name": s.get("name"), "kind": s.get("kind"), "spec": s.get("spec")} for s in seats],
        "real_cards": bool(rec.get("real_cards")), "result": rec.get("result"),
        "live": rec.get("result") is None, "home": [list(h) for h in st.pos_home],
        "deck_sizes": [len(d) for d in st.decks], "treasure_names": TREASURE_NAMES,
    }
    return {"meta": meta, "events": events, "frames": frames, "warnings": warnings}


def summary(path: Path) -> dict:
    rec = json.loads(path.read_text(encoding="utf-8"))
    res = rec.get("result") or {}
    moves = [e for e in rec.get("events", []) if e.get("phase") in ("shift", "move")]
    return {"id": path.stem, "file": path.name, "started": rec.get("started"),
            "seats": [{"name": s.get("name"), "kind": s.get("kind")} for s in rec.get("seats", [])],
            "winner": res.get("winner"), "winner_name": res.get("winner_name"),
            "turns": res.get("turns", sum(e.get("phase") == "move" for e in moves)),
            "events": len(moves), "live": not res, "real_cards": bool(rec.get("real_cards"))}
