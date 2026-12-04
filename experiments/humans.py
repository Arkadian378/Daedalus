"""Games against humans recorded by the play app (``games/*.json``)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .common import wilson


def summarize(games_dir: Path) -> dict:
    games = []
    for f in sorted(Path(games_dir).glob("*.json")):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        res, seats = rec.get("result"), rec.get("seats") or []
        kinds = [s.get("kind") for s in seats]
        if not res or "human" not in kinds or "agent" not in kinds:
            continue  # unfinished, or no human / no agent at the table
        n = len(seats)
        found = res.get("found") or [0] * n
        sizes = (rec.get("initial_state") or {}).get("deck_sizes") or [24 // n] * n
        games.append({"id": rec.get("id"), "players": n, "humans": [s.get("name", "?") for s in seats if s.get("kind") == "human"],
                      "agent_win": int(res.get("winner_kind") == "agent"), "turns": int(res.get("turns", 0)),
                      "agent_cards": float(np.mean([found[p] / sizes[p] for p in range(n) if kinds[p] == "agent"])),
                      "human_cards": float(np.mean([found[p] / sizes[p] for p in range(n) if kinds[p] == "human"])),
                      "n_agents": kinds.count("agent"), "real_cards": bool(rec.get("real_cards"))})
    if not games:
        return {"games": 0}
    names = sorted({h for g in games for h in g["humans"]})
    anon = {h: f"P{i + 1}" for i, h in enumerate(names)}
    per = []
    for h in names:
        gs = [g for g in games if h in g["humans"]]
        per.append({"player": anon[h], "games": len(gs), "agent_wins": sum(g["agent_win"] for g in gs),
                    "turns": float(np.mean([g["turns"] for g in gs]))})
    w = sum(g["agent_win"] for g in games)
    lo, hi = wilson(w, len(games))
    parity = float(np.mean([g["n_agents"] / g["players"] for g in games]))
    return {"games": len(games), "agent_wins": w, "win_rate": w / len(games), "ci_low": lo, "ci_high": hi,
            "parity": parity, "turns": float(np.mean([g["turns"] for g in games])),
            "agent_cards": float(np.mean([g["agent_cards"] for g in games])),
            "human_cards": float(np.mean([g["human_cards"] for g in games])),
            "humans": len(names), "per_player": per,
            "physical_board": sum(g["real_cards"] for g in games)}
