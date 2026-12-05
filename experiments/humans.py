"""Games against humans recorded by the play app (``games/*.json``).

Tables can mix any seats: 1 human vs 3 Raven, 1 human + 1 Raven + 2 greedy,
1 vs 1, 3 humans vs 1 Raven, 2 vs 2, ... Every configuration has its own parity
(a side with k of the n seats wins k/n of the games if everybody is equally
strong), so results are grouped by configuration and pooled only through
observed vs. expected wins:

    expected Raven wins = sum over games of (Raven seats / players)

with a normal approximation of the Poisson-binomial for the p-value.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .common import wilson

OTHER = ("greedy", "random")


def config_label(h: int, a: int, o: int) -> str:
    parts = [f"{h} human{'s' if h > 1 else ''}", f"{a} \\RAVEN{{}}"]
    if o:
        parts.append(f"{o} scripted")
    return " + ".join(parts)


def _p_value(obs: float, exp: float, var: float) -> float:
    if var <= 0:
        return float("nan")
    z = (obs - exp) / math.sqrt(var)
    return float(math.erfc(abs(z) / math.sqrt(2)))  # two-sided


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
            continue  # unfinished, or no human / no Raven at the table
        n = len(seats)
        h, a = kinds.count("human"), kinds.count("agent")
        found = res.get("found") or [0] * n
        sizes = (rec.get("initial_state") or {}).get("deck_sizes") or [24 // n] * n
        frac = [found[p] / max(sizes[p], 1) for p in range(n)]
        w = int(res.get("winner", -1))
        games.append({
            "n": n, "h": h, "a": a, "o": n - h - a, "label": config_label(h, a, n - h - a),
            "winner_kind": res.get("winner_kind") if w >= 0 else "none",
            "winner_name": seats[w].get("name") if 0 <= w < n else None,
            "humans": [s.get("name", "?") for s in seats if s.get("kind") == "human"],
            "turns": int(res.get("turns", 0)),
            "agent_cards": float(np.mean([frac[p] for p in range(n) if kinds[p] == "agent"])),
            "human_cards": float(np.mean([frac[p] for p in range(n) if kinds[p] == "human"])),
            "spec": next((s.get("spec", "") for s in seats if s.get("kind") == "agent"), ""),
            "real_cards": bool(rec.get("real_cards"))})
    if not games:
        return {"games": 0}

    configs = []
    for lab in sorted({g["label"] for g in games}, key=lambda l: (-sum(g["label"] == l for g in games), l)):
        gs = [g for g in games if g["label"] == lab]
        g0 = gs[0]
        rw = sum(g["winner_kind"] == "agent" for g in gs)
        hw = sum(g["winner_kind"] == "human" for g in gs)
        lo, hi = wilson(rw, len(gs))
        configs.append({"label": lab, "players": g0["n"], "games": len(gs),
                        "raven_wins": rw, "raven_rate": rw / len(gs), "raven_ci": (lo, hi),
                        "raven_parity": g0["a"] / g0["n"],
                        "human_wins": hw, "human_rate": hw / len(gs), "human_parity": g0["h"] / g0["n"],
                        "turns": float(np.mean([g["turns"] for g in gs])),
                        "raven_cards": float(np.mean([g["agent_cards"] for g in gs])),
                        "human_cards": float(np.mean([g["human_cards"] for g in gs]))})

    p = np.array([g["a"] / g["n"] for g in games])
    obs = sum(g["winner_kind"] == "agent" for g in games)
    exp, var = float(p.sum()), float((p * (1 - p)).sum())

    names = sorted({x for g in games for x in g["humans"]})
    anon = {x: f"P{i + 1}" for i, x in enumerate(names)}
    per = []
    for x in names:
        gs = [g for g in games if x in g["humans"]]
        per.append({"player": anon[x], "games": len(gs), "wins": sum(g["winner_name"] == x for g in gs),
                    "expected": float(sum(1 / g["n"] for g in gs)),
                    "raven_wins": sum(g["winner_kind"] == "agent" for g in gs)})
    import re
    generic = all(re.fullmatch(r"(Player|Giocatore|P)\s*\d+", x.strip(), re.I) for x in names)
    return {"games": len(games), "configs": configs, "generic_names": generic,
            "raven_wins": int(obs), "raven_expected": exp, "raven_ratio": obs / exp if exp else float("nan"),
            "p_value": _p_value(obs, exp, var), "humans": len(names), "per_player": per,
            "turns": float(np.mean([g["turns"] for g in games])),
            "physical_board": sum(g["real_cards"] for g in games),
            "agent_specs": sorted({g["spec"] for g in games if g["spec"]})}
