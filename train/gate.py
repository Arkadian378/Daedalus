"""Decide whether a fine-tuned checkpoint should replace the current one.

    python -m train.gate --new runs/az3/latest.pt --old runs/az2/latest.pt --workers 8

Three matches, all on the same fresh boards (seed not used in training):

1. head to head: the new net in one seat against three copies of the old one
   (parity is 25% of the wins);
2. new vs three greedy players;
3. old vs three greedy players.

The verdict is deliberately conservative: Labyrinth is very luck-heavy, so the new
checkpoint is recommended only when it wins clearly more than its share head to
head and is not worse against greedy. Everything is written to ``--out``.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from train import evaluate as ev


def _ci(p: float, n: int) -> float:
    return 1.96 * float(np.sqrt(max(p * (1 - p), 1e-9) / n))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--old", required=True)
    ap.add_argument("--sims", type=int, default=128, help="simulations per move against greedy")
    ap.add_argument("--h2h-sims", type=int, default=64,
                    help="simulations per move in the head-to-head (all four seats search, so it is 4x slower)")
    ap.add_argument("--games", type=int, default=100, help="games per match")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=777_000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="runs/gate.json")
    a = ap.parse_args(argv)

    matches = [("new_vs_old", f"mcts:{a.new}:{a.h2h_sims}", f"mcts:{a.old}:{a.h2h_sims}"),
               ("new_vs_greedy", f"mcts:{a.new}:{a.sims}", "greedy"),
               ("old_vs_greedy", f"mcts:{a.old}:{a.sims}", "greedy")]
    res = {}
    for name, agent, opp in matches:
        t = time.time()
        r = ev.run(agent, opp, a.games, a.workers, seed=a.seed, device=a.device)
        r["minutes"] = round((time.time() - t) / 60, 1)
        res[name] = r
        print(f"[gate] {name}: wins {r['win_rate']:.1%} ± {r['ci95']:.1%}, cards {r['cards_frac']:.1%}, "
              f"turns {r['turns']:.0f}, {r['minutes']} min", flush=True)

    h2h, ng, og = (res[k]["win_rate"] for k in ("new_vs_old", "new_vs_greedy", "old_vs_greedy"))
    if h2h >= 0.30 and ng >= og - 0.03:
        verdict = "USA IL NUOVO: vince più della sua quota contro il vecchio e non peggiora contro greedy."
    elif h2h < 0.25 or ng < og - 0.05:
        verdict = "TIENI IL VECCHIO: il nuovo non è migliore."
    else:
        verdict = ("PAREGGIO: la differenza sta dentro la fortuna del gioco. Tieni il vecchio, "
                   "a meno che il nuovo non chiuda le partite in meno turni.")
    res["verdict"] = verdict
    res["note"] = f"head to head parity = 25%; ±{_ci(0.25, a.games):.0%} is the 95% noise band at {a.games} games"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"\n[gate] {verdict}\n[gate] {res['note']}\n[gate] details in {a.out}")


if __name__ == "__main__":
    main()
