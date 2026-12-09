<h1 align="center">Daedalus · RAVEN</h1>

<p align="center">
  <b>Daedalus, a shifting-maze environment inspired by the board game <i>Labyrinth</i>, and RAVEN, a self-play agent built in the spirit of AlphaGo, AlphaZero and AlphaStar.</b><br>
  A multi-agent POMDP environment, a search-based agent, and a web app to play it, watch it and train it.
</p>

<p align="center">
  <img src="docs/menu.jpg" width="45%" alt="The RAVEN menu">
  <img src="docs/raven.gif" width="54%" alt="RAVEN playing">
</p>

---
[![Paper](https://img.shields.io/badge/paper-arXiv%20(soon)-b31b1b)](paper/)
[![Hugging Face model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Gab378%2Fraven-yellow)](https://huggingface.co/Gab378/raven)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Pretrained model

The trained RAVEN weights are on Hugging Face: [Gab378/raven](https://huggingface.co/Gab378/raven).

```bash
hf download Gab378/raven raven.pt --local-dir .
python -m labyrinth.hub --agent mcts:raven.pt:128
```

## What this is

_Labyrinth_ (_Das verrückte Labyrinth_) is a 2–4 player board game where the board itself moves. On each turn a player pushes the spare tile into the maze, which shifts a whole row or column, and then walks their pawn through the corridors that are now open. Each player secretly holds a stack of treasure cards. Whoever collects all their treasures and gets back to their starting corner first wins.

The game is a good testbed for multi-agent RL:

- **Four players, no teams.** It is not zero-sum between two sides, so self-play has to deal with several opponents at once.
- **Hidden information.** Opponents' targets are secret, so the game is a POMDP. You can only infer what others are after from how they move.
- **Huge, structured action space.** A turn is two decisions: 48 insertions (12 slots × 4 rotations), then a move to any of up to 49 reachable cells.
- **A lot of luck.** The card order and the spare tile matter, so measuring strength takes many games.

This repository contains:

1. **`labyrinth/`**: **Daedalus**, a rules engine and an RL environment, generic enough for full or partial observability.
2. **`train/`**: an AlphaGo-style pipeline. Behaviour cloning comes first, then PPO self-play with a league, then AlphaZero with information-set MCTS and an opponent model.
3. **A web app**: play against RAVEN at the table, replay any recorded game, and start, stop and watch training runs, all from one menu.

Results and experiments are described in the paper (`paper/`).

---

## Quick start

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    ·    macOS/Linux: source .venv/bin/activate
pip install -e ".[rl,dev]"
pytest -q
```

Then open the app:

```bash
python -m labyrinth.hub --agent mcts:runs/az2/latest.pt:512 # or any sims steps you like
# → http://127.0.0.1:8000   (add --host 0.0.0.0 to open it from a laptop or phone on the same network)
```

Python 3.10–3.12 is recommended. On Windows with an NVIDIA GPU, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/) before `pip install -e`.

---

## The app

One server, one menu, three rooms. Keys `1`, `2` and `3` open them from the menu, and the logo in every page leads back.

|                                              |                                                                                                                                                                                                                                                                                                                                                                                                               |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="docs/play.jpg" alt="Play">         | **Play** (`/play`)<br>Play against RAVEN, alone or with friends sharing one screen. Each seat can be a human, RAVEN, the greedy baseline or a random player. Cards can be dealt on screen or taken from the **real deck at the table**. Every push slides the row and every pawn walks its path, so the moves are easy to copy on a physical board. Every game is saved move by move to `games/<id>.json`.    |
| <img src="docs/replay.jpg" alt="Replays">    | **Replays** (`/replay`)<br>Any saved game, step by step. Each position is rebuilt with the rules engine, not stored as pictures, and checked against the file. Controls: play/pause, step, jump a turn, speed from 0.25× to 8×, "go to turn", and the real thinking times. Secret cards can be shown or hidden. A game still being played can be followed live, and any game file can be dropped on the page. |
| <img src="docs/training.jpg" alt="Training"> | **Training** (`/live`)<br>Start an AlphaZero run from a form that shows the exact command it will run, and stop it like Ctrl+C: every finished iteration is already saved, and the run picks up again with _resume_. The page shows one self-play game per iteration with the same animations, a chart for every metric, and the training output. It also follows runs started from a terminal.               |

Each room also runs on its own if you prefer:

```bash
python -m labyrinth.play.server --agent mcts:runs/az2/latest.pt:128   # port 8000
python -m labyrinth.replay.server                                     # port 8001
python examples/watch_live.py                                         # live viewer on 8765, no training needed
```

---

## The environment

### Rules engine: `labyrinth/core.py`

`GameState` implements the rules of the board game. It has the fixed and movable tiles, the 24 treasures, insertion with pawns wrapping around the edge, the ban on undoing the previous push, collection on stopping (not on passing), and the return home. The few deliberate differences are listed in [`RULES.md`](RULES.md).

It does not depend on any RL library and supports `clone()` for search. `determinize(player, rng)` samples a full state consistent with what `player` knows: their own current card and the cards already collected. Opponents' targets can be drawn from an opponent model instead of uniformly.

### RL interface: `labyrinth/env.py`

A turn-based (AEC-style) multi-agent environment. Each call to `step` is one _phase_ of a turn.

```python
from labyrinth import LabyrinthEnv, ObservationConfig
from labyrinth.agents import GreedyAgent

env = LabyrinthEnv(num_players=4, obs_config=ObservationConfig(observability="partial"))
obs, info = env.reset(seed=0)
agents = [GreedyAgent(p) for p in range(4)]
while True:
    p = env.current_player
    obs, rewards, terminated, truncated, info = env.step(agents[p].act(obs, env.state, p))
    if terminated or truncated:
        break
```

|                   |                                                                                                                                                                                                                                                                                                                    |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Actions**       | `Discrete(97)` with a legality mask. `0–47` push the spare (`slot*4 + rotation`); `48–96` move the pawn (`48 + row*7 + col`).                                                                                                                                                                                      |
| **Observations**  | `{"planes", "vector", "action_mask"}`, always **ego-centric**: the observer is seat 0 and the opponents follow in turn order. The planes cover the board, treasures, pawns, homes, reachability, and the recent _trail_ of each opponent, which is the public evidence of what they are chasing.                   |
| **Observability** | `"partial"` follows the official rules: you only see your own card. `"full"` shows every target, for teachers and oracles. `view_radius=k` adds fog of war around your own pawn. The tensor layout is the same in every regime, so a full-information teacher can be distilled into a partial-information student. |
| **Variants**      | `num_players` (2–4) and `cards_per_player` change the task: for example 2 players × 12 cards, 3 × 8, or a short game with 3 cards each.                                                                                                                                                                            |
| **Rewards**       | Zero-sum terminal reward (+1 for the winner, −1/(N−1) for everyone else), plus optional treasure bonuses and potential-based shaping. Truncated games are ranked by progress.                                                                                                                                      |
| **Wrappers**      | PettingZoo AEC, and Gymnasium for a single agent against fixed opponents (`labyrinth/wrappers.py`).                                                                                                                                                                                                                |

---

## The agent

RAVEN follows the AlphaGo recipe in three stages.

```
greedy games ──► behaviour cloning ──► (PPO self-play + league) ──► AlphaZero self-play with IS-MCTS
                    train/behavior_cloning.py   train/selfplay_ppo.py          train/alphazero.py
```

**Network** (`train/model.py`): a residual convolutional tower over the 7×7 board with four heads.

- **Shift head:** 48 logits.
- **Move head:** 49 logits, one per cell.
- **Value head:** one value per seat.
- **Belief head:** predicts which treasure each opponent is currently looking for.

**Search** (`train/mcts.py`): single-observer information-set MCTS.

- **Determinisation:** each simulation samples a determinisation of the hidden cards. Opponents' targets are drawn from the belief head, so the search plans against what they are most likely trying to reach.
- **Multi-player backups:** nodes store a value vector with max^n backups.
- **Insertions in one pass:** all insertions at a node are expanded and evaluated in one batched forward pass.
- **Tree reuse:** the subtree is kept between the push and the move.
- **Root selection:** PUCT with Dirichlet noise, or optionally a Gumbel root with sequential halving.

**Training** (`train/alphazero.py`): self-play in parallel workers, with greedy opponents mixed into a share of the seats.

- **Targets:** visit distributions for the policy, and a mix of game outcome and search value for the value head.
- **Win discount:** an optional per-turn discount on the win rewards finishing early.
- **Saving:** every iteration saves the weights, the optimizer and the replay buffer, so `--resume` loses nothing.

### Typical pipeline

```bash
# 1. imitate the greedy expert (as AlphaGo's supervised policy)
python -m train.behavior_cloning --games 6000 --out runs/bc

# 2. AlphaZero self-play from the imitation network
python -m train.alphazero --init runs/bc/final.pt --out runs/az --live

# 3. fine-tune an existing run, and decide whether the new network is really better
python -m train.alphazero --init runs/az/latest.pt --lr 1e-4 --lr-final 1e-5 --win-discount 0.99 --out runs/az_ft
python -m train.gate --new runs/az_ft/latest.pt --old runs/az/latest.pt

# head-to-head evaluation: one agent in a rotating seat against three opponents
python -m train.evaluate --agent mcts:runs/az/latest.pt:128 --opponent greedy --games 200
```

Agent specs used across the tools:

| Spec | Agent |
| --- | --- |
| `random` | uniformly random legal action |
| `greedy` | tries every insertion and walks as close as possible to its target |
| `net:PATH` | the network alone (argmax of the policy) |
| `mcts:PATH[:SIMS]` | the network plus search, with belief-guided determinisation |
| `mcts:PATH:SIMS:nobelief` | the same search with opponents' targets sampled uniformly |

[`EXPERIMENTS.md`](EXPERIMENTS.md) has the full experiment plan with timings.

---

## Repository layout

```
labyrinth/
  tiles.py, core.py     tile geometry and the rules engine
  observation.py        ego-centric encoding, full / partial / fog of war
  env.py, wrappers.py   multi-agent environment, PettingZoo and Gymnasium
  agents.py             random and greedy baselines
  hub/                  the app: menu, routing, training launcher
  play/                 play against RAVEN, game recording
  replay/               game reconstruction and the replay page
  viewer/               live view of training games and metrics
train/
  model.py              policy / value / belief network
  mcts.py               information-set MCTS with opponent model
  behavior_cloning.py   stage 1: imitation
  selfplay_ppo.py       PPO self-play with a PFSP league
  alphazero.py          AlphaZero self-play training
  evaluate.py, gate.py  evaluation and new-vs-old gating
scripts/                environment statistics and LaTeX tables for the paper
examples/               watch_live.py, replay_game.py, record_gif.py
tests/                  rules, observations, search, replays
paper/                  the paper (LaTeX)
```

---

## Paper

The environment, the agent and the experiments are described in `paper/main.tex`. Build it with `latexmk -pdf main.tex`. The tables come from `scripts/env_stats.py` and `scripts/training_to_tex.py`.

## Citation

```bibtex
@misc{daedalus2026,
  title  = {Daedalus: A Shifting-Maze Benchmark for Multi-Player Search and Opponent Modelling},
  author = {Gabriele TODO},
  year   = {2026},
  note   = {arXiv:TODO}
}
```

## Acknowledgements

This is an independent research project inspired by the board game _Labyrinth_ by Max J. Kobbert. It is not affiliated with, endorsed by or sponsored by Ravensburger, whose trademarks are acknowledged; no official artwork or rule text is used. The method builds on AlphaGo, AlphaZero and AlphaStar (DeepMind), information-set MCTS (Cowling et al., 2012) and Gumbel AlphaZero (Danihelka et al., 2022).
