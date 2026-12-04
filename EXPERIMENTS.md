# Experiment plan: from imitation to AlphaZero

Run every command from the `labyrinth-rl` folder. Each experiment writes to its own `runs/...` folder; never reuse a folder for a different experiment.

Times are estimates for **4 CPU cores**: with more cores they scale roughly in proportion, and with a GPU training is much faster. Every training command accepts `--live` if you want to watch it at http://127.0.0.1:8765. Training runs can also be started, stopped and followed from the app (`python -m labyrinth.hub`, then *Training*).

---

## Step 0: sanity check (2 minutes)
```bash
pytest -q
python scripts/env_stats.py --games 200 > runs/env_stats.json
```
**What to expect**: greedy wins ~100% against 3 random players, and whoever plays first wins ~40% among greedy players. The second number is the first-player advantage, worth quoting in the conclusions.

---

## Step 1: imitating the greedy player (~40 minutes)
```bash
python -m train.behavior_cloning --games 6000 --epochs 8 --out runs/bc
```
**Output**: `runs/bc/final.pt`, `runs/bc/metrics.jsonl`, `runs/bc/dataset.npz`.

**What to expect** (from the run on the old board):
- `top1_in_expert_set` rises to about 65–70%;
- against 3 random players it wins ~100%;
- against 3 greedy players the network alone almost never wins.

---

## Step 2: PPO self-play starting from the step 1 network (~1 hour)
This tells whether RL alone, without search, improves on imitation.
```bash
python -m train.selfplay_ppo --init runs/bc/final.pt --updates 400 --lr 1e-4 --ent-coef 0.003 \
    --eval-every 10 --eval-games 32 --out runs/ppo_from_bc
```
The learning rate and the entropy coefficient are deliberately low, so that the imitation is not "forgotten" right away.

**What to watch**: `win_rate_vs_greedy` and `cards_frac_vs_greedy` in `metrics.jsonl`.

**Hypothesis**: little or no improvement, as in the run from scratch that stalled on a plateau.

---

## Step 3: AlphaZero starting from the step 1 network (6–12 hours, the main run)
```bash
python -m train.alphazero --init runs/bc/final.pt --iterations 60 --games-per-iter 32 --sims 32 \
    --eval-every 5 --eval-games 32 --eval-sims 64 --out runs/az
```
**Output**: `runs/az/latest.pt`, `runs/az/best.pt` (the best by win rate against greedy) and `runs/az/metrics.jsonl`.

**What to watch**:
- `mcts_win_rate_vs_greedy`: network plus search;
- `net_win_rate_vs_greedy`: the network alone;
- `selfplay_mcts_win_share_vs_greedy_seats`: in the self-play games with greedy seats, how often the agent wins.

**Hypothesis**: it starts at about 25% (on par with greedy) and the goal is to rise clearly above that, to 40% or more. The network alone should improve too, because it learns from the search.

If the run is interrupted, continue it with `--resume` (same command, same `--out`): weights, optimizer, replay buffer and iteration count are restored.

---

## Step 3b: full AlphaZero (the main run for the final model)
Compared with step 3 there are these additions, all on by default:
- **memory**: the network sees where each opponent started their last 2 moves (`--history 2`). The trails are cleared when the opponent collects a treasure;
- **opponent model**: a network head ("belief") predicts which treasure each opponent is looking for, and the search uses it to imagine the hidden cards instead of drawing them at random;
- **deeper search**: 128 simulations for "full" decisions;
- **variable simulation budget** (KataGo): only 25% of the decisions use the full search and become policy targets (`--full-prob 0.25`). The others use 32 simulations (`--fast-sims 32`) and only train value, score and belief. Games are about 3 times faster;
- **tree reuse**: after the insertion, the search for the move starts again from the subtree already explored;
- **auxiliary score target**: the network also predicts the fraction of cards each player will collect (`--score-coef 1.0`). It is a richer signal than win/loss.

First redo step 1 with the new code (the old `dataset.npz` is not compatible with the trails), then:
```bash
python -m train.behavior_cloning --games 20000 --epochs 8 --out runs/bc2
python -m train.alphazero --init runs/bc2/final.pt --iterations 40 --games-per-iter 64 --sims 128 --fast-sims 32 \
    --full-prob 0.25 --reuse 8 --eval-every 5 --eval-games 48 --eval-sims 128 --out runs/az2
```
An old BC checkpoint still works: the new parts of the network are added automatically.

**What to watch**, on top of the step 3 metrics:
- `belief_top1`: how often the network guesses an opponent's target. Guessing at random gets about 8%; a simple rule ("they moved closer to that treasure") reaches 19%;
- `net_best_eq_search_best`: how often the network's favourite move is also the one the search visits most; `kl_search_vs_net`: how far the search moves away from the network. If the first rises and the second falls over time, the network is absorbing what the search discovers. (The old `top1_match_search` only counted whether the network's move got at least one visit, so it was always close to 99% and said nothing.)
- `value_loss` and `score_loss`: they should go down. A constant predictor has a `value_loss` of about 0.33.

**Ablation** (how much the opponent model matters), with the same network:
```bash
python -m train.evaluate --agent mcts:runs/az2/best.pt:128 --opponent greedy --games 100
python -m train.evaluate --agent mcts:runs/az2/best.pt:128:nobelief --opponent greedy --games 100
```

---

## Step 3c: short fine-tuning and gating
Continue from an existing checkpoint with a decaying learning rate and a small reward for finishing early, then decide with a conservative test whether the new network replaces the old one.
```bash
python -m train.alphazero --init runs/az2/latest.pt --lr 1e-4 --lr-final 1e-5 --win-discount 0.99 --iterations 30 \
    --games-per-iter 64 --sims 128 --fast-sims 32 --full-prob 0.25 --reuse 8 --eval-every 0 --out runs/az3
python -m train.gate --new runs/az3/latest.pt --old runs/az2/latest.pt
```
`train.gate` plays, on the same fresh boards, the new network against three copies of the old one (parity is 25%) and both networks against three greedy players. It recommends the new one only if it wins clearly more than its share head to head and is not worse against greedy. Look at `turns` too: if the new one finishes in fewer turns, the discount worked.

---

## Step 4: final evaluation, the table for the conclusions (~2–3 hours)
Each row plays 100 games: the agent takes a rotating seat against 3 opponents. Against 3 greedy players, 25% means "as strong as greedy".
```bash
mkdir -p runs/eval
for A in greedy net:runs/bc/final.pt mcts:runs/bc/final.pt:64 net:runs/ppo_from_bc/final.pt \
         net:runs/az/best.pt mcts:runs/az/best.pt:64; do
  python -m train.evaluate --agent $A --opponent greedy --games 100 >> runs/eval/vs_greedy.txt
done
```
**Search scaling**: how much thinking longer helps.
```bash
for S in 16 64 200; do
  python -m train.evaluate --agent mcts:runs/az/best.pt:$S --opponent greedy --games 100 >> runs/eval/sims.txt
done
```
**Optional**: AlphaZero against the step 1 agent, that is, how much self-play gained. It is slow because all 4 seats search.
```bash
python -m train.evaluate --agent mcts:runs/az/best.pt:64 --opponent mcts:runs/bc/final.pt:64 --games 48 >> runs/eval/az_vs_bc.txt
```

---

## Step 5: games against humans
```bash
python -m labyrinth.hub --agent mcts:runs/az/best.pt:200 --host 0.0.0.0
```
Open *Play* to play and *Replays* to watch the games again. Games are saved in `games/`.

---

## Conclusions to draw
1. **Imitation vs pure RL**: the PPO run from scratch (the 2000-update run) against the step 1 network.
2. **Value of search**: `net:` vs `mcts:` with the same network, in step 4.
3. **Value of AlphaZero self-play**: `mcts:bc` vs `mcts:az`, in step 4 and in the optional match.
4. **Scaling**: win rate as the number of simulations changes (16 / 64 / 200).
5. **Against humans**: the agent's win rate over the recorded games.
