# Labyrinth rules as implemented in RAVEN

This document describes **exactly** the rules in the code (`labyrinth/tiles.py` and `labyrinth/core.py`). Wherever the code departs from Ravensburger's boxed game, it is marked **⚠ Difference**.

---

## 1. Components

### 1.1 Board and coordinates
- The board is a **7×7** grid. A cell is written `(row, col)`: `(0,0)` is the top-left corner and `(6,6)` the bottom-right one. Rows grow downwards and columns grow to the right.
- Each tile is a piece of maze with corridors open on some of its 4 sides: **N** (up), **E** (right), **S** (down), **W** (left).
- In the code a tile is a 4-bit mask: N=1, E=2, S=4, W=8. Rotating a tile clockwise by 90° is a cyclic left shift of the mask.

### 1.2 Tile shapes
| Shape | Open sides | Distinct rotations |
|---|---|---|
| **I** (straight) | 2 opposite (N-S or E-W) | 2 |
| **L** (corner) | 2 adjacent | 4 |
| **T** (T-junction) | 3 | 4 |

### 1.3 The 50 tiles
| | I | L | T | Total |
|---|---|---|---|---|
| Fixed (glued to the board) | 0 | 4 (starting corners) | 12 (all with a treasure) | 16 |
| Movable | 12 | 16 (6 with a treasure) | 6 (all with a treasure) | 34 |
| **Total** | 12 | 20 | 18 | **50** |

- There are **24 treasures**, each on exactly one tile: 12 on the fixed T-junctions, 6 on the movable T-junctions and 6 on movable corners.
- Of the 34 movable tiles, 33 fill the board and 1 stays outside: the **spare tile**.

### 1.4 Fixed tiles
The 16 fixed tiles sit on the cells whose row **and** column are both even (0, 2, 4, 6).

| Cell | Shape, open sides | Treasure (id) |
|---|---|---|
| (0,0) | L, E-S | Yellow's start |
| (0,6) | L, S-W | Red's start |
| (6,6) | L, N-W | Blue's start |
| (6,0) | L, N-E | Green's start |
| (0,2) | T, E-S-W | 0 book |
| (0,4) | T, E-S-W | 1 bag of coins |
| (2,0) | T, N-E-S | 2 map |
| (2,2) | T, N-E-S | 3 crown |
| (2,4) | T, E-S-W | 4 keys |
| (2,6) | T, N-S-W | 5 skull |
| (4,0) | T, N-E-S | 6 ring |
| (4,2) | T, N-E-W | 7 treasure chest |
| (4,4) | T, N-S-W | 8 emerald |
| (4,6) | T, N-S-W | 9 sword |
| (6,2) | T, N-E-W | 10 candelabra |
| (6,4) | T, N-E-W | 11 helmet |

- The T-junctions on the edge have their closed side facing outwards.
- The layout is copied from the Ravensburger board (2006 edition). The real board is symmetric under 90° rotations, so the four starting positions are equivalent.

**Movable treasures** (as in the box):
- 12–17 are on movable **T-junctions** and are fantasy beings: genie, bat, dragon, ghost, sorceress, dwarf.
- 18–23 are on movable **corners** and are animals: owl, rat, moth, spider, lizard, beetle.

---

## 2. Setup (`GameState.new_game`)
1. The 16 fixed tiles are put in place.
2. The 34 movable tiles are shuffled. The first 33 fill, in reading order, the cells with an odd row or an odd column, each with a random rotation among the 4. The last one becomes the spare tile, also with a random rotation.
3. The **24 treasure cards** are shuffled and dealt face down. Each player gets an ordered deck of `24 // N` cards: 12 cards with 2 players, 8 with 3 and 6 with 4. The `cards_per_player` parameter allows fewer.
4. **Players and starting corners**:
   - with 4 players: Yellow (0,0), Red (0,6), Blue (6,6), Green (6,0);
   - with 3 players: the first three;
   - with 2 players: the opposite corners (0,0) and (6,6), as in the rulebook.
5. Player 0 starts. Play goes clockwise: 0 → 1 → 2 → 3 → 0…

All the randomness of a game is in this setup (tiles, rotations, decks). Once it is fixed, the same seed and the same actions always replay the same game.

---

## 3. A turn
Every turn has **two mandatory phases**, both played by the same player. In the RL environment each phase is a separate decision, so one turn is 2 actions.

### 3.1 Phase 1: PUSH (insert the spare tile)
1. The player chooses a **rotation** of the spare tile: `rot` ∈ {0, 1, 2, 3}, the number of clockwise quarter turns from its current orientation.
2. The player chooses one of the **12 insertion slots**. There are 3 per side, aligned with the odd rows and columns 1, 3, 5:

| Slot | Side | Line | Effect |
|---|---|---|---|
| 0, 1, 2 | top | column 1, 3, 5 | the column moves down by one cell |
| 3, 4, 5 | right | row 1, 3, 5 | the row moves left |
| 6, 7, 8 | bottom | column 1, 3, 5 | the column moves up by one cell |
| 9, 10, 11 | left | row 1, 3, 5 | the row moves right |

3. The tile enters from the slot and pushes the whole row or column by one cell. The tile pushed off the opposite edge **becomes the new spare**, keeping the orientation it had on the board and its treasure, if any.
4. **Pawns are carried along**: every pawn on the pushed row or column moves with its tile. A pawn standing on the ejected tile **comes back in on the opposite side**, onto the tile that was just inserted. This applies to every player's pawn, not only to the pusher's.
5. **No undoing**: a player may not insert into the slot opposite to the one used by the previous push, whoever made it. The slot opposite to `s` is `(s + 6) mod 12`: for example, after slot 0 (top, column 1), slot 6 (bottom, column 1) is forbidden. On the very first turn there is no ban, so 12 slots are legal; on every other turn there are 11.
6. Fixed tiles never move.

**Action encoding**: `action = slot × 4 + rot`, in the range 0…47. For straight tiles the rotations `r` and `r+2` give the same tile: they are different actions with the same effect.

### 3.2 Phase 2: MOVE
1. The player moves their pawn to **any reachable cell** through connected corridors. The path can be as long as needed.
2. Two adjacent cells are connected **only if both** are open on their shared side (for example E on the left cell and W on the right one).
3. **Staying put is always allowed**: your own cell is always reachable.
4. Pawns do not block each other: you can walk through an occupied cell and also stop on it.
5. A pawn never leaves the board by moving; it only does so by being pushed, as in 3.1.4.

**Action encoding**: `action = 48 + row × 7 + col`, in the range 48…96.

### 3.3 End of the turn
After the move the collection check runs (section 4), then the next player starts again with the PUSH phase.

---

## 4. Targets, collecting and winning
- Each player knows **only the top card** of their own deck: it is their **current target**.
- **Collecting**: if, **at the end of their own move**, the pawn stands on the tile holding the current target's treasure, the card is collected. The collected card becomes public and the target moves on to the next card in the deck.
  - You collect **only at the end of your own move**. Passing over the treasure along the way does not count.
  - If an opponent pushes you onto your treasure, you do not collect it right away. You collect it on your turn if you are still there at the end of your move, and you may simply stay put.
  - At most **one card per turn** can be collected.
  - Stopping on another player's treasure has no effect.
- A collected treasure is still drawn on its tile, but it is no longer anybody's target.
- If the target treasure is on the **spare tile**, it cannot be reached for now: that tile has to go back into the board first, for example with your own push.
- **Going home**: once all your cards are collected, your target becomes your **starting corner**.
- **Winning**: the **first** player to end their move on their own starting corner after collecting all their cards wins. The game ends immediately.

### 4.1 Turn limit (training only)
- If nobody wins within `max_turns` turns (400 by default in the environment, 200 in AlphaZero self-play, 10,000 in the play page), the game is **truncated**.
- With the `"progress"` setting (the default) the win is shared by the players with the highest fraction of cards collected. With the `"draw"` setting the game ends in a draw.

⚠ **Difference**: the real game has no turn limit; it only exists to avoid endless games between weak agents.

---

## 5. Hidden information (POMDP)
Every player **sees**:
- the whole board, the spare tile and every pawn;
- for each player, how many cards they have collected and how many are left;
- every card already collected, since collected cards are revealed;
- their own current card.

Every player **does not see**:
- the opponents' current targets;
- the future cards of every deck, including their own.

Alternative modes, for research only:
- `observability="full"`: the opponents' current targets are visible as well;
- `view_radius=k`: fog of war around your own pawn. This does not exist in the real game.

---

## 6. Rewards (RL only)
- **End of game, zero-sum**: +1 to the winner and −1/(N−1) to each other player.
- **Optional, to ease learning**: a bonus for every collected card (`treasure`) and shaping based on the distance to your own target (`distance_shaping`). Both are 0 by default in `RewardConfig`; the PPO script turns them on with 0.1 and 0.05.

---

## 7. Differences from the boxed game, in short
1. There is a turn limit, used only in training.
2. With fewer than 4 players all 24 cards are still used, split evenly, as in the basic rules.
3. Player 0 (Yellow) always starts, whereas the rulebook has the youngest player start.
4. Everything else follows the official rules and the components in the box: board, tiles, treasures, the push, pawns coming back in on the opposite side, the ban on undoing the previous push, collecting only at the end of the move, and going home.
