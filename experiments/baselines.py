"""Extra agents for the reviewer experiments (no change to ``labyrinth/`` or ``train/``).

* :class:`HeuristicMCTS` / :class:`HeuristicMCTSAgent` -- the *same* IS-MCTS as
  RAVEN (single-observer tree, max^n backups, batched shift expansion, PUCT,
  tree reuse) with the network removed: a hand-written prior (uniform over
  insertions, distance-to-target over moves) and a hand-written value function, optionally after a short rollout. It
  isolates how much of RAVEN's strength comes from the search alone.
* :class:`JointMCTS` -- RAVEN with Algorithm 1 replaced by *exact* joint
  sampling of the opponents' current targets: P(g_1..g_k) proportional to
  prod_j b_j(g_j) restricted to distinct unseen treasures, instead of the
  sequential draw (opponent after opponent, removing the treasures already
  drawn), which only approximates that distribution.
* :class:`DefensiveGreedyAgent` -- greedy for itself, but among the insertions
  it trades a little of its own progress for hurting the opponents: with partial
  information it minimises their mobility (size of the region their pawns can
  reach); with ``oracle=True`` (full-observability regime) it pushes their
  *true* current targets away from them.
"""
from __future__ import annotations

import numpy as np

from labyrinth.agents import GreedyAgent
from labyrinth.core import NUM_SHIFT_ACTIONS, PHASE_SHIFT, GameState, encode_move, encode_shift
from labyrinth.tiles import HOME, NUM_TREASURES, canonical_rotations, rotate

# --------------------------------------------------------------------------
# hand-written value function
# --------------------------------------------------------------------------


def closeness(s: GameState, p: int, reach: np.ndarray | None = None) -> float:
    """How close player p is to collecting its current target, in [0, 1]:
    1 if reachable now, 1/(2+d) with d the Manhattan distance from the closest
    reachable cell otherwise, 0 if the target sits on the spare tile."""
    tgt = s.target_location(p)
    if tgt is None:
        return 0.0
    reach = s.reachable(p) if reach is None else reach
    if reach[tgt]:
        return 1.0
    cells = np.argwhere(reach)
    d = int(np.min(np.abs(cells[:, 0] - tgt[0]) + np.abs(cells[:, 1] - tgt[1])))
    return 1.0 / (2.0 + d)


def heuristic_value(s: GameState, beta: float = 1.5, w_close: float = 0.6) -> np.ndarray:
    """Value vector (absolute seats) on the scale of ``train.data.outcome_vector``.

    Each seat gets a score = cards found + w_close * closeness to its current
    target (the target of the *determinised* world being simulated), +0.5 when
    it only has to go home; the scores become win probabilities with a softmax
    of inverse temperature beta, then the zero-sum outcome scale
    (+1 winner, -1/(N-1) the others)."""
    n = s.num_players
    if s.done:
        w = np.eye(n)[s.winner]
    else:
        sc = np.array([float(s.found[p]) + w_close * closeness(s, p)
                       + (0.5 if s.found[p] >= len(s.decks[p]) else 0.0) for p in range(n)])
        z = np.exp(beta * (sc - sc.max()))
        w = z / z.sum()
    return (w - (1 - w) / (n - 1)).astype(np.float32)


def _rollout_action(s: GameState, rng: np.random.Generator) -> int:
    """Cheap playout policy: random legal insertion, then greedy move (closest cell)."""
    if s.phase == PHASE_SHIFT:
        slot = int(rng.choice(s.legal_slots()))
        return encode_shift(slot, int(rng.integers(4)))
    reach = s.reachable()
    cells = np.argwhere(reach)
    tgt = s.target_location(s.current)
    if tgt is None:
        k = int(rng.integers(len(cells)))
    else:
        d = np.abs(cells[:, 0] - tgt[0]) + np.abs(cells[:, 1] - tgt[1])
        best = np.flatnonzero(d == d.min())
        k = int(best[int(rng.integers(len(best)))])
    return encode_move(int(cells[k][0]), int(cells[k][1]))


# --------------------------------------------------------------------------
# search without network
# --------------------------------------------------------------------------


def _make_heuristic_mcts():
    from train.mcts import MCTS

    class HeuristicMCTS(MCTS):
        """RAVEN's search with the network replaced by a hand-written prior
        (see :meth:`_prior`) and :func:`heuristic_value` (after ``rollout``
        playout turns, if > 0).
        Uniform determinisation (no learned belief); ``oracle=True`` samples
        the opponents' true current targets (full-observability regime)."""

        def __init__(self, sims: int = 128, rollout: int = 0, oracle: bool = False, seed=None,
                     max_turns: int = 400, heuristic_prior: bool = True, **kw):
            super().__init__(None, sims=sims, seed=seed, max_turns=max_turns, belief=False, **kw)
            self.rollout, self.oracle, self.heuristic_prior = rollout, oracle, heuristic_prior
            self.belief = oracle  # determinize() uses the one-hot "beliefs" below only for the oracle

        def opponent_beliefs(self, s, player):
            out, n = {}, s.num_players
            for i in range(1, n):
                p = (player + i) % n
                t = s.target(p)
                if 0 <= t < NUM_TREASURES:
                    v = np.zeros(NUM_TREASURES)
                    v[t] = 1.0
                    out[p] = v
            return out

        def _leaf_value(self, s: GameState) -> np.ndarray:
            if self.rollout > 0 and not s.done:
                s = s.clone()
                end = s.turn + self.rollout
                while not s.done and s.turn < min(end, self.max_turns):
                    s.step(_rollout_action(s, self.rng))
            return heuristic_value(s)

        def _prior(self, s: GameState, mask: np.ndarray) -> np.ndarray:
            """Uniform over the insertions (every insertion is evaluated anyway by the
            batched shift expansion); over the moves, a soft preference for the cells
            closest to the mover's target (in the determinised world), the target
            cell itself 20x more likely. With ``heuristic_prior=False``: uniform."""
            prior = mask.astype(np.float32)
            tgt = s.target_location(s.current) if s.phase != PHASE_SHIFT else None
            if self.heuristic_prior and tgt is not None:
                cells = np.flatnonzero(mask[NUM_SHIFT_ACTIONS:])
                r, c = cells // 7, cells % 7
                d = np.abs(r - tgt[0]) + np.abs(c - tgt[1])
                w = np.exp(-0.7 * d) * np.where(d == 0, 20.0, 1.0)
                prior[NUM_SHIFT_ACTIONS + cells] = w
            return prior / max(prior.sum(), 1e-12)

        def evaluate_batch(self, states):
            out = []
            for s in states:
                mask = s.legal_action_mask()
                out.append((mask, self._prior(s, mask), self._leaf_value(s)))
            return out

    return HeuristicMCTS


class HeuristicMCTSAgent:
    """``MCTSAgent`` interface on top of :class:`HeuristicMCTS` (same tree reuse)."""

    def __new__(cls, sims: int = 128, rollout: int = 0, oracle: bool = False, seed=None, max_turns: int = 400,
                heuristic_prior: bool = True):
        from train.mcts import MCTSAgent
        ag = MCTSAgent.__new__(MCTSAgent)
        MCTSAgent.__init__(ag, None, sims=1, seed=seed, max_turns=max_turns, belief=False)
        ag.mcts = _make_heuristic_mcts()(sims=sims, rollout=rollout, oracle=oracle, seed=seed, max_turns=max_turns,
                                          heuristic_prior=heuristic_prior)
        ag.name = f"ismcts{sims}"
        return ag


# --------------------------------------------------------------------------
# exact joint sampling of the opponents' current targets (ablation of Alg. 1)
# --------------------------------------------------------------------------


def joint_target_distribution(unseen: list[int], probs: list[np.ndarray]) -> np.ndarray:
    """Exact P(g_1..g_k) proportional to prod_j b_j(g_j) * 1[all distinct], over
    ``unseen`` (k = len(probs) <= 3). Returns an array of shape (m,)*k."""
    m, k = len(unseen), len(probs)
    W = np.ones((m,) * k)
    for j, b in enumerate(probs):
        shape = [1] * k
        shape[j] = m
        W = W * np.maximum(np.asarray(b, np.float64)[unseen], 0.0).reshape(shape)
    idx = np.indices((m,) * k)
    for a in range(k):
        for c in range(a + 1, k):
            W[idx[a] == idx[c]] = 0.0
    tot = W.sum()
    return W / tot if tot > 0 else W


def sequential_target_distribution(unseen: list[int], probs: list[np.ndarray]) -> np.ndarray:
    """Exact distribution of the *sequential* draw of Algorithm 1 (same layout)."""
    m, k = len(unseen), len(probs)
    B = [np.maximum(np.asarray(b, np.float64)[unseen], 0.0) for b in probs]
    out = np.zeros((m,) * k)
    for tup in np.ndindex(*(m,) * k):
        if len(set(tup)) < k:
            continue
        p, used = 1.0, []
        for j, t in enumerate(tup):
            w = B[j].copy()
            w[used] = 0.0
            if w.sum() <= 0:
                p = 0.0
                break
            p *= w[t] / w.sum()
            used.append(t)
        out[tup] = p
    return out


def determinize_joint(s0: GameState, player: int, rng: np.random.Generator,
                      target_probs: dict[int, np.ndarray] | None, cache: dict) -> GameState:
    """Same as ``GameState.determinize`` (Algorithm 1) but the opponents' current
    targets are drawn *jointly* from the exact constrained distribution. The
    distribution depends only on the observer's information, so it is computed
    once per search and cached in ``cache``."""
    s = s0.clone()
    known = set(s.collected_treasures())
    own_t = s.target(player)
    if own_t != HOME:
        known.add(own_t)
    unseen = [t for t in range(NUM_TREASURES) if t not in known]
    opps = [p for p in (target_probs or {}) if p != player and s.found[p] < len(s.decks[p])]
    current = {}
    if opps:
        if "cdf" not in cache:
            J = joint_target_distribution(unseen, [target_probs[p] for p in opps])
            cache["cdf"] = np.cumsum(J.reshape(-1)) if J.sum() > 0 else None
        cdf = cache["cdf"]
        if cdf is not None:
            flat = int(min(np.searchsorted(cdf, rng.random() * cdf[-1], side="right"), len(cdf) - 1))
            tup = np.unravel_index(flat, (len(unseen),) * len(opps))
            current = {p: int(unseen[int(i)]) for p, i in zip(opps, tup)}
        else:  # degenerate belief: fall back to the sequential draw
            return s0.determinize(player, rng, target_probs)
    pool = [t for t in unseen if t not in current.values()]
    pool = list(rng.permutation(pool))
    for p in range(s.num_players):
        k = int(s.found[p])
        head = s.decks[p][:k + 1] if p == player else s.decks[p][:k]
        if p in current:
            head = head + [current[p]]
        need = len(s.decks[p]) - len(head)
        s.decks[p] = head + [int(x) for x in pool[:need]]
        pool = pool[need:]
    return s


def joint_mcts_class():
    from train.data import outcome_vector
    from train.mcts import MCTS

    class JointMCTS(MCTS):
        """RAVEN's search with exact joint sampling of the opponents' targets."""

        def search(self, state, add_noise=False, root=None):
            self._joint_cache = {}
            return super().search(state, add_noise=add_noise, root=root)

        def _simulate(self, root, add_noise=False, first=None):
            # identical to MCTS._simulate except for the determinisation call
            base, observer = self._base, self._observer
            if self.determinize:
                s = (determinize_joint(base, observer, self.rng, self._beliefs, self._joint_cache)
                     if self._beliefs else base.determinize(observer, self.rng, None))
            else:
                s = base.clone()
            node, path = root, [root]
            while node.children is not None and not s.done and s.turn < self.max_turns:
                if node is root and first is not None:
                    a, node = first, root.children[first]
                else:
                    a, node = self._select(node)
                s.step(a)
                path.append(node)
            if s.done or s.turn >= self.max_turns:
                value = outcome_vector(s)[: s.num_players]
            else:
                mask, prior, value = self.evaluate(s)
                node.v0 = value
                self._expand(node, s, mask, prior, noise=node is root and add_noise and self.root_mode == "puct")
                if self.expand_shifts and s.phase == 0:
                    value = self._expand_shift_children(node, s)
            for n in path:
                n.N += 1
                n.W = value.astype(np.float64) if n.W is None else n.W + value

    return JointMCTS


# --------------------------------------------------------------------------
# a second scripted opponent
# --------------------------------------------------------------------------


class DefensiveGreedyAgent(GreedyAgent):
    """Greedy for itself, defensive with its insertion.

    Shift score = (greedy score of the best move after the insertion)
                  - lam * threat(opponents after the insertion),
    in the greedy's units (one Manhattan step = 1, reaching the target = 100,
    so reaching its own target always wins over defence).

    * partial information (default): threat = mean over the opponents with
      cards left of 10 * |region reachable by their pawn| / 49 -- it boxes them in.
    * ``oracle=True`` (full-observability regime): threat = mean of
      10 * closeness(opponent, its true current target) -- it pushes their real
      target out of reach.

    Moves exactly like greedy."""

    name = "defensive_greedy"

    def __init__(self, seed: int | None = None, lam: float = 0.3, oracle: bool = False):
        super().__init__(seed)
        self.lam, self.oracle = lam, oracle

    def _threat(self, s: GameState, player: int) -> float:
        n = s.num_players
        opps = [q for q in range(n) if q != player]
        if not opps:
            return 0.0
        vals = []
        for q in opps:
            reach = s.reachable(q)
            vals.append(10.0 * (closeness(s, q, reach) if self.oracle else reach.sum() / 49.0))
        return float(np.mean(vals))

    def best_actions(self, state: GameState, player: int | None = None) -> list[int]:
        player = state.current if player is None else player
        if state.phase != PHASE_SHIFT:
            return super().best_actions(state, player)
        best, best_score = [], -np.inf
        for slot in state.legal_slots():
            for rot in canonical_rotations(state.spare):
                s2 = state.clone()
                s2.apply_shift(slot, rot)
                score = self._move_scores(s2, player)[0].max() - self.lam * self._threat(s2, player)
                if score > best_score + 1e-9:
                    best, best_score = [(slot, rot)], score
                elif abs(score - best_score) <= 1e-9:
                    best.append((slot, rot))
        same = {r: [k for k in range(4) if rotate(state.spare, k) == rotate(state.spare, r)] for r in range(4)}
        return sorted({encode_shift(slot, k) for slot, rot in best for k in same[rot]})


__all__ = ["heuristic_value", "closeness", "HeuristicMCTSAgent", "joint_target_distribution",
           "sequential_target_distribution", "determinize_joint", "joint_mcts_class", "DefensiveGreedyAgent"]
