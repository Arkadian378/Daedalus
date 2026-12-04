"""Play Labyrinth against the agent in the browser (hot-seat), recording games.

    python -m labyrinth.play.server --agent mcts:runs/alphazero/best.pt:200
    # open http://127.0.0.1:8000   (use --host 0.0.0.0 to reach it from the LAN)

Seats can be humans, the trained agent, or the greedy / random baselines.
Humans share one screen: each one reveals their own treasure card on their
turn. With ``real_cards`` the treasure cards are the physical ones: one person shuffles
and deals them at the table and enters every stack, in order, before the first
move. After that the game runs as usual and the page shows a card only once it
has been captured.

Every game is saved after each move to ``--games-dir`` as JSON
(configuration, seed, every action with timestamp and thinking time, result),
so it can be replayed exactly (``examples/replay_game.py``) and analysed.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import uuid
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..agents import GreedyAgent, RandomAgent
from ..core import PHASE_MOVE
from ..env import LabyrinthEnv
from ..observation import ObservationConfig
from ..tiles import HOME, NUM_TREASURES, TREASURE_NAMES

_PAGE = Path(__file__).with_name("play.html")


def make_agent(spec: str, seed: int):
    """greedy | random | net:PATH | mcts:PATH[:SIMS]  (the last two need torch)."""
    if spec == "greedy":
        return GreedyAgent(seed)
    if spec == "random":
        return RandomAgent(seed)
    from train.evaluate import make_agent as make_learned
    return make_learned(spec, seed)


class Session:
    def __init__(self, seats: list[dict], agent_spec: str, games_dir: Path, seed: int | None = None,
                 agent_delay: float = 0.8, real_cards: bool = False):
        self.lock = threading.RLock()
        self.seats = seats
        self.seed = int(seed if seed is not None else np.random.default_rng().integers(1_000_000))
        self.env = LabyrinthEnv(num_players=len(seats), obs_config=ObservationConfig(), max_turns=10_000)
        self.env.reset(seed=self.seed)
        self.agents = {}
        for p, s in enumerate(seats):
            if s["kind"] != "human":
                spec = agent_spec if s["kind"] == "agent" else s["kind"]
                self.agents[p] = make_agent(spec, self.seed + p)
                s["spec"] = spec
        self.agent_delay = agent_delay
        self.real_cards = real_cards
        self.frames = []  # (id, seat, phase, action, board before the action) for animations and replays
        self.known = [0] * len(seats)  # real_cards: cards entered so far for each seat
        self.rng = np.random.default_rng(self.seed + 99)
        if real_cards:
            self._refill()
        self.thinking = False
        self.closed = False
        self.turn_started = time.time()
        self.id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
        self.path = games_dir / f"{self.id}.json"
        self.record = {"id": self.id, "started": datetime.now().isoformat(timespec="seconds"),
                       "seed": self.seed, "num_players": len(seats), "seats": seats,
                       "real_cards": real_cards,
                       "initial_state": self.env.state.to_dict(), "events": [], "result": None}
        self._save()
        threading.Thread(target=self._agent_loop, daemon=True).start()

    # ------------------------------------------------------------ cards
    def needs_card(self, p: int) -> bool:
        """real_cards: nobody moves until every stack has been entered."""
        s = self.env.state
        return self.real_cards and not s.done and any(k < len(d) for k, d in zip(self.known, s.decks))

    def _refill(self):
        """Fill the cards nobody has turned yet with the unused treasures (placeholders
        that keep the state a valid deal; no agent ever sees them as the truth)."""
        s = self.env.state
        used = {t for p in range(s.num_players) for t in s.decks[p][: self.known[p]]}
        pool = [int(t) for t in self.rng.permutation([t for t in range(NUM_TREASURES) if t not in used])]
        for p in range(s.num_players):
            k = self.known[p]
            s.decks[p] = s.decks[p][:k] + [pool.pop() for _ in range(len(s.decks[p]) - k)]

    def set_card(self, seat: int, card: int):
        with self.lock:
            s = self.env.state
            if not self.real_cards or self.known[seat] >= len(s.decks[seat]):
                raise ValueError("all of this player's cards have already been entered")
            if not 0 <= card < NUM_TREASURES:
                raise ValueError("unknown treasure")
            if any(card in s.decks[p][: self.known[p]] for p in range(s.num_players)):
                raise ValueError("this card has already been entered: check it and try again")
            s.decks[seat][self.known[seat]] = card
            self.known[seat] += 1
            self._refill()
            self.record["events"].append({"seat": seat, "who": self.seats[seat]["name"], "phase": "card",
                                          "index": self.known[seat] - 1, "card": int(card),
                                          "time": datetime.now().isoformat(timespec="milliseconds")})
            self.turn_started = time.time()
            self._save()

    def undo_card(self):
        """Take back the last card entered, as long as no move has been played."""
        with self.lock:
            ev = self.record["events"]
            if not ev or ev[-1]["phase"] != "card" or any(e["phase"] != "card" for e in ev):
                raise ValueError("cards can only be undone while dealing")
            self.known[ev.pop()["seat"]] -= 1
            self._refill()
            self._save()

    # ------------------------------------------------------------ actions
    def apply(self, seat: int, action: int, think_s: float):
        with self.lock:
            s = self.env.state
            if s.done:
                raise ValueError("game over")
            if seat != s.current:
                raise ValueError("not your turn")
            if self.needs_card(seat):
                raise ValueError("enter every player's cards first")
            if not s.legal_action_mask()[action]:
                raise ValueError("illegal action")
            phase = "shift" if s.phase == 0 else "move"
            before = {k: v for k, v in s.to_dict(reveal=False).items()
                      if k in ("board", "treasure", "spare", "spare_treasure", "pos", "last_slot", "current")}
            self.frames = (self.frames + [{"id": len(self.record["events"]), "seat": seat,
                                           "phase": phase, "action": int(action), "before": before}])[-6:]
            self.env.step(action)
            self.record["events"].append({
                "seat": seat, "who": self.seats[seat]["name"], "kind": self.seats[seat]["kind"],
                "phase": phase, "action": int(action), "think_s": round(think_s, 3),
                "time": datetime.now().isoformat(timespec="milliseconds"),
                "found_after": self.env.state.found.astype(int).tolist()})
            if self.env.state.done:
                w = self.env.state.winner
                self.record["result"] = {"winner": w, "winner_name": self.seats[w]["name"],
                                         "winner_kind": self.seats[w]["kind"], "turns": self.env.state.turn,
                                         "found": self.env.state.found.astype(int).tolist(),
                                         "decks": [d[: self.known[p]] for p, d in enumerate(self.env.state.decks)]
                                         if self.real_cards else self.env.state.decks,
                                         "ended": datetime.now().isoformat(timespec="seconds")}
            self.turn_started = time.time()
            self._save()

    def _agent_loop(self):
        while True:
            with self.lock:
                s = self.env.state
                if s.done or self.closed:
                    return
                p = s.current
                agent = self.agents.get(p)
                if agent is not None and self.needs_card(p):
                    agent = None  # wait until its card has been entered
                if agent is not None:
                    self.thinking = True
                    obs, snap = self.env.observe(p), s.clone()
            if agent is None:
                time.sleep(0.1)
                continue
            t = time.time()
            a = agent.act(obs, snap, p)
            think = time.time() - t
            time.sleep(max(0.0, self.agent_delay - think))
            self.apply(p, a, think)
            with self.lock:
                self.thinking = False

    def _save(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.record, indent=1))
        tmp.replace(self.path)

    # --------------------------------------------------------------- view
    def view(self, reveal: int | None):
        with self.lock:
            s = self.env.state
            d = s.to_dict(reveal=False)
            d["seats"] = [{"name": x["name"], "kind": x["kind"]} for x in self.seats]
            d["real_cards"] = self.real_cards
            d["need_card"] = s.current if self.needs_card(s.current) else None
            dealing = self.real_cards and not any(e["phase"] != "card" for e in self.record["events"]) \
                and any(k < len(dk) for k, dk in zip(self.known, s.decks))
            d["dealing"] = None
            if dealing:  # only the person dealing looks at the screen now
                p = next(i for i, (k, dk) in enumerate(zip(self.known, s.decks)) if k < len(dk))
                d["dealing"] = {"seat": p, "index": self.known[p], "size": len(s.decks[p]),
                                "entered": [s.decks[q][: self.known[q]] for q in range(s.num_players)]}
            d["collected_by"] = [[int(t) for t in s.decks[p][: int(s.found[p])]] for p in range(s.num_players)]
            d["going_home"] = [s.remaining(p) == 0 for p in range(s.num_players)]
            d["thinking"] = self.thinking
            d["game_id"] = self.id
            d["reachable"] = s.reachable().astype(int).tolist() if s.phase == PHASE_MOVE and not s.done else None
            d["my_target"] = None
            human_turn = self.seats[s.current]["kind"] == "human"
            if reveal is not None and not self.real_cards and reveal == s.current and human_turn and not s.done:
                t = s.target(reveal)
                d["my_target"] = {"id": int(t), "name": "home" if t == HOME else TREASURE_NAMES[t]}
            if s.done:  # reveal everything at the end
                d["decks"] = self.record["result"]["decks"]
            d["log"] = self.record["events"][-8:]
            d["frames"] = self.frames
            return d


class PlayApp:
    """HTTP routes of the game page, usable on their own (``main``) or inside the hub."""

    def __init__(self, agent: str, games_dir: Path, agent_delay: float = 0.8):
        self.agent, self.games_dir, self.agent_delay = agent, Path(games_dir), agent_delay
        self.games_dir.mkdir(parents=True, exist_ok=True)
        self.session: Session | None = None

    def page(self) -> bytes:
        return _PAGE.read_bytes()

    def get(self, path: str, q: dict):
        """Returns (status, json-able body) or None if the path is not ours."""
        if path == "/api/state":
            sess = self.session
            if sess is None:
                return 200, {"game": None, "agent": self.agent}
            reveal = int(q["reveal"][0]) if "reveal" in q else None
            return 200, {"game": sess.view(reveal), "agent": self.agent}
        if path == "/api/meta":
            return 200, {"treasure_names": TREASURE_NAMES, "agent": self.agent}
        return None

    def post(self, path: str, body: dict):
        try:
            if path == "/api/new":
                seats = [{"name": str(s.get("name") or f"P{i}")[:24], "kind": s["kind"]}
                         for i, s in enumerate(body["seats"])]
                if not 2 <= len(seats) <= 4 or any(s["kind"] not in ("human", "agent", "greedy", "random")
                                                  for s in seats):
                    raise ValueError("2-4 seats of kind human/agent/greedy/random")
                if self.session is not None:
                    self.session.closed = True
                self.session = Session(seats, self.agent, self.games_dir, body.get("seed"), self.agent_delay,
                                       bool(body.get("real_cards")))
                return 200, {"ok": True, "id": self.session.id}
            if path == "/api/card":
                self.session.set_card(int(body["seat"]), int(body["card"]))
                return 200, {"ok": True}
            if path == "/api/undo_card":
                self.session.undo_card()
                return 200, {"ok": True}
            if path == "/api/action":
                sess = self.session
                sess.apply(int(body["seat"]), int(body["action"]), time.time() - sess.turn_started)
                return 200, {"ok": True}
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            return 400, {"error": str(e)}
        return None

    def status(self) -> dict:
        s = self.session
        if s is None:
            return {"agent": self.agent, "game": None}
        st = s.env.state
        return {"agent": self.agent, "game": {"id": s.id, "turn": int(st.turn), "over": bool(st.done),
                                              "seats": [x["name"] for x in s.seats]}}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", default="greedy", help="spec of the 'IA' seats: greedy | net:PATH | mcts:PATH:SIMS")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--games-dir", default="games")
    ap.add_argument("--agent-delay", type=float, default=0.8, help="minimum seconds per agent decision")
    args = ap.parse_args(argv)
    app = PlayApp(args.agent, Path(args.games_dir), args.agent_delay)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            if not isinstance(body, bytes):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send(200, app.page(), "text/html; charset=utf-8")
            out = app.get(url.path, parse_qs(url.query))
            self._send(*(out or (404, {"error": "not found"})))

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return self._send(400, {"error": "bad json"})
            out = app.post(urlparse(self.path).path, body)
            self._send(*(out or (404, {"error": "not found"})))

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[play] agent = {args.agent}\n[play] open http://{args.host}:{args.port}  (games saved in {args.games_dir}/)")
    srv.serve_forever()


if __name__ == "__main__":
    main()
