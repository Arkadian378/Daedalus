"""RAVEN hub: one server and one menu for playing, replays and training.

    python -m labyrinth.hub --agent mcts:runs/az2/latest.pt:128
    python -m labyrinth.hub --agent mcts:runs/az2/latest.pt:128 --host 0.0.0.0   # also from the laptop

    /          menu
    /play      play against RAVEN (labyrinth.play)
    /replay    replays of the saved games (labyrinth.replay)
    /live      training: start / stop AlphaZero, watch its games and metrics

The pages keep working on their own servers too (``python -m labyrinth.play.server`` ...).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlparse

from ..play.server import PlayApp
from ..replay.server import ReplayApp, lan_addresses

_HERE = Path(__file__).parent
_PAGES = {
    "/": _HERE / "home.html",
    "/play": _HERE.parent / "play" / "play.html",
    "/replay": _HERE.parent / "replay" / "replay.html",
    "/live": _HERE.parent / "viewer" / "index.html",
}
_WIN = os.name == "nt"

# the fields the training form can set, with their flag and type
TRAIN_FIELDS = {
    "init": ("--init", str), "out": ("--out", str), "iterations": ("--iterations", int),
    "games_per_iter": ("--games-per-iter", int), "sims": ("--sims", int), "fast_sims": ("--fast-sims", int),
    "full_prob": ("--full-prob", float), "reuse": ("--reuse", float), "lr": ("--lr", float),
    "lr_final": ("--lr-final", float), "win_discount": ("--win-discount", float), "workers": ("--workers", int),
    "eval_every": ("--eval-every", int),
}


class TrainApp:
    """Starts ``train.alphazero`` in the background and serves its log, metrics and live games."""

    def __init__(self, live_port: int, runs_dir: Path):
        self.live_port, self.runs_dir = live_port, Path(runs_dir)
        self.proc: subprocess.Popen | None = None
        self.out: Path | None = None       # run folder shown in the page
        self.log_path: Path | None = None
        self.started = None
        self.stop_requested = None
        self.cmd = ""
        self.lock = threading.Lock()
        # show the most recent run (also one started from a terminal) until another is chosen
        recent = [d for d in self.runs_dir.glob("*/metrics.jsonl")] if self.runs_dir.is_dir() else []
        if recent:
            self.out = max(recent, key=lambda f: f.stat().st_mtime).parent
            if (self.out / "hub_train.log").exists():
                self.log_path = self.out / "hub_train.log"

    # ------------------------------------------------------------- process
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self, form: dict) -> dict:
        with self.lock:
            if self.running():
                raise ValueError("a training run is already going: stop it first")
            argv = []
            for key, (flag, typ) in TRAIN_FIELDS.items():
                v = form.get(key)
                if v is None or str(v).strip() == "":
                    continue
                argv += [flag, str(typ(v))]
            if "--init" not in argv:
                raise ValueError("choose the starting checkpoint (init)")
            if form.get("resume"):
                argv.append("--resume")
            if form.get("cpu_selfplay"):
                argv += ["--selfplay-device", "cpu"]
            argv += shlex.split(form.get("extra") or "", posix=not _WIN)
            argv += ["--live", "--host", "127.0.0.1", "--port", str(self.live_port)]
            out = Path(dict(zip(argv[::2], argv[1::2])).get("--out", "runs/alphazero"))
            out.mkdir(parents=True, exist_ok=True)
            self.log_path = out / "hub_train.log"
            log = open(self.log_path, "a", encoding="utf-8")
            log.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} started from the hub =====\n")
            log.flush()
            cmd = [sys.executable, "-u", "-m", "labyrinth.hub.trainer", *argv]
            kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if _WIN else {"start_new_session": True}
            env = dict(os.environ, PYTHONIOENCODING="utf-8")
            self.proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         env=env, **kw)
            log.close()
            self.out, self.started, self.stop_requested = out, time.time(), None
            self.cmd = "python -m train.alphazero " + " ".join(shlex.quote(a) if not _WIN else a for a in argv)
            return {"ok": True, "pid": self.proc.pid}

    def stop(self, force: bool = False) -> dict:
        with self.lock:
            if not self.running():
                return {"ok": True, "running": False}
            p = self.proc
            if force:
                if _WIN:  # the workers too
                    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
                else:
                    os.killpg(p.pid, signal.SIGKILL)
            else:   # same as Ctrl+C: the iteration in progress is dropped, the saved ones stay
                if _WIN:
                    p.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    os.killpg(p.pid, signal.SIGINT)
                self.stop_requested = time.time()
            return {"ok": True}

    # -------------------------------------------------------------- views
    def runs(self) -> list[dict]:
        out = []
        if self.runs_dir.is_dir():
            for d in sorted(self.runs_dir.iterdir()):
                if d.is_dir() and ((d / "latest.pt").exists() or (d / "metrics.jsonl").exists()):
                    out.append({"path": str(d).replace("\\", "/"), "latest": (d / "latest.pt").exists(),
                                "best": (d / "best.pt").exists(), "iterations": len(self._rows(d))})
        ck = Path("checkpoints")
        files = [str(p).replace("\\", "/") for p in sorted(ck.glob("*.pt"))] if ck.is_dir() else []
        return out + [{"path": f, "file": True} for f in files]

    @staticmethod
    def _rows(folder: Path) -> list[dict]:
        f = folder / "metrics.jsonl"
        rows = []
        if f.exists():
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
        return rows

    def watch(self, folder: str) -> dict:
        p = Path(folder)
        if not p.is_dir():
            raise ValueError(f"folder not found: {folder}")
        with self.lock:
            if self.running():
                raise ValueError("a run started here is going: its folder is the one shown")
            self.out, self.log_path = p, (p / "hub_train.log" if (p / "hub_train.log").exists() else None)
        return {"ok": True}

    def status(self) -> dict:
        rows = self._rows(self.out) if self.out else []
        last = rows[-1] if rows else None
        rc = None if self.proc is None else self.proc.poll()
        return {"running": self.running(), "returncode": rc, "out": str(self.out).replace("\\", "/") if self.out else None,
                "started": self.started, "stopping": bool(self.stop_requested and self.running()),
                "stopping_for": time.time() - self.stop_requested if self.stop_requested else None,
                "cmd": self.cmd, "iterations_done": len(rows), "last": last}

    def log_tail(self, n: int = 120) -> str:
        if not self.log_path or not self.log_path.exists():
            return ""
        with open(self.log_path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 60_000))
            return "\n".join(f.read().decode("utf-8", errors="replace").splitlines()[-n:])

    def metrics(self, since: int) -> dict:
        if self.out is not None:
            by_it = {}  # a run restarted in the same folder repeats iterations: the last row wins
            for i, r in enumerate(self._rows(self.out)):
                by_it[r.get("iteration", i + 1)] = r
            out = [{"step": it, **{k: v for k, v in r.items() if k not in ("iteration", "time") and isinstance(v, (int, float))
                                   and not isinstance(v, bool) and v == v}} for it, r in sorted(by_it.items())]
            return {"metrics": out, "next": len(out), "replace": True}
        return self._proxy("/metrics", {"since": since}) or {"metrics": [], "next": since}

    def _proxy(self, path: str, q: dict):
        try:
            url = f"http://127.0.0.1:{self.live_port}{path}?{urlencode(q)}"
            with urllib.request.urlopen(url, timeout=1.5) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def get(self, path: str, q: dict):
        try:
            if path == "/frames":
                return 200, self._proxy("/frames", {"since": q.get("since", ["0"])[0]}) or {"frames": [], "latest": 0, "offline": True}
            if path == "/meta":
                return 200, self._proxy("/meta", {}) or {}
            if path == "/metrics":
                return 200, self.metrics(int(q.get("since", ["0"])[0]))
            if path == "/api/train/status":
                return 200, self.status()
            if path == "/api/train/log":
                return 200, {"log": self.log_tail()}
            if path == "/api/train/runs":
                return 200, {"runs": self.runs()}
        except (OSError, ValueError) as e:
            return 400, {"error": str(e)}
        return None

    def post(self, path: str, body: dict):
        try:
            if path == "/api/train/start":
                return 200, self.start(body)
            if path == "/api/train/stop":
                return 200, self.stop(bool(body.get("force")))
            if path == "/api/train/watch":
                return 200, self.watch(str(body.get("folder", "")))
        except (OSError, ValueError, TypeError) as e:
            return 400, {"error": str(e)}
        return None


def main(argv=None):
    ap = argparse.ArgumentParser(description="RAVEN hub: play, replays and training in one place")
    ap.add_argument("--agent", default="greedy", help="RAVEN seats in the game: greedy | net:PATH | mcts:PATH:SIMS")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to open it from other devices on the LAN")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--games-dir", default="games")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--agent-delay", type=float, default=0.8)
    ap.add_argument("--live-port", type=int, default=8765, help="port of the training's own live viewer (internal)")
    args = ap.parse_args(argv)
    play = PlayApp(args.agent, Path(args.games_dir), args.agent_delay)
    replay = ReplayApp(Path(args.games_dir))
    train = TrainApp(args.live_port, Path(args.runs_dir))
    lan = lan_addresses() if args.host == "0.0.0.0" else []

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
            path, q = url.path.rstrip("/") or "/", parse_qs(url.query)
            if path in _PAGES:
                return self._send(200, _PAGES[path].read_bytes(), "text/html; charset=utf-8")
            if path in ("/logo.svg", "/favicon.svg", "/favicon.ico"):
                return self._send(200, (_HERE / "logo.svg").read_bytes(), "image/svg+xml")
            if path == "/api/hub":
                return self._send(200, {"hub": True, "play": play.status(), "replay": replay.status(),
                                        "train": train.status(), "lan": [f"http://{ip}:{args.port}" for ip in lan]})
            for app in (play, replay, train):
                out = app.get(path, q)
                if out:
                    return self._send(*out)
            self._send(404, {"error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            out = replay.post_raw(path, raw)
            if out is None:
                try:
                    body = json.loads(raw or b"{}")
                except ValueError:
                    return self._send(400, {"error": "bad json"})
                out = play.post(path, body) or train.post(path, body)
            self._send(*(out or (404, {"error": "not found"})))

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[raven] open http://127.0.0.1:{args.port}")
    for u in lan:  # noqa
        print(f"[raven] from another device: http://{u}:{args.port}")
    print(f"[raven] agent = {args.agent} · games in {Path(args.games_dir).resolve()}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        if train.running():
            print("\n[raven] stopping the training started here (as with Ctrl+C)…")
            train.stop()
            try:
                train.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                train.stop(force=True)
        print("[raven] bye")


if __name__ == "__main__":
    main()
