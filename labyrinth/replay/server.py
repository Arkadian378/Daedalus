"""Replay recorded Labyrinth games in the browser, with the look of the game page.

    python -m labyrinth.replay.server                    # games in ./games
    python -m labyrinth.replay.server --games-dir games --port 8001
    python -m labyrinth.replay.server games/20261204-132200-26b58c.json
    # open http://127.0.0.1:8001   (use --host 0.0.0.0 to watch from the LAN)

The page lists the games saved by ``labyrinth.play.server`` (a game still being
played can be followed live) and also opens any game file dropped on it. Every
position is rebuilt here with the rules engine (``labyrinth/replay/game.py``).
Standard library + numpy only.
"""
from __future__ import annotations

import argparse
import json
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .game import rebuild, summary

_PAGE = Path(__file__).with_name("replay.html")


class Library:
    """Game files of one folder, with summaries cached by (mtime, size)."""

    def __init__(self, folder: Path, extra: list[Path]):
        self.folder, self.extra = folder, extra
        self._cache: dict[Path, tuple] = {}

    def files(self) -> list[Path]:
        out = list(self.extra)
        if self.folder.is_dir():
            out += [p for p in self.folder.glob("*.json") if p not in self.extra]
        return out

    def find(self, gid: str) -> Path | None:
        return next((p for p in self.files() if p.stem == gid), None)  # never a raw path from the URL

    def listing(self) -> list[dict]:
        out = []
        for p in self.files():
            try:
                st = p.stat()
                key = (st.st_mtime, st.st_size)
                hit = self._cache.get(p)
                if not hit or hit[0] != key:
                    hit = (key, summary(p))
                    self._cache[p] = hit
                out.append(dict(hit[1], mtime=st.st_mtime))
            except (OSError, ValueError, KeyError, TypeError):
                continue  # half-written or foreign file
        out.sort(key=lambda g: g["mtime"], reverse=True)
        return out


class ReplayApp:
    """HTTP routes of the replay page, usable on their own (``main``) or inside the hub."""

    def __init__(self, games_dir: Path, files: list[Path] | None = None):
        self.games_dir = Path(games_dir)
        self.lib = Library(self.games_dir, [Path(f).resolve() for f in (files or [])])
        self.first = Path(files[0]).stem if files else None

    def page(self) -> bytes:
        return _PAGE.read_bytes()

    def get(self, path: str, q: dict):
        try:
            if path == "/api/games":
                return 200, {"games": self.lib.listing(), "folder": str(self.games_dir.resolve()), "open": self.first}
            if path == "/api/game":
                f = self.lib.find(q.get("id", [""])[0])
                if f is None:
                    return 404, {"error": "game not found"}
                mtime = f.stat().st_mtime
                if "since" in q and float(q["since"][0]) >= mtime:
                    return 200, {"unchanged": True}
                out = rebuild(json.loads(f.read_text(encoding="utf-8")))
                out["mtime"] = mtime
                return 200, out
        except (OSError, ValueError, KeyError, TypeError) as e:
            return 400, {"error": f"cannot read the game: {e}"}
        return None

    def post_raw(self, path: str, raw: bytes):
        if path != "/api/load":
            return None
        try:
            if len(raw) > 50_000_000:
                raise ValueError("file too large")
            out = rebuild(json.loads(raw.decode("utf-8")))
            out["mtime"] = None
            return 200, out
        except (ValueError, KeyError, TypeError, IndexError) as e:
            return 400, {"error": f"not a Labyrinth game file ({e})"}

    def status(self) -> dict:
        games = self.lib.listing()
        return {"count": len(games), "live": sum(g["live"] for g in games)}


def lan_addresses() -> list[str]:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))  # no packet is sent: it only picks the LAN interface
        ip = s.getsockname()[0]
        s.close()
        return [ip]
    except OSError:
        return []


def main(argv=None):
    ap = argparse.ArgumentParser(description="Replay recorded Labyrinth games in the browser")
    ap.add_argument("files", nargs="*", help="game files to list first (optional)")
    ap.add_argument("--games-dir", default="games", help="folder with the games saved by labyrinth.play.server")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other devices on the LAN")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args(argv)
    app = ReplayApp(Path(args.games_dir), args.files)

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
            self._send(*(app.get(url.path, parse_qs(url.query)) or (404, {"error": "not found"})))

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            self._send(*(app.post_raw(urlparse(self.path).path, self.rfile.read(n)) or (404, {"error": "not found"})))

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[replay] games from {Path(args.games_dir).resolve()}")
    print(f"[replay] open http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        for ip in lan_addresses():
            print(f"[replay] from another device: http://{ip}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[replay] bye")


if __name__ == "__main__":
    main()
