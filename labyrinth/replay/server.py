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


def _lan_addresses() -> list[str]:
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
    lib = Library(Path(args.games_dir), [Path(f).resolve() for f in args.files])
    first = Path(args.files[0]).stem if args.files else None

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
            q = parse_qs(url.query)
            try:
                if url.path in ("/", "/index.html"):
                    return self._send(200, _PAGE.read_bytes(), "text/html; charset=utf-8")
                if url.path == "/api/games":
                    return self._send(200, {"games": lib.listing(), "folder": str(Path(args.games_dir).resolve()),
                                            "open": first})
                if url.path == "/api/game":
                    path = lib.find(q.get("id", [""])[0])
                    if path is None:
                        return self._send(404, {"error": "game not found"})
                    mtime = path.stat().st_mtime
                    if "since" in q and float(q["since"][0]) >= mtime:
                        return self._send(200, {"unchanged": True})
                    out = rebuild(json.loads(path.read_text(encoding="utf-8")))
                    out["mtime"] = mtime
                    return self._send(200, out)
                self._send(404, {"error": "not found"})
            except (OSError, ValueError, KeyError, TypeError) as e:
                self._send(400, {"error": f"cannot read the game: {e}"})

        def do_POST(self):
            if self.path != "/api/load":
                return self._send(404, {"error": "not found"})
            try:
                n = int(self.headers.get("Content-Length", 0))
                if n > 50_000_000:
                    raise ValueError("file too large")
                out = rebuild(json.loads(self.rfile.read(n).decode("utf-8")))
                out["mtime"] = None
                self._send(200, out)
            except (ValueError, KeyError, TypeError, IndexError) as e:
                self._send(400, {"error": f"not a Labyrinth game file ({e})"})

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"[replay] games from {Path(args.games_dir).resolve()}")
    print(f"[replay] open http://127.0.0.1:{args.port}")
    if args.host == "0.0.0.0":
        for ip in _lan_addresses():
            print(f"[replay] from another device: http://{ip}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[replay] bye")


if __name__ == "__main__":
    main()
