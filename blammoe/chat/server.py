"""HTTP + Server-Sent-Events front end for the live NemoQwen / Qwenotron chat (stdlib only).

Endpoints (JSON unless noted):
- ``GET /``                  the single-page UI (``blammoe/chat/static/index.html``)
- ``GET /api/info``          engine description: both models' MoE layers / experts / top-k
                             (``qwen`` left, ``nemotron`` right), the loaded ``bridges`` (``nq``,
                             ``qn``), ``directions`` and ``default_direction``; the legacy ``donor`` /
                             ``receiver`` / ``bridge`` describe the default 1-way direction
- ``GET /api/usage``         cumulative per-(layer, expert) routing counts of the conversation
- ``GET /api/history``       the conversation turns kept by the engine
- ``POST /api/chat/stream``  ``{"message", "mode", "temperature", "top_p", "max_new_tokens", "seed",
                             "compare_b", "direction", "bi_policy"}`` -> ``text/event-stream``: one
                             ``data: {json}`` frame per event (``start``, ``token``..., ``done`` or
                             ``error``); ``direction`` is ``nq`` / ``qn`` / ``bi`` (default: the
                             engine's), ``bi_policy`` ``confidence`` / ``alternate``
- ``POST /api/stop``         end the running generation after its current token
- ``POST /api/clear``        forget the conversation and the cumulative usage

One generation runs at a time (``409`` while busy). A client that disconnects mid-stream stops its
generation. ``ThreadingHTTPServer`` keeps ``/api/stop`` responsive while a stream is running.
"""
from __future__ import annotations

import json
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from blammoe.chat.engine import ALL_DIRECTIONS, ALL_MODES, BI_POLICIES, VALID_DIRECTIONS, ChatEngineBase, EngineBusy

STATIC = Path(__file__).with_name("static")
MAX_BODY = 1 << 20


def _clamp(x: Any, lo: float, hi: float, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return min(hi, max(lo, v))


def parse_chat_request(body: dict[str, Any], max_tokens_cap: int = 1024) -> dict[str, Any]:
    """Validated generation settings from a request body (raises ``ValueError`` on bad input).
    ``direction`` / ``bi_policy`` appear only when the body sets them (the engine supplies its
    defaults; whether a direction is loaded is checked by ``ChatEngineBase.stream``)."""
    msg = body.get("message")
    if not isinstance(msg, str) or not msg.strip():
        raise ValueError("'message' must be a non-empty string")
    mode = body.get("mode", "merged")
    if mode not in ALL_MODES:
        raise ValueError(f"'mode' must be one of {list(ALL_MODES)}")
    compare_b = body.get("compare_b", "merged")
    if compare_b not in ("merged", "persistent"):
        raise ValueError("'compare_b' must be 'merged' or 'persistent'")
    out = {
        "message": msg,
        "mode": mode,
        "temperature": _clamp(body.get("temperature"), 0.0, 2.0, 0.7),
        "top_p": _clamp(body.get("top_p"), 0.05, 1.0, 0.9),
        "max_new_tokens": int(_clamp(body.get("max_new_tokens"), 1, max_tokens_cap, 128)),
        "seed": int(_clamp(body.get("seed"), 0, 2**31 - 1, 0)),
        "compare_b": compare_b,
    }
    if body.get("direction") is not None:
        if body["direction"] not in VALID_DIRECTIONS:
            raise ValueError(f"'direction' must be one of {list(VALID_DIRECTIONS)}")
        out["direction"] = body["direction"]
    if body.get("bi_policy") is not None:
        if body["bi_policy"] not in BI_POLICIES:
            raise ValueError(f"'bi_policy' must be one of {list(BI_POLICIES)}")
        out["bi_policy"] = body["bi_policy"]
    return out


class ChatServer:
    """``ThreadingHTTPServer`` bound to ``host:port`` (``port=0`` = any free port) serving ``engine``."""

    def __init__(self, engine: ChatEngineBase, host: str = "127.0.0.1", port: int = 0, *, verbose: bool = False,
                 max_tokens_cap: int = 1024):
        self.engine = engine
        self.verbose = verbose
        self.max_tokens_cap = max_tokens_cap
        handler = type("BoundChatHandler", (ChatHandler,), {"chat": self})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return int(self.httpd.server_address[1])

    @property
    def url(self) -> str:
        host = self.httpd.server_address[0]
        return f"http://{host}:{self.port}"

    def start(self) -> "ChatServer":
        """Serve in a background thread."""
        self._thread = threading.Thread(target=self.httpd.serve_forever, name="nemoqwen-chat", daemon=True)
        self._thread.start()
        return self

    def serve_forever(self) -> None:
        self.httpd.serve_forever()

    def shutdown(self) -> None:
        self.engine.stop()
        self.httpd.shutdown()
        self.httpd.server_close()
        if self._thread is not None:
            self._thread.join(timeout=10)


class ChatHandler(BaseHTTPRequestHandler):
    chat: ChatServer  # set on the bound subclass
    server_version = "NemoQwenChat/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.chat.verbose:
            super().log_message(fmt, *args)

    # -- helpers ------------------------------------------------------------------------------
    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_BODY:
            raise ValueError("request body too large")
        raw = self.rfile.read(n) if n else b"{}"
        obj = json.loads(raw.decode("utf-8") or "{}")
        if not isinstance(obj, dict):
            raise ValueError("request body must be a JSON object")
        return obj

    # -- routes -------------------------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        eng = self.chat.engine
        if path in ("/", "/index.html"):
            self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/info":
            self._json(eng.info() | {"busy": eng.busy})
        elif path == "/api/usage":
            self._json(eng.usage())
        elif path == "/api/history":
            turns = eng.history_snapshot() if hasattr(eng, "history_snapshot") else list(eng.history)
            self._json({"turns": [{"user": u, "assistant": a} for u, a in turns]})
        elif path == "/api/health":
            self._json({"ok": True, "busy": eng.busy})
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _check_post_csrf(self) -> bool:
        """Basic localhost CSRF guard: require JSON Content-Type and reject foreign Origin headers."""
        origin = self.headers.get("Origin")
        if origin:
            host = (urlparse(origin).hostname or "").lower()
            allowed = {"127.0.0.1", "localhost", "::1", str(self.chat.httpd.server_address[0]).lower()}
            if host not in allowed:
                self._json({"error": f"forbidden origin {origin!r}"}, HTTPStatus.FORBIDDEN)
                return False
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._json({"error": "Content-Type must be application/json"}, HTTPStatus.UNSUPPORTED_MEDIA_TYPE)
            return False
        return True

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_post_csrf():
            return
        path = self.path.split("?", 1)[0]
        eng = self.chat.engine
        try:
            body = self._body()
        except (ValueError, UnicodeDecodeError) as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return
        if path == "/api/stop":
            eng.stop()
            self._json({"ok": True, "busy": eng.busy})
        elif path == "/api/clear":
            ok = eng.clear()
            self._json({"ok": ok}, 200 if ok else HTTPStatus.CONFLICT)
        elif path == "/api/chat/stream":
            self._stream(body)
        else:
            self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def _stream(self, body: dict[str, Any]) -> None:
        eng = self.chat.engine
        try:
            req = parse_chat_request(body, self.chat.max_tokens_cap)
        except ValueError as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return
        msg = req.pop("message")
        gen = eng.stream(msg, **req)
        try:
            first = next(gen)  # takes the engine lock (or raises EngineBusy) before any header is sent
        except EngineBusy as e:
            self._json({"error": f"busy: {e}"}, HTTPStatus.CONFLICT)
            return
        except ValueError as e:
            self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self._frame(first)
            for ev in gen:
                self._frame(ev)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            eng.stop()  # the client left: end the generation
        except Exception as e:  # report model errors in-band, then end the stream
            try:
                self._frame({"type": "error", "error": f"{type(e).__name__}: {e}"})
            except OSError:
                pass
        finally:
            gen.close()

    def _frame(self, ev: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps(ev, separators=(",", ":")).encode("utf-8") + b"\n\n")
        self.wfile.flush()
