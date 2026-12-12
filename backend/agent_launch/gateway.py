"""Loopback gateway: every agent's API in, one local model server out."""

from __future__ import annotations

import gzip
import json
import re
import secrets
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from agent_launch import format_anthropic, format_chat, format_gemini, format_responses
from agent_launch.common import MODEL_ALIAS, AgentRequest, ContextOverflow, RequestError, prepare_messages
from agent_launch.engine import Engine, LocalModel, Run

MAX_BODY_BYTES = 64 * 1024 * 1024
PING_SECONDS = 5.0
_GEMINI_PATH = re.compile(r"/models/[^/:]+:(generateContent|streamGenerateContent|countTokens)$")


class Gateway:
    """The HTTP server agents connect to. Loopback only, and only with this session's key."""

    def __init__(self, model: LocalModel, *, log_path: str | None = None) -> None:
        self.key = "genie-" + secrets.token_urlsafe(24)
        self.engine = Engine(model)
        self._log_path = log_path
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}"

    def start(self) -> None:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def log(self, message: str) -> None:
        """Optional troubleshooting log: request outcomes only, never prompts or replies."""
        if self._log_path:
            with open(self._log_path, "a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')} {message}\n")


def _handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    engine = gateway.engine

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: object) -> None:
            return

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (ConnectionError, TimeoutError):
                self.close_connection = True

        def _json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _reject(self, status: int, message: str) -> None:
            # Read and discard the body first; closing with unread data can lose our answer.
            self.close_connection = True
            left = min(int(self.headers.get("Content-Length") or 0), MAX_BODY_BYTES)
            while left > 0 and (chunk := self.rfile.read(min(left, 65536))):
                left -= len(chunk)
            self._json(status, {"error": {"message": message, "type": "invalid_request_error"}})

        def _allowed(self, query: dict[str, list[str]]) -> bool:
            port = self.server.server_port
            host = (self.headers.get("Host") or "").lower()
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}") or self.headers.get("Origin"):
                self._reject(403, "Only local coding agents may connect.")
                return False
            offered = [
                (self.headers.get("Authorization") or "").removeprefix("Bearer ").strip(),
                self.headers.get("x-api-key") or "",
                self.headers.get("x-goog-api-key") or "",
                (query.get("key") or [""])[0],
            ]
            if not any(secrets.compare_digest(o.encode(), gateway.key.encode()) for o in offered):
                self._reject(401, "Missing or wrong session key.")
                return False
            return True

        def _raw_body(self) -> bytes:
            if "chunked" not in (self.headers.get("Transfer-Encoding") or "").lower():
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 <= length <= MAX_BODY_BYTES:
                    raise RequestError("the request is too large.")
                return self.rfile.read(length)
            chunks: list[bytes] = []
            total = 0
            while size := int(self.rfile.readline().split(b";")[0].strip() or b"0", 16):
                total += size
                if total > MAX_BODY_BYTES:
                    raise RequestError("the request is too large.")
                chunks.append(self.rfile.read(size))
                self.rfile.readline()
            while self.rfile.readline().strip():
                pass
            return b"".join(chunks)

        def _body(self) -> dict[str, Any]:
            raw = self._raw_body()
            encoding = (self.headers.get("Content-Encoding") or "identity").lower()
            if encoding == "gzip":
                raw = gzip.decompress(raw)
            elif encoding != "identity":
                raise RequestError(f"unsupported encoding {encoding}.")
            parsed = json.loads(raw.decode("utf-8"))
            if not isinstance(parsed, dict):
                raise RequestError("a JSON object was expected.")
            return parsed

        def do_HEAD(self) -> None:  # noqa: N802
            self._json(200, {})

        def do_GET(self) -> None:  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if not self._allowed(urllib.parse.parse_qs(url.query)):
                return
            gateway.log(f"GET {url.path}")
            name, context = engine.model.name, engine.model.context
            listing = url.path.endswith("/models")
            if re.search(r"/v1(beta|alpha)\w*/models", url.path):
                model = {
                    "name": f"models/{MODEL_ALIAS}",
                    "displayName": name,
                    "inputTokenLimit": context,
                    "outputTokenLimit": context // 4,
                    "supportedGenerationMethods": ["generateContent", "countTokens"],
                }
                self._json(200, {"models": [model]} if listing else model)
            elif listing or "/models/" in url.path:
                model = {"id": MODEL_ALIAS, "object": "model", "type": "model", "owned_by": "local", "display_name": name}
                self._json(200, {"object": "list", "data": [model], "has_more": False} if listing else model)
            else:
                self._json(404, {"error": {"message": "Not found"}})

        def do_POST(self) -> None:  # noqa: N802
            url = urllib.parse.urlsplit(self.path)
            if not self._allowed(urllib.parse.parse_qs(url.query)):
                return
            path = url.path.rstrip("/")
            gemini = _GEMINI_PATH.search(path)
            counting = path.endswith(("/messages/count_tokens", ":countTokens"))
            if gemini:
                wire: Any = format_gemini
            elif path.endswith(("/messages", "/messages/count_tokens")):
                wire = format_anthropic
            elif path.endswith("/responses"):
                wire = format_responses
            elif path.endswith("/chat/completions"):
                wire = format_chat
            else:
                gateway.log(f"POST {path} -> not found")
                self._reject(404, "Not found")
                return

            request = None
            try:
                body = self._body()
                if gemini and counting:
                    body = {**body, **(body.get("generateContentRequest") or {})}
                request = wire.parse(body)
                if gemini:
                    request.stream = gemini.group(1) == "streamGenerateContent"
                if counting:
                    total = engine.estimate(prepare_messages(request, vision=engine.model.vision), engine.tools(request))
                    self._json(200, {"totalTokens": total} if gemini else {"input_tokens": total})
                    return
                upstream, tokens = engine.prepare(request)
            except ContextOverflow as exc:
                gateway.log(f"POST {path} -> {exc}")
                self._overflow(wire, request, exc)
                return
            except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
                gateway.log(f"POST {path} -> not understood: {type(exc).__name__}")
                self.close_connection = True
                self._json(400, wire.error(RequestError(f"Request not understood: {exc}")))
                return

            gateway.log(f"POST {path}: ~{tokens} tokens, {len(request.tools)} tools, stream={request.stream}")
            run = Run(engine, upstream, tokens)
            try:
                self._answer(wire, request, run, tokens)
                gateway.log(f"  {run.reply.finish}, {len(run.reply.tool_calls)} tool calls, {run.reply.usage}")
            except ConnectionError:
                gateway.log("  the agent disconnected")
                raise
            finally:
                run.cancel()

        def _start_stream(self) -> None:
            self.close_connection = True
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

        def _overflow(self, wire: Any, request: AgentRequest, exc: Exception) -> None:
            if wire.overflow_in_stream and request.stream:
                self._start_stream()
                stream = wire.Stream(request, 0)
                self.wfile.write(stream.begin() + stream.fail(exc))
            else:
                self._json(400, wire.error(exc))

        def _answer(self, wire: Any, request: AgentRequest, run: Run, tokens: int) -> None:
            # Hold back the first few seconds so an immediate failure is an ordinary HTTP error.
            kind, value = run.next(PING_SECONDS)
            while not request.stream and kind not in ("end", "error"):
                kind, value = run.next(PING_SECONDS)
            if kind == "error":
                gateway.log(f"  error: {value}")
                if isinstance(value, ContextOverflow):
                    self._overflow(wire, request, value)
                else:
                    self._json(400, wire.error(value))
                return
            if not request.stream:
                self._json(200, wire.render(request, run.reply))
                return

            self._start_stream()
            stream = wire.Stream(request, tokens)
            self.wfile.write(stream.begin())
            while True:
                if kind == "end":
                    self.wfile.write(stream.end(value))
                    return
                if kind == "error":
                    gateway.log(f"  error: {value}")
                    self.wfile.write(stream.fail(value))
                    return
                self.wfile.write(stream.ping() if kind == "idle" else getattr(stream, kind)(value))
                kind, value = run.next(PING_SECONDS)

    return Handler
