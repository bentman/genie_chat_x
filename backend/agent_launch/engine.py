"""Runs translated agent requests against the local model server, one at a time."""

from __future__ import annotations

import http.client
import json
import queue
import re
import socket
import threading
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Callable

from agent_launch.coaching import SHELL_NOTE, needs_shell_note, note_repeats
from agent_launch.common import (
    AgentRequest,
    ContextOverflow,
    ModelError,
    Reply,
    RequestError,
    Usage,
    new_id,
    prepare_messages,
    prompt_size,
    slim_tools,
)
from app.api.chat import ThinkTagStreamParser

UPSTREAM_TIMEOUT_SECONDS = 3600
IMAGE_TOKENS = 1000
MIN_REPLY_TOKENS = 256
MAX_TOOL_SHARE = 0.35  # of the context; the rest is for instructions and the conversation
_OVERFLOW = re.compile(r"prompt (is )?too long|exceed\w*[ _].{0,40}context|context.{0,40}exceed", re.IGNORECASE)


@dataclass
class LocalModel:
    """The running model, and how to ask it for a reply."""

    name: str
    context: int
    build_request: Callable[..., dict[str, Any]]  # RuntimeAdapter.build_chat_request
    profile: dict[str, Any] = field(default_factory=dict)
    vision: bool = False
    thinking: bool = False
    supports_tool_choice: bool = False


class Cancelled(Exception):
    """The agent hung up."""


class Engine:
    def __init__(self, model: LocalModel) -> None:
        self.model = model
        self.turn = threading.Lock()
        # Characters per token, corrected from the model's own counts as replies arrive.
        self._ratio = 4.0
        self._calibrated = False

    def tools(self, request: AgentRequest) -> list[dict[str, Any]]:
        # A fixed ratio keeps this the same every turn, so the prompt prefix stays reusable.
        return [] if request.tool_choice == "none" else slim_tools(request, int(self.model.context * MAX_TOOL_SHARE * 4))

    def estimate(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> int:
        chars, images = prompt_size(messages, tools)
        return int(chars / self._ratio) + images * IMAGE_TOKENS

    def learn(self, payload: dict[str, Any], prompt_tokens: int) -> None:
        chars, images = prompt_size(payload["messages"], payload.get("tools") or [])
        if chars > 1500 and prompt_tokens > 0 and not images:
            self._ratio = max(1.5, min(6.0, chars / prompt_tokens))
            self._calibrated = True

    def prepare(self, request: AgentRequest) -> tuple[dict[str, Any], int]:
        """Build the upstream request; raises ContextOverflow when it clearly cannot fit."""
        model = self.model
        tools = self.tools(request)
        messages = prepare_messages(request, vision=model.vision)
        if all(m["role"] == "system" for m in messages):
            raise RequestError("the request contains no messages.")
        if needs_shell_note(tools):
            if messages[0]["role"] != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["content"] = f"{messages[0]['content']}\n\n{SHELL_NOTE}".strip()
        note_repeats(messages)
        tokens = self.estimate(messages, tools)
        # Until the first real count arrives, only refuse what is far over the limit.
        certain = tokens if self._calibrated else int(tokens * 0.75)
        if certain > model.context - MIN_REPLY_TOKENS:
            raise ContextOverflow(max(tokens, model.context + 1), model.context)

        room = max(MIN_REPLY_TOKENS, model.context - tokens - 64)
        wanted = request.max_tokens or model.profile.get("maxTokens") or room
        # Saved model settings win; the agent's own values only fill the gaps.
        saved = {k: v for k, v in (model.profile.get("sampling") or {}).items() if v is not None}
        sampling = {"temperature": request.temperature, "top_p": request.top_p, **saved}
        upstream = model.build_request(
            model=model.name,
            api_messages=messages,
            enable_think=model.thinking and request.thinking is not False,
            max_tokens=min(int(wanted), room),
            context_tokens=model.context,
            profile={**model.profile, "sampling": sampling},
            tools=tools or None,
        )
        if model.supports_tool_choice and tools and request.tool_choice == "required":
            upstream["payload"]["tool_choice"] = "required"
        return upstream, tokens


class Run:
    """One model reply, produced on its own thread so the agent can be kept informed meanwhile."""

    def __init__(self, engine: Engine, upstream: dict[str, Any], tokens: int) -> None:
        self.reply = Reply(usage=Usage(prompt=tokens))
        self._engine, self._upstream, self._tokens = engine, upstream, tokens
        self._events: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._cancelled = threading.Event()
        self._socket: socket.socket | None = None
        self._connection: http.client.HTTPConnection | None = None
        threading.Thread(target=self._work, daemon=True).start()

    def next(self, timeout: float) -> tuple[str, Any]:
        """Return the next (kind, value); kind is text, thinking, tool, end, error, or idle."""
        try:
            return self._events.get(timeout=timeout)
        except queue.Empty:
            return "idle", None

    def cancel(self) -> None:
        """Stop generating. Closing the connection is what makes the model server stop."""
        self._cancelled.set()
        sock = self._socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _check_cancelled(self) -> None:
        if self._cancelled.is_set():
            raise Cancelled

    def _emit(self, kind: str, value: Any) -> None:
        if not value:
            return
        if kind == "tool":
            self.reply.tool_calls.append(value)
        else:
            setattr(self.reply, kind, getattr(self.reply, kind) + value)
        self._events.put((kind, value))

    def _work(self) -> None:
        turn = self._engine.turn
        try:
            while not turn.acquire(timeout=0.25):
                self._check_cancelled()
            try:
                self._read(self._open())
            finally:
                turn.release()
                if self._connection is not None:
                    self._connection.close()
            self._events.put(("end", self.reply))
        except (ModelError, Cancelled) as exc:
            self._events.put(("error", exc))
        except Exception as exc:  # the agent must always get an answer, whatever broke
            self._events.put(("error", ModelError(f"The local model server stopped responding ({exc}).")))

    def _failure(self, detail: Any) -> ModelError:
        if isinstance(detail, dict):
            detail = detail.get("message") or json.dumps(detail)
        if _OVERFLOW.search(str(detail)):
            limit = self._engine.model.context
            return ContextOverflow(max(self._tokens, limit + 1), limit)
        return ModelError(f"The local model could not answer: {detail}")

    def _open(self) -> http.client.HTTPResponse:
        payloads = [self._upstream["payload"], *(p for p, _ in self._upstream.get("fallbackPayloads") or [])]
        base = urllib.parse.urlsplit(str(self._upstream["baseUrl"]))
        failure = ModelError("The local model server did not answer.")
        for payload in payloads:
            self._check_cancelled()
            connection = http.client.HTTPConnection(base.hostname or "127.0.0.1", base.port, timeout=UPSTREAM_TIMEOUT_SECONDS)
            self._connection = connection
            connection.connect()
            self._socket = connection.sock
            headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
            connection.request("POST", "/v1/chat/completions", json.dumps(payload).encode("utf-8"), headers)
            self._check_cancelled()
            response = connection.getresponse()
            if response.status == 200:
                return response
            raw = response.read(8192).decode("utf-8", errors="replace")
            response.close()
            connection.close()
            try:
                parsed = json.loads(raw)
                detail = (parsed.get("error") if isinstance(parsed, dict) else None) or raw
            except json.JSONDecodeError:
                detail = raw or f"HTTP {response.status}"
            failure = self._failure(detail)
            # Only a rejected parameter is worth retrying with a simpler request.
            # GenieX answers 500 when a drafter does not suit the model.
            retry = response.status in (400, 422) or (response.status == 500 and payload.get("spec_type"))
            if not retry or isinstance(failure, ContextOverflow):
                break
        raise failure

    def _read(self, response: http.client.HTTPResponse) -> None:
        think = ThinkTagStreamParser()
        separate_thinking = False
        calls: dict[int, dict[str, str]] = {}
        finish = None
        with response:
            for raw in response:
                self._check_cancelled()
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                if chunk.get("error"):
                    raise self._failure(chunk["error"])
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("prompt_tokens"):
                    self.reply.usage = Usage(
                        prompt=int(usage["prompt_tokens"]),
                        cached=int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
                        completion=int(usage.get("completion_tokens") or 0),
                    )
                    self._engine.learn(self._upstream["payload"], self.reply.usage.prompt)
                choice = (chunk.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                if delta.get("reasoning_content"):
                    separate_thinking = True
                    self._emit("thinking", delta["reasoning_content"])
                if delta.get("content"):
                    thought, text = ("", delta["content"]) if separate_thinking else think.feed(delta["content"])
                    self._emit("thinking", thought)
                    self._emit("text", text)
                for part in delta.get("tool_calls") or []:
                    call = calls.setdefault(int(part.get("index") or 0), {"id": "", "name": "", "arguments": ""})
                    fn = part.get("function") or {}
                    call["id"] = part.get("id") or call["id"]
                    call["name"] += fn.get("name") or ""
                    call["arguments"] += fn.get("arguments") or ""
        self._check_cancelled()
        if finish is None:
            raise ModelError("The local model stopped before finishing its reply.")
        thought, text = think.flush()
        self._emit("thinking", thought)
        self._emit("text", text)

        cut_off = finish == "length"
        for index in sorted(calls):
            call = calls[index]
            if cut_off and not _is_json(call["arguments"]):
                continue  # half a tool call must never run
            call["id"] = call["id"] or new_id("call_")
            call["name"] = call["name"].strip()
            if call["name"]:
                self._emit("tool", call)
        self.reply.finish = "length" if cut_off else ("tools" if self.reply.tool_calls else "stop")


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False
