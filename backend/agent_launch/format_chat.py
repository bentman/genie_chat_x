"""OpenAI Chat Completions, used by Copilot CLI."""

from __future__ import annotations

import time
from typing import Any

from agent_launch.common import (
    MODEL_ALIAS,
    AgentRequest,
    ContextOverflow,
    Reply,
    Usage,
    as_float,
    as_int,
    new_id,
    sse,
    tool_call,
)

overflow_in_stream = False
_FINISH = {"stop": "stop", "length": "length", "tools": "tool_calls"}


def parse(body: dict[str, Any]) -> AgentRequest:
    request = AgentRequest(
        max_tokens=as_int(body.get("max_completion_tokens")) or as_int(body.get("max_tokens")),
        temperature=as_float(body.get("temperature")),
        top_p=as_float(body.get("top_p")),
        stream=bool(body.get("stream")),
    )
    if body.get("reasoning_effort") == "none":
        request.thinking = False
    for raw in body.get("messages") or []:
        role = {"developer": "system", "function": "tool"}.get(raw.get("role"), raw.get("role"))
        message: dict[str, Any] = {"role": role, "content": raw.get("content")}
        if role == "assistant":
            message["tool_calls"] = [
                tool_call(str(c.get("id") or ""), str(fn.get("name") or ""), fn.get("arguments"))
                for c in raw.get("tool_calls") or []
                for fn in [c.get("function") or {}]
            ]
        elif role == "tool":
            message["tool_call_id"] = raw.get("tool_call_id")
        request.messages.append(message)
    for tool in body.get("tools") or []:
        fn = tool.get("function") or {}
        request.add_tool(str(fn.get("name") or ""), fn.get("description"), fn.get("parameters"))
    choice = body.get("tool_choice")
    request.tool_choice = choice if choice in ("none", "required") else ("required" if isinstance(choice, dict) else None)
    response_format = body.get("response_format") or {}
    if response_format.get("type") == "json_schema":
        request.json_schema = (response_format.get("json_schema") or {}).get("schema") or True
    elif response_format.get("type") == "json_object":
        request.json_schema = True
    return request


def _usage(usage: Usage) -> dict[str, Any]:
    return {
        "prompt_tokens": usage.prompt,
        "completion_tokens": usage.completion,
        "total_tokens": usage.prompt + usage.completion,
        "prompt_tokens_details": {"cached_tokens": usage.cached},
    }


def _call(call: dict[str, str]) -> dict[str, Any]:
    return {"id": call["id"], "type": "function", "function": {"name": call["name"], "arguments": call["arguments"]}}


def render(request: AgentRequest, reply: Reply) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": reply.text or None}
    if reply.thinking:
        message["reasoning_content"] = reply.thinking
    if reply.tool_calls:
        message["tool_calls"] = [_call(c) for c in reply.tool_calls]
    return {
        "id": new_id("chatcmpl-"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL_ALIAS,
        "choices": [{"index": 0, "message": message, "finish_reason": _FINISH[reply.finish]}],
        "usage": _usage(reply.usage),
    }


def error(exc: Exception) -> dict[str, Any]:
    code = "context_length_exceeded" if isinstance(exc, ContextOverflow) else "local_model_error"
    return {"error": {"message": str(exc), "type": "invalid_request_error", "code": code}}


class Stream:
    def __init__(self, request: AgentRequest, prompt_tokens: int) -> None:
        self.id = new_id("chatcmpl-")
        self.created = int(time.time())
        self.calls = 0

    def _chunk(self, delta: dict[str, Any], finish: str | None = None) -> bytes:
        return sse(
            {
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": MODEL_ALIAS,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        )

    def begin(self) -> bytes:
        return self._chunk({"role": "assistant", "content": ""})

    def ping(self) -> bytes:
        return b": working\n\n"

    def thinking(self, text: str) -> bytes:
        return self._chunk({"reasoning_content": text})

    def text(self, text: str) -> bytes:
        return self._chunk({"content": text})

    def tool(self, call: dict[str, str]) -> bytes:
        index, self.calls = self.calls, self.calls + 1
        return self._chunk({"tool_calls": [{"index": index, **_call(call)}]})

    def end(self, reply: Reply) -> bytes:
        usage = {
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": MODEL_ALIAS,
            "choices": [],
            "usage": _usage(reply.usage),
        }
        return self._chunk({}, _FINISH[reply.finish]) + sse(usage) + b"data: [DONE]\n\n"

    def fail(self, exc: Exception) -> bytes:
        return sse(error(exc)) + b"data: [DONE]\n\n"
