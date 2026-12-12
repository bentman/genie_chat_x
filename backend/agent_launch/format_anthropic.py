"""Anthropic Messages, used by Claude Code."""

from __future__ import annotations

import json
from typing import Any

from agent_launch.common import (
    MODEL_ALIAS,
    AgentRequest,
    Reply,
    Usage,
    arguments_object,
    as_float,
    as_int,
    image_part,
    new_id,
    sse,
    text_part,
    tool_call,
)

overflow_in_stream = False
_FINISH = {"stop": "end_turn", "length": "max_tokens", "tools": "tool_use"}


def _content(content: Any) -> list[dict[str, Any]]:
    """Translate text and image blocks; thinking and cache markers are dropped."""
    if isinstance(content, str):
        return [text_part(content)]
    parts: list[dict[str, Any]] = []
    for block in content or []:
        kind = block.get("type")
        if kind == "text":
            parts.append(text_part(block.get("text")))
        elif kind == "image":
            source = block.get("source") or {}
            if source.get("type") == "base64":
                parts.append(image_part(f"data:{source.get('media_type')};base64,{source.get('data')}"))
        elif kind == "document":
            source = block.get("source") or {}
            parts.append(text_part(source.get("data") if source.get("type") == "text" else "[Document omitted: not supported by this local model.]"))
        elif kind == "tool_reference":
            parts.append(text_part(f"Tool available: {block.get('tool_name')}"))
    return parts


def parse(body: dict[str, Any]) -> AgentRequest:
    request = AgentRequest(
        max_tokens=as_int(body.get("max_tokens")),
        temperature=as_float(body.get("temperature")),
        top_p=as_float(body.get("top_p")),
        stream=bool(body.get("stream")),
    )
    thinking = body.get("thinking")
    request.thinking = None if (thinking or {}).get("type") in ("enabled", "adaptive") else False
    request.system("\n\n".join(p["text"] for p in _content(body.get("system")) if p["type"] == "text"))

    for raw in body.get("messages") or []:
        role, content = raw.get("role"), raw.get("content")
        blocks = content if isinstance(content, list) else []
        if role == "assistant":
            calls = [
                tool_call(str(b.get("id")), str(b.get("name")), b.get("input") or {})
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            request.messages.append({"role": "assistant", "content": _content(content), "tool_calls": calls})
            continue
        for block in blocks:
            if block.get("type") == "tool_result":
                parts = _content(block.get("content"))
                if block.get("is_error"):
                    parts.insert(0, text_part("The tool reported an error:"))
                request.messages.append({"role": "tool", "tool_call_id": block.get("tool_use_id"), "content": parts})
        parts = _content(content)
        if parts:
            request.messages.append({"role": role, "content": parts})

    for tool in body.get("tools") or []:
        # Tools that Anthropic runs on its own servers carry no schema and cannot work locally.
        if isinstance(tool.get("input_schema"), dict):
            request.add_tool(str(tool.get("name") or ""), tool.get("description"), tool["input_schema"])
    choice = (body.get("tool_choice") or {}).get("type")
    request.tool_choice = {"none": "none", "any": "required", "tool": "required"}.get(choice)
    output_format = (body.get("output_config") or {}).get("format") or body.get("output_format") or {}
    if output_format.get("type") == "json_schema":
        request.json_schema = output_format.get("schema") or True
    return request


def _usage(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": max(0, usage.prompt - usage.cached),
        "cache_read_input_tokens": usage.cached,
        "cache_creation_input_tokens": 0,
        "output_tokens": usage.completion,
    }


def render(request: AgentRequest, reply: Reply) -> dict[str, Any]:
    content: list[dict[str, Any]] = []
    if reply.text or not reply.tool_calls:
        content.append({"type": "text", "text": reply.text})
    for call in reply.tool_calls:
        content.append(
            {"type": "tool_use", "id": call["id"], "name": call["name"], "input": arguments_object(call["arguments"])}
        )
    return {
        "id": new_id("msg_"),
        "type": "message",
        "role": "assistant",
        "model": MODEL_ALIAS,
        "content": content,
        "stop_reason": _FINISH[reply.finish],
        "stop_sequence": None,
        "usage": _usage(reply.usage),
    }


def error(exc: Exception) -> dict[str, Any]:
    return {"type": "error", "error": {"type": "invalid_request_error", "message": str(exc)}}


class Stream:
    def __init__(self, request: AgentRequest, prompt_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.index = -1
        self.open: str | None = None

    def _event(self, name: str, **data: Any) -> bytes:
        return sse({"type": name, **data}, name)

    def _close(self) -> bytes:
        if self.open is None:
            return b""
        out = b""
        if self.open == "thinking":
            out = self._event("content_block_delta", index=self.index, delta={"type": "signature_delta", "signature": "local"})
        self.open = None
        return out + self._event("content_block_stop", index=self.index)

    def _block(self, kind: str, block: dict[str, Any]) -> bytes:
        if self.open == kind and kind != "tool_use":
            return b""
        out = self._close()
        self.index += 1
        self.open = kind
        return out + self._event("content_block_start", index=self.index, content_block=block)

    def _delta(self, **delta: Any) -> bytes:
        return self._event("content_block_delta", index=self.index, delta=delta)

    def begin(self) -> bytes:
        message = {
            "id": new_id("msg_"),
            "type": "message",
            "role": "assistant",
            "model": MODEL_ALIAS,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": _usage(Usage(prompt=self.prompt_tokens)),
        }
        return self._event("message_start", message=message)

    def ping(self) -> bytes:
        return self._event("ping")

    def thinking(self, text: str) -> bytes:
        opened = self._block("thinking", {"type": "thinking", "thinking": "", "signature": ""})
        return opened + self._delta(type="thinking_delta", thinking=text)

    def text(self, text: str) -> bytes:
        return self._block("text", {"type": "text", "text": ""}) + self._delta(type="text_delta", text=text)

    def tool(self, call: dict[str, str]) -> bytes:
        opened = self._block("tool_use", {"type": "tool_use", "id": call["id"], "name": call["name"], "input": {}})
        arguments = json.dumps(arguments_object(call["arguments"]), ensure_ascii=False)
        return opened + self._delta(type="input_json_delta", partial_json=arguments)

    def end(self, reply: Reply) -> bytes:
        out = b"" if self.index >= 0 else self._block("text", {"type": "text", "text": ""})
        return (
            out
            + self._close()
            + self._event(
                "message_delta",
                delta={"stop_reason": _FINISH[reply.finish], "stop_sequence": None},
                usage=_usage(reply.usage),
            )
            + self._event("message_stop")
        )

    def fail(self, exc: Exception) -> bytes:
        return sse(error(exc), "error")
