"""OpenAI Responses, used by Codex CLI."""

from __future__ import annotations

import json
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
    image_part,
    new_id,
    sse,
    text_part,
    tool_call,
)

# Codex recognises a full context (and compacts) only from a `response.failed` event.
overflow_in_stream = True
_FREEFORM_SCHEMA = {
    "type": "object",
    "properties": {"input": {"type": "string", "description": "The complete raw input for this tool."}},
    "required": ["input"],
}


def _content(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, str):
        return [text_part(content)]
    parts: list[dict[str, Any]] = []
    for item in content or []:
        kind = item.get("type")
        if kind in ("input_text", "output_text", "text", "refusal"):
            parts.append(text_part(item.get("text") or item.get("refusal")))
        elif kind == "input_image" and item.get("image_url"):
            parts.append(image_part(str(item["image_url"])))
    return parts


def _add_tools(request: AgentRequest, tools: Any, namespace: str = "") -> None:
    for tool in tools or []:
        kind, name = tool.get("type"), str(tool.get("name") or "")
        if kind == "function":
            request.add_tool(name, tool.get("description"), tool.get("parameters"), namespace=namespace)
        elif kind == "custom":
            description = str(tool.get("description") or "")
            grammar = (tool.get("format") or {}).get("definition")
            if grammar:
                description += f"\n\nThe input must follow this grammar:\n{grammar}"
            request.add_tool(name, description, _FREEFORM_SCHEMA, kind="custom", namespace=namespace)
        elif kind == "namespace":
            _add_tools(request, tool.get("tools"), name)
        # Anything else (web_search, image_generation, ...) runs on OpenAI's servers.


def _flat_name(item: dict[str, Any]) -> str:
    name, namespace = str(item.get("name") or ""), str(item.get("namespace") or "")
    return f"{namespace}__{name}" if namespace else name


def parse(body: dict[str, Any]) -> AgentRequest:
    request = AgentRequest(
        max_tokens=as_int(body.get("max_output_tokens")),
        temperature=as_float(body.get("temperature")),
        top_p=as_float(body.get("top_p")),
        stream=bool(body.get("stream")),
    )
    if (body.get("reasoning") or {}).get("effort") in ("none", "minimal"):
        request.thinking = False
    request.system(str(body.get("instructions") or ""))
    _add_tools(request, body.get("tools"))

    items = body.get("input") or []
    if isinstance(items, str):
        items = [{"role": "user", "content": items}]
    for item in items:
        kind = item.get("type") or "message"
        if kind == "message":
            role = "system" if item.get("role") == "developer" else item.get("role")
            request.messages.append({"role": role, "content": _content(item.get("content"))})
        elif kind in ("function_call", "custom_tool_call"):
            raw = item.get("arguments") if kind == "function_call" else {"input": item.get("input") or ""}
            call = tool_call(str(item.get("call_id")), _flat_name(item), raw)
            request.messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
        elif kind in ("function_call_output", "custom_tool_call_output"):
            request.messages.append(
                {"role": "tool", "tool_call_id": item.get("call_id"), "content": _content(item.get("output"))}
            )
        elif kind == "additional_tools":
            _add_tools(request, item.get("tools"))
        # Reasoning and server-side items are history the local model has no use for.

    choice = body.get("tool_choice")
    request.tool_choice = choice if choice in ("none", "required") else ("required" if isinstance(choice, dict) else None)
    text_format = (body.get("text") or {}).get("format") or {}
    if text_format.get("type") == "json_schema":
        request.json_schema = text_format.get("schema") or True
    return request


def _usage(usage: Usage) -> dict[str, Any]:
    return {
        "input_tokens": usage.prompt,
        "input_tokens_details": {"cached_tokens": usage.cached},
        "output_tokens": usage.completion,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": usage.prompt + usage.completion,
    }


def _message_item(item_id: str, text: str) -> dict[str, Any]:
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def _reasoning_item(item_id: str, text: str) -> dict[str, Any]:
    return {"id": item_id, "type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}


def _call_item(request: AgentRequest, call: dict[str, str]) -> dict[str, Any]:
    origin = request.tool_origin.get(call["name"]) or {"kind": "function", "name": call["name"], "namespace": ""}
    item: dict[str, Any] = {"call_id": call["id"], "name": origin["name"], "status": "completed"}
    if origin["namespace"]:
        item["namespace"] = origin["namespace"]
    if origin["kind"] == "custom":
        try:
            parsed = json.loads(call["arguments"] or "{}")
        except json.JSONDecodeError:
            parsed = call["arguments"]
        raw = parsed.get("input", "") if isinstance(parsed, dict) else parsed
        text = raw if isinstance(raw, str) else json.dumps(raw)
        return {"id": new_id("ctc_"), "type": "custom_tool_call", **item, "input": text}
    return {"id": new_id("fc_"), "type": "function_call", **item, "arguments": call["arguments"] or "{}"}


def _response(response_id: str, status: str, output: list[dict[str, Any]], usage: Usage | None = None) -> dict[str, Any]:
    return {
        "id": response_id,
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": MODEL_ALIAS,
        "output": output,
        "error": None,
        "usage": _usage(usage) if usage else None,
    }


def render(request: AgentRequest, reply: Reply) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    if reply.thinking:
        output.append(_reasoning_item(new_id("rs_"), reply.thinking))
    if reply.text:
        output.append(_message_item(new_id("msg_"), reply.text))
    output += [_call_item(request, call) for call in reply.tool_calls]
    return _response(new_id("resp_"), "completed", output, reply.usage)


def error(exc: Exception) -> dict[str, Any]:
    code = "context_length_exceeded" if isinstance(exc, ContextOverflow) else "invalid_prompt"
    return {"error": {"message": str(exc), "type": "invalid_request_error", "code": code}}


class Stream:
    def __init__(self, request: AgentRequest, prompt_tokens: int) -> None:
        self.request = request
        self.id = new_id("resp_")
        self.sequence = 0
        self.output: list[dict[str, Any]] = []
        self.open: str | None = None
        self.item_id = ""
        self.buffer = ""

    def _event(self, name: str, **data: Any) -> bytes:
        self.sequence += 1
        return sse({"type": name, "sequence_number": self.sequence, **data}, name)

    def _at(self) -> dict[str, Any]:
        return {"item_id": self.item_id, "output_index": len(self.output)}

    def _added(self, item: dict[str, Any]) -> bytes:
        return self._event("response.output_item.added", output_index=len(self.output), item=item)

    def _done(self, item: dict[str, Any]) -> bytes:
        out = self._event("response.output_item.done", output_index=len(self.output), item=item)
        self.output.append(item)
        return out

    def _close(self) -> bytes:
        if self.open is None:
            return b""
        at, text = self._at(), self.buffer
        if self.open == "text":
            item = _message_item(self.item_id, text)
            out = self._event("response.output_text.done", **at, content_index=0, text=text)
            out += self._event("response.content_part.done", **at, content_index=0, part=item["content"][0])
        else:
            item = _reasoning_item(self.item_id, text)
            out = self._event("response.reasoning_summary_text.done", **at, summary_index=0, text=text)
            out += self._event("response.reasoning_summary_part.done", **at, summary_index=0, part=item["summary"][0])
        self.open = None
        return out + self._done(item)

    def begin(self) -> bytes:
        response = _response(self.id, "in_progress", [])
        return self._event("response.created", response=response) + self.ping()

    def ping(self) -> bytes:
        return self._event("response.in_progress", response=_response(self.id, "in_progress", []))

    def thinking(self, text: str) -> bytes:
        out = b""
        if self.open != "thinking":
            out = self._close()
            self.open, self.item_id, self.buffer = "thinking", new_id("rs_"), ""
            out += self._added({"id": self.item_id, "type": "reasoning", "summary": []})
            part = {"type": "summary_text", "text": ""}
            out += self._event("response.reasoning_summary_part.added", **self._at(), summary_index=0, part=part)
        self.buffer += text
        return out + self._event("response.reasoning_summary_text.delta", **self._at(), summary_index=0, delta=text)

    def text(self, text: str) -> bytes:
        out = b""
        if self.open != "text":
            out = self._close()
            self.open, self.item_id, self.buffer = "text", new_id("msg_"), ""
            out += self._added({**_message_item(self.item_id, ""), "status": "in_progress", "content": []})
            part = {"type": "output_text", "text": "", "annotations": []}
            out += self._event("response.content_part.added", **self._at(), content_index=0, part=part)
        self.buffer += text
        return out + self._event("response.output_text.delta", **self._at(), content_index=0, delta=text)

    def tool(self, call: dict[str, str]) -> bytes:
        item = _call_item(self.request, call)
        return self._close() + self._added(item) + self._done(item)

    def end(self, reply: Reply) -> bytes:
        # Codex treats `response.incomplete` as a broken connection and retries, so a
        # cut-off reply is completed normally and says so in plain words.
        out = b""
        if reply.finish == "length":
            out = self.text("\n\n[Reply cut off: the local model reached its output limit.]")
        out += self._close()
        return out + self._event("response.completed", response=_response(self.id, "completed", self.output, reply.usage))

    def fail(self, exc: Exception) -> bytes:
        response = _response(self.id, "failed", self.output)
        response["error"] = {"code": error(exc)["error"]["code"], "message": str(exc)}
        return self._event("response.failed", response=response)
