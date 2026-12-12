"""Gemini generateContent, used by Antigravity CLI (`agy`)."""

from __future__ import annotations

import json
from typing import Any

from agent_launch.common import (
    MODEL_ALIAS,
    AgentRequest,
    ContextOverflow,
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
_FINISH = {"stop": "STOP", "length": "MAX_TOKENS", "tools": "STOP"}


def _get(source: Any, camel: str) -> Any:
    """Read a field by its camelCase name, or the snake_case spelling Gemini also accepts."""
    if not isinstance(source, dict):
        return None
    if camel in source:
        return source[camel]
    return source.get("".join(f"_{c.lower()}" if c.isupper() else c for c in camel))


def _inline_image(part: dict[str, Any]) -> dict[str, Any] | None:
    data = _get(part, "inlineData")
    if not data:
        return None
    mime = str(_get(data, "mimeType") or "")
    if not mime.startswith("image/"):
        return text_part(f"[{mime or 'File'} omitted: not supported by this local model.]")
    return image_part(f"data:{mime};base64,{data.get('data')}")


def _result_text(response: Any) -> str:
    """Unwrap the usual one-key {"output": ...} / {"error": ...} envelope."""
    if isinstance(response, dict) and len(response) == 1:
        key, value = next(iter(response.items()))
        if isinstance(value, str):
            return f"The tool reported an error:\n{value}" if key == "error" else value
    return json.dumps(response, ensure_ascii=False)


def parse(body: dict[str, Any]) -> AgentRequest:
    config = _get(body, "generationConfig") or {}
    request = AgentRequest(
        max_tokens=as_int(_get(config, "maxOutputTokens")),
        temperature=as_float(config.get("temperature")),
        top_p=as_float(_get(config, "topP")),
    )
    if _get(_get(config, "thinkingConfig"), "thinkingBudget") == 0:
        request.thinking = False
    instruction = _get(body, "systemInstruction") or {}
    request.system("\n\n".join(str(p.get("text") or "") for p in instruction.get("parts") or []))

    waiting: list[tuple[str, str]] = []  # calls (id, name) still without a result
    for content in body.get("contents") or []:
        parts: list[dict[str, Any]] = []
        calls: list[dict[str, Any]] = []
        for part in content.get("parts") or []:
            call, result = _get(part, "functionCall"), _get(part, "functionResponse")
            if call:
                call_id, name = str(call.get("id") or new_id("call_")), str(call.get("name"))
                waiting.append((call_id, name))
                calls.append(tool_call(call_id, name, call.get("args") or {}))
            elif result:
                # Ids are optional in Gemini, so fall back to the oldest open call of that name.
                wanted, name = result.get("id"), str(result.get("name"))
                match = next((w for w in waiting if w[0] == wanted), None)
                match = match or next((w for w in waiting if w[1] == name), (str(wanted), name))
                if match in waiting:
                    waiting.remove(match)
                images = [i for i in map(_inline_image, result.get("parts") or []) if i]
                answer = [text_part(_result_text(result.get("response"))), *images]
                request.messages.append({"role": "tool", "tool_call_id": match[0], "content": answer})
            elif part.get("thought"):
                continue
            elif part.get("text"):
                parts.append(text_part(part["text"]))
            else:
                image = _inline_image(part)
                if image:
                    parts.append(image)
        if content.get("role") == "model":
            request.messages.append({"role": "assistant", "content": parts, "tool_calls": calls})
        elif parts:
            request.messages.append({"role": "user", "content": parts})

    for group in body.get("tools") or []:
        # Google-hosted tools (googleSearch, codeExecution, ...) have no declarations and are skipped.
        for fn in _get(group, "functionDeclarations") or []:
            schema = _get(fn, "parametersJsonSchema") or fn.get("parameters")
            request.add_tool(str(fn.get("name") or ""), fn.get("description"), schema)
    mode = str(_get(_get(_get(body, "toolConfig"), "functionCallingConfig"), "mode") or "").upper()
    request.tool_choice = {"NONE": "none", "ANY": "required"}.get(mode)
    if _get(config, "responseMimeType") == "application/json":
        request.json_schema = _get(config, "responseJsonSchema") or _get(config, "responseSchema") or True
    return request


def _usage(usage: Usage) -> dict[str, Any]:
    return {
        "promptTokenCount": usage.prompt,
        "cachedContentTokenCount": usage.cached,
        "candidatesTokenCount": usage.completion,
        "totalTokenCount": usage.prompt + usage.completion,
    }


def _call_part(call: dict[str, str]) -> dict[str, Any]:
    return {"functionCall": {"id": call["id"], "name": call["name"], "args": arguments_object(call["arguments"])}}


def _body(
    parts: list[dict[str, Any]], response_id: str, finish: str | None = None, usage: Usage | None = None
) -> dict[str, Any]:
    candidate: dict[str, Any] = {"index": 0, "content": {"role": "model", "parts": parts}}
    if finish:
        candidate["finishReason"] = _FINISH[finish]
    body: dict[str, Any] = {"candidates": [candidate], "modelVersion": MODEL_ALIAS, "responseId": response_id}
    if usage:
        body["usageMetadata"] = _usage(usage)
    return body


def render(request: AgentRequest, reply: Reply) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    if reply.thinking:
        parts.append({"text": reply.thinking, "thought": True})
    if reply.text or not reply.tool_calls:
        parts.append({"text": reply.text})
    parts += [_call_part(c) for c in reply.tool_calls]
    return _body(parts, new_id("resp_"), reply.finish, reply.usage)


def error(exc: Exception) -> dict[str, Any]:
    message = str(exc)
    if isinstance(exc, ContextOverflow):
        message = f"The input token count ({exc.used}) exceeds the maximum number of tokens allowed ({exc.limit})."
    return {"error": {"code": 400, "message": message, "status": "INVALID_ARGUMENT"}}


class Stream:
    def __init__(self, request: AgentRequest, prompt_tokens: int) -> None:
        self.id = new_id("resp_")

    def begin(self) -> bytes:
        return b""

    def ping(self) -> bytes:
        # Some Gemini clients reject SSE comments, so an empty text part keeps the connection alive.
        return sse(_body([{"text": ""}], self.id))

    def thinking(self, text: str) -> bytes:
        return sse(_body([{"text": text, "thought": True}], self.id))

    def text(self, text: str) -> bytes:
        return sse(_body([{"text": text}], self.id))

    def tool(self, call: dict[str, str]) -> bytes:
        return sse(_body([_call_part(call)], self.id))

    def end(self, reply: Reply) -> bytes:
        return sse(_body([{"text": ""}], self.id, reply.finish, reply.usage))

    def fail(self, exc: Exception) -> bytes:
        return sse(error(exc))
