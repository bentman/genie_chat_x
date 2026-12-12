"""The one internal request/response shape every agent format is translated to and from.

Requests become OpenAI Chat Completions messages, the only API that both
`geniex serve` and `llama serve` offer. Replies come back as a `Reply`.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any

MODEL_ALIAS = "genie-local"
# Schema keywords that small-model grammars and templates commonly reject.
_DROPPED_SCHEMA_KEYS = {"$schema", "$id", "$comment", "pattern", "format", "examples", "default"}


class RequestError(ValueError):
    """The agent sent something that cannot be translated."""


class ModelError(RuntimeError):
    """The local model server could not answer."""


class ContextOverflow(ModelError):
    """The conversation no longer fits in the model's context window."""

    def __init__(self, used: int, limit: int) -> None:
        super().__init__(f"prompt is too long: {used} tokens > {limit} maximum")
        self.used = used
        self.limit = limit


@dataclass
class AgentRequest:
    """One agent request in the internal (Chat Completions) shape."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    tools: list[dict[str, Any]] = field(default_factory=list)
    # Flat tool name -> how the agent knows it: {"kind", "name", "namespace"}.
    tool_origin: dict[str, dict[str, str]] = field(default_factory=dict)
    tool_choice: str | None = None  # "none" | "required" | None (model decides)
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    thinking: bool | None = None  # None: the agent expressed no preference
    stream: bool = True
    json_schema: Any = None  # a schema, or True for "any JSON"

    def system(self, text: str) -> None:
        if text.strip():
            self.messages.append({"role": "system", "content": text})

    def add_tool(
        self,
        name: str,
        description: Any,
        schema: Any,
        *,
        kind: str = "function",
        namespace: str = "",
    ) -> None:
        flat = f"{namespace}__{name}" if namespace else name
        if not name or flat in self.tool_origin:
            return
        parameters = clean_schema(schema) if isinstance(schema, dict) else {}
        parameters.setdefault("type", "object")
        if parameters["type"] == "object":
            parameters.setdefault("properties", {})
        self.tool_origin[flat] = {"kind": kind, "name": name, "namespace": namespace}
        self.tools.append(
            {
                "type": "function",
                "function": {"name": flat, "description": str(description or ""), "parameters": parameters},
            }
        )


@dataclass
class Usage:
    prompt: int = 0
    cached: int = 0
    completion: int = 0


@dataclass
class Reply:
    """A complete model reply; also accumulates while streaming."""

    text: str = ""
    thinking: str = ""
    tool_calls: list[dict[str, str]] = field(default_factory=list)  # id, name, arguments
    finish: str = "stop"  # stop | length | tools
    usage: Usage = field(default_factory=Usage)


def new_id(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:24]}"


def sse(data: Any, event: str | None = None) -> bytes:
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")


def as_int(value: Any) -> int | None:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else None


def as_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def clean_schema(schema: Any) -> Any:
    """Copy a JSON schema without unsupported keywords, lower-casing Gemini's type names."""
    if isinstance(schema, list):
        return [clean_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: clean_schema(sub) for name, sub in value.items()}
        elif key in _DROPPED_SCHEMA_KEYS:
            continue
        elif key == "type" and isinstance(value, str):
            out[key] = value.lower()
        elif key in ("enum", "const", "required"):
            out[key] = value
        else:
            out[key] = clean_schema(value)
    return out


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _shorten_descriptions(schema: Any, limit: int) -> Any:
    if isinstance(schema, list):
        return [_shorten_descriptions(item, limit) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("properties", "$defs", "definitions") and isinstance(value, dict):
            out[key] = {name: _shorten_descriptions(sub, limit) for name, sub in value.items()}
        elif key == "description" and isinstance(value, str):
            if limit:
                out[key] = _shorten(value, limit)
        else:
            out[key] = _shorten_descriptions(value, limit)
    return out


def slim_tools(request: AgentRequest, budget_chars: int) -> list[dict[str, Any]]:
    """Shorten tool descriptions, never the tools themselves, until they fit the budget."""
    tools = request.tools
    for tool_limit, parameter_limit in ((600, 160), (300, 60), (150, 0)):
        if len(json.dumps(tools, ensure_ascii=False)) <= budget_chars:
            break
        tools = [
            tool
            # A custom tool's description holds the exact input grammar, so it stays whole.
            if request.tool_origin[tool["function"]["name"]]["kind"] == "custom"
            else {
                "type": "function",
                "function": {
                    "name": tool["function"]["name"],
                    "description": _shorten(tool["function"]["description"], tool_limit),
                    "parameters": _shorten_descriptions(tool["function"]["parameters"], parameter_limit),
                },
            }
            for tool in request.tools
        ]
    return tools


def text_part(text: Any) -> dict[str, Any]:
    return {"type": "text", "text": str(text or "")}


def image_part(url: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url}}


def tool_call(call_id: str, name: str, arguments: Any) -> dict[str, Any]:
    """Build an assistant tool call whose arguments are always a valid JSON object."""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            parsed = {"input": arguments}
    else:
        parsed = arguments
    if not isinstance(parsed, dict):
        parsed = {"input": parsed}
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(parsed, ensure_ascii=False)},
    }


def arguments_object(arguments: str) -> dict[str, Any]:
    """Parse a model's tool arguments; unusable ones are passed on so the agent can report them."""
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return {"invalid_arguments": arguments}
    return parsed if isinstance(parsed, dict) else {"input": parsed}


def _parts(content: Any) -> list[dict[str, Any]]:
    if isinstance(content, list):
        return [p for p in content if isinstance(p, dict)]
    return [text_part(content)] if content else []


def _simplify(parts: list[dict[str, Any]], vision: bool) -> Any:
    kept: list[dict[str, Any]] = []
    for part in parts:
        if part.get("type") == "image_url" and not vision:
            part = text_part("[Image omitted: this local model cannot view images.]")
        if part.get("type") == "text" and kept and kept[-1].get("type") == "text":
            kept[-1] = text_part(kept[-1]["text"] + "\n\n" + part["text"])
        else:
            kept.append(part)
    if all(p.get("type") == "text" for p in kept):
        return "".join(p["text"] for p in kept)
    return kept


def prepare_messages(request: AgentRequest, *, vision: bool) -> list[dict[str, Any]]:
    """Arrange messages the way local chat templates require.

    One system message comes first, neighbouring turns of one role are merged,
    and tool results without a matching call become plain text.
    """
    system: list[str] = []
    out: list[dict[str, Any]] = []
    calls: dict[str, str] = {}

    for message in request.messages:
        role = message.get("role")
        parts = _parts(message.get("content"))
        if role == "system":
            text = _simplify(parts, False)
            if not out:
                system.append(text)
                continue
            role, parts = "user", [text_part(f"[System note]\n{text}")]
        if role == "tool":
            call_id = str(message.get("tool_call_id") or "")
            text = _simplify([p for p in parts if p.get("type") != "image_url"], False)
            images = [p for p in parts if p.get("type") == "image_url"]
            if call_id in calls:
                out.append({"role": "tool", "tool_call_id": call_id, "name": calls[call_id], "content": text or "(no output)"})
            else:
                parts = [text_part(f"[Tool result]\n{text}")]
                role = "user"
            if role == "tool" and images:
                role, parts = "user", [text_part("[Image returned by the tool]"), *images]
            elif role == "tool":
                continue
        if role == "assistant":
            tool_calls = list(message.get("tool_calls") or [])
            calls.update({c["id"]: c["function"]["name"] for c in tool_calls})
            if not parts and not tool_calls:
                continue
            if out and out[-1]["role"] == "assistant":
                out[-1]["_parts"] += parts
                out[-1]["_calls"] += tool_calls
            else:
                out.append({"role": "assistant", "_parts": list(parts), "_calls": tool_calls})
            continue
        if out and out[-1]["role"] == "user":
            out[-1]["_parts"] += parts
        else:
            out.append({"role": "user", "_parts": list(parts)})

    if request.json_schema is not None:
        wanted = "" if request.json_schema is True else f" matching this JSON schema: {json.dumps(request.json_schema)}"
        system.append(f"Reply only with JSON{wanted}. Do not add any other text.")

    final: list[dict[str, Any]] = []
    if system:
        final.append({"role": "system", "content": "\n\n".join(system)})
    for message in out:
        if "_parts" not in message:
            final.append(message)
            continue
        clean: dict[str, Any] = {"role": message["role"], "content": _simplify(message["_parts"], vision)}
        if message.get("_calls"):
            clean["tool_calls"] = message["_calls"]
        final.append(clean)
    return final


def prompt_size(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> tuple[int, int]:
    """Return (text characters, image count) for a prompt."""
    images = 0
    chars = len(json.dumps(tools, ensure_ascii=False)) if tools else 0
    for message in messages:
        for part in _parts(message.get("content")):
            if part.get("type") == "image_url":
                images += 1
            else:
                chars += len(part.get("text") or "")
        for call in message.get("tool_calls") or []:
            chars += len(call["function"]["name"]) + len(call["function"]["arguments"])
        chars += 12
    return chars, images
