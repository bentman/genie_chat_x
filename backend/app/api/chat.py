"""Saved conversations, combined context budgeting, and proxied GenieX SSE chat."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from app.api.geniex import GENIEX_BASE_URL

DEFAULT_PROMPT_CHAR_BUDGET = 10_500
_BASE_SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the user's device. "
    "Answer clearly and concisely."
)
_SEARCH_SUFFIX = (
    "Use the provided search snippets when helpful, and cite sources like [1], [2]. "
    "Do not add meta-disclaimers; the interface already displays the search source links."
)
_AGENTIC_SEARCH_SUFFIX = (
    "You have access to a `web_search` tool for current facts, events, or external information. "
    "Call `web_search` when fresh or external facts are helpful, or whenever the user asks to search, verify, or check again "
    "(including after mentioning changed search settings or result count). "
    "When calling `web_search`, build a short, self-contained query from chat history resolving pronouns/topics rather than claiming you cannot see external results, "
    "never include private attached file contents in the query, and cite returned results like [1], [2]. "
    "Only use [1], [2] citations when `web_search` returned results in the current turn — never invent or reuse citations when answering directly. "
    "Do not add meta-disclaimers; the interface already displays the search source links."
)
_SEARCH_SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the user's device. "
    f"Answer clearly and concisely using the provided search snippets when helpful, "
    "and cite sources like [1], [2]. Do not add meta-disclaimers; the interface already displays the search source links."
)

WEB_SEARCH_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Search the web for recent facts, documentation, or entities. "
            "Pass a concise, self-contained query resolving pronouns from prior turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise web search query (plain keywords, 2-12 words).",
                }
            },
            "required": ["query"],
        },
    },
}


def _compose_system_prompt(
    *,
    has_search: bool,
    has_search_tool: bool = False,
    system_prompt_override: str | None = None,
) -> str:
    custom = (system_prompt_override or "").strip()
    if custom:
        if has_search:
            return f"{custom}\n\n{_SEARCH_SUFFIX}"
        if has_search_tool:
            return f"{custom}\n\n{_AGENTIC_SEARCH_SUFFIX}"
        return custom
    if has_search:
        return _SEARCH_SYSTEM_PROMPT
    if has_search_tool:
        return f"{_BASE_SYSTEM_PROMPT} {_AGENTIC_SEARCH_SUFFIX}"
    return _BASE_SYSTEM_PROMPT


class ChatProxyError(RuntimeError):
    """Raised when chat input or upstream GenieX proxy fails."""


def _default_conversations_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / "GenieChatX" / "conversations.json"


class ConversationStore:
    """Thread-safe atomic JSON store for saved conversations."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_conversations_path()
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> list[dict[str, object]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [c for c in data if isinstance(c, dict) and c.get("id")]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _write_all_unlocked(self, conversations: list[dict[str, object]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(conversations, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def list_conversations(self) -> list[dict[str, object]]:
        with self._lock:
            items = self._read_all_unlocked()
            items.sort(key=lambda c: float(c.get("updatedAt") or 0), reverse=True)
            return [
                {
                    "id": c["id"],
                    "title": c.get("title") or "New Chat",
                    "model": c.get("model") or "",
                    "runtime": c.get("runtime") or "",
                    "updatedAt": c.get("updatedAt") or 0,
                    "messageCount": len(c.get("messages") or []),
                }
                for c in items
            ]

    def get_conversation(self, conv_id: str) -> dict[str, object] | None:
        with self._lock:
            for c in self._read_all_unlocked():
                if c["id"] == conv_id:
                    return json.loads(json.dumps(c))
            return None

    def create_conversation(
        self,
        title: str = "New Chat",
        model: str = "",
        runtime: str = "",
    ) -> dict[str, object]:
        now = time.time()
        conv = {
            "id": uuid.uuid4().hex[:12],
            "title": (title or "New Chat").strip()[:80],
            "model": model,
            "runtime": runtime,
            "createdAt": now,
            "updatedAt": now,
            "messages": [],
        }
        with self._lock:
            items = self._read_all_unlocked()
            items.insert(0, conv)
            self._write_all_unlocked(items)
        return conv

    def rename_conversation(self, conv_id: str, title: str) -> dict[str, object] | None:
        clean = (title or "").strip()[:80]
        if not clean:
            raise ValueError("Conversation title cannot be empty.")
        with self._lock:
            items = self._read_all_unlocked()
            for c in items:
                if c["id"] == conv_id:
                    c["title"] = clean
                    c["updatedAt"] = time.time()
                    self._write_all_unlocked(items)
                    return c
        return None

    def delete_conversation(self, conv_id: str) -> bool:
        with self._lock:
            items = self._read_all_unlocked()
            remaining = [c for c in items if c["id"] != conv_id]
            if len(remaining) == len(items):
                return False
            self._write_all_unlocked(remaining)
            return True

    def save_messages(
        self,
        conv_id: str,
        messages: list[dict[str, object]],
        *,
        model: str | None = None,
        runtime: str | None = None,
        auto_title: str | None = None,
    ) -> dict[str, object] | None:
        with self._lock:
            items = self._read_all_unlocked()
            for c in items:
                if c["id"] == conv_id:
                    c["messages"] = messages
                    c["updatedAt"] = time.time()
                    if model is not None:
                        c["model"] = model
                    if runtime is not None:
                        c["runtime"] = runtime
                    if auto_title and (c.get("title") in ("New Chat", "", None)):
                        c["title"] = auto_title.strip()[:60] or "New Chat"
                    self._write_all_unlocked(items)
                    return c
        return None


def compute_prompt_char_budget(context_tokens: int, *, enable_think: bool = False) -> int:
    """Derive a safe prompt character budget from the runtime's allocated context window."""
    ctx = max(2048, int(context_tokens or 4096))
    if ctx <= 4096:
        return DEFAULT_PROMPT_CHAR_BUDGET
    if ctx <= 8192:
        return 16_000
    return min(48_000, int(ctx * 1.75))


def _estimate_messages_tokens(api_messages: list[dict[str, object]]) -> int:
    """Estimate prompt tokens from serialized chat messages and image attachments."""
    prompt_chars = 0
    image_tokens = 0
    for m in api_messages:
        prompt_chars += 24
        content = m.get("content")
        if isinstance(content, list):
            for part in content:
                if not isinstance(part, dict):
                    continue
                if part.get("type") == "text":
                    prompt_chars += len(str(part.get("text") or ""))
                elif part.get("type") == "image_url":
                    image_tokens += 512
        else:
            prompt_chars += len(str(content or ""))
    return max(1, int(prompt_chars / 3.5) + image_tokens)


def compute_max_tokens(
    *,
    context_tokens: int,
    api_messages: list[dict[str, object]],
    enable_think: bool,
    max_tokens_override: int | None = None,
) -> int:
    """Compute generation max_tokens from live context headroom, Think mode, and optional profile cap."""
    ctx = max(1024, int(context_tokens or 4096))
    est_prompt_tokens = _estimate_messages_tokens(api_messages)
    remaining = max(256, ctx - est_prompt_tokens - 128)

    if isinstance(max_tokens_override, int) and max_tokens_override > 0:
        cap = int(max_tokens_override)
    elif enable_think:
        cap = 6144 if ctx >= 16384 else (4096 if ctx >= 8192 else 2560)
    else:
        cap = 4096 if ctx >= 16384 else (3072 if ctx >= 8192 else 1536)

    return max(256, min(remaining, cap))


def _is_valid_image_attachment(item: object) -> bool:
    return (
        isinstance(item, dict)
        and str(item.get("kind") or "") == "image"
        and str(item.get("dataUrl") or "").startswith("data:image/")
    )


def has_image_attachments(attachments: list[dict[str, object]]) -> bool:
    """Return True when attachments contain at least one valid image data URL."""
    return any(_is_valid_image_attachment(a) for a in attachments)


def budget_context(
    *,
    history: list[dict[str, object]],
    attachments: list[dict[str, object]],
    search_context: str,
    user_prompt: str,
    max_prompt_chars: int = DEFAULT_PROMPT_CHAR_BUDGET,
    system_prompt_override: str | None = None,
    has_search_tool: bool = False,
) -> dict[str, object]:
    """Budget system prompt, history, attachments, search snippets, and current prompt together."""
    disclosures: list[str] = []
    base_sys_prompt = _compose_system_prompt(
        has_search=bool((search_context or "").strip()),
        has_search_tool=has_search_tool,
        system_prompt_override=system_prompt_override,
    )
    remaining = max(1_000, max_prompt_chars - len(base_sys_prompt))

    clean_prompt = (user_prompt or "").strip()
    max_user_only = min(4_500, int(remaining * 0.5))
    if len(clean_prompt) > max_user_only:
        clean_prompt = clean_prompt[:max_user_only]
        disclosures.append(f"Current prompt was truncated to {max_user_only:,} characters.")
    remaining -= len(clean_prompt)

    # Separate text documents from image attachments.
    text_attachments = [
        a for a in attachments
        if isinstance(a, dict) and str(a.get("kind") or "text") != "image"
    ]
    raw_images = [a for a in attachments if _is_valid_image_attachment(a)]
    kept_images = raw_images[:3]
    if len(raw_images) > 3:
        disclosures.append(f"Omitted {len(raw_images) - 3} extra image(s); max 3 images per message.")

    # Reserve up to 42% of remaining budget for text attachments, up to 24% for search snippets.
    att_budget = min(4_200, int(remaining * 0.55)) if text_attachments else 0
    search_budget = min(2_200, int(remaining * 0.35)) if search_context else 0

    attachment_blocks: list[str] = []
    if text_attachments and att_budget > 120:
        per_file = max(200, att_budget // len(text_attachments))
        used_att = 0
        for att in text_attachments:
            name = str(att.get("filename") or "file")
            text = str(att.get("text") or "")
            if att.get("truncated"):
                disclosures.append(f"'{name}' exceeded upload cap and was pre-truncated.")
            allow = min(per_file, att_budget - used_att)
            if allow < 80:
                disclosures.append(f"'{name}' was omitted due to combined context budget.")
                continue
            if len(text) > allow:
                text = text[:allow]
                disclosures.append(f"'{name}' trimmed to {allow:,} chars to fit context budget.")
            block = f"[Attached file: {name}]\n{text}\n[/Attached file]"
            attachment_blocks.append(block)
            used_att += len(block)
        remaining = max(0, remaining - used_att)
    elif text_attachments:
        disclosures.append("Attached files were omitted because the prompt consumed the context budget.")

    trimmed_search = ""
    if search_context and search_budget > 100 and remaining > 120:
        allow_search = min(search_budget, remaining)
        if len(search_context) > allow_search:
            trimmed_search = search_context[:allow_search].rstrip() + "…"
            disclosures.append(f"Search snippets trimmed to {allow_search:,} chars to fit context budget.")
        else:
            trimmed_search = search_context
        remaining = max(0, remaining - len(trimmed_search))
    elif search_context:
        disclosures.append("Search snippets were omitted due to context budget.")

    # Fill remaining budget with newest-first prior turns (ignoring failed/empty turns).
    valid_prior = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in history
        if isinstance(m, dict)
        and m.get("role") in ("user", "assistant")
        and isinstance(m.get("content"), str)
        and m["content"].strip()
        and not m.get("error")
    ]

    kept_prior: list[dict[str, str]] = []
    dropped_turns = 0
    for msg in reversed(valid_prior):
        msg_len = len(msg["content"])
        if msg_len <= remaining:
            kept_prior.append(msg)
            remaining -= msg_len
        else:
            dropped_turns += 1
    kept_prior.reverse()

    if dropped_turns > 0:
        disclosures.append(f"Omitted {dropped_turns} older message(s) to preserve context space.")

    current_parts: list[str] = []
    if attachment_blocks:
        current_parts.append("\n\n".join(attachment_blocks))
    if trimmed_search:
        current_parts.append(
            f"{trimmed_search}\n\nUse the search snippets above if helpful and cite sources like [1], [2]."
        )
    current_parts.append(clean_prompt)

    active_sys_prompt = _compose_system_prompt(
        has_search=bool(trimmed_search),
        has_search_tool=has_search_tool,
        system_prompt_override=system_prompt_override,
    )
    sys_msg = {"role": "system", "content": active_sys_prompt}

    user_text = "\n\n".join(current_parts)
    if kept_images:
        user_content: object = [
            {"type": "text", "text": user_text},
            *[
                {"type": "image_url", "image_url": {"url": str(img["dataUrl"])}}
                for img in kept_images
            ],
        ]
    else:
        user_content = user_text

    api_messages = [sys_msg, *kept_prior, {"role": "user", "content": user_content}]
    return {
        "apiMessages": api_messages,
        "truncated": len(disclosures) > 0,
        "disclosures": disclosures,
        "hasImages": bool(kept_images),
    }


class ThinkTagStreamParser:
    """Incremental parser splitting inline <think>...</think> blocks from streamed content."""

    def __init__(self) -> None:
        self.in_think = False
        self._buf = ""

    def _trailing_prefix_len(self, text: str, tag: str) -> int:
        max_check = min(len(text), len(tag) - 1)
        for length in range(max_check, 0, -1):
            if tag.startswith(text[-length:]):
                return length
        return 0

    def feed(self, text: str) -> tuple[str, str]:
        if not text:
            return "", ""
        self._buf += text
        reasoning_parts: list[str] = []
        content_parts: list[str] = []

        while self._buf:
            if not self.in_think:
                idx = self._buf.find("<think>")
                if idx != -1:
                    if idx > 0:
                        content_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len("<think>"):]
                    self.in_think = True
                    continue
                hold = self._trailing_prefix_len(self._buf, "<think>")
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    content_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break
            else:
                idx = self._buf.find("</think>")
                if idx != -1:
                    if idx > 0:
                        reasoning_parts.append(self._buf[:idx])
                    self._buf = self._buf[idx + len("</think>"):]
                    self.in_think = False
                    # Trim a single leading newline immediately after </think> if present.
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    continue
                hold = self._trailing_prefix_len(self._buf, "</think>")
                emit_len = len(self._buf) - hold
                if emit_len > 0:
                    reasoning_parts.append(self._buf[:emit_len])
                    self._buf = self._buf[emit_len:]
                break

        return "".join(reasoning_parts), "".join(content_parts)

    def flush(self) -> tuple[str, str]:
        rem = self._buf
        self._buf = ""
        if not rem:
            return "", ""
        return (rem, "") if self.in_think else ("", rem)


def _send_sse_event(wfile, event_name: str, payload: object) -> None:
    line = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
    wfile.write(line)
    wfile.flush()


def _open_chat_upstream(base_url: str, payload_dict: dict[str, object]) -> object:
    payload = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    return urllib.request.urlopen(req, timeout=120)


def _extract_stream_error(chunk: dict[str, object]) -> str | None:
    err = chunk.get("error")
    if not err:
        return None
    if isinstance(err, dict):
        msg = str(err.get("message") or err.get("error") or err)
        code = chunk.get("code") or err.get("code")
        return f"{msg} (code {code})" if code is not None and str(code) not in msg else msg
    code = chunk.get("code")
    return f"{err} (code {code})" if code is not None else str(err)


def _extract_stream_stats(chunk: dict[str, object]) -> dict[str, object] | None:
    timings = chunk.get("timings")
    usage = chunk.get("usage")
    if not isinstance(timings, dict) and not isinstance(usage, dict):
        return None
    stats: dict[str, object] = {}
    if isinstance(timings, dict):
        pred_tps = timings.get("predicted_per_second")
        prompt_tps = timings.get("prompt_per_second")
        if isinstance(pred_tps, (int, float)) and pred_tps > 0:
            stats["decodeTokPerSec"] = round(float(pred_tps), 1)
        if isinstance(prompt_tps, (int, float)) and prompt_tps > 0:
            stats["promptTokPerSec"] = round(float(prompt_tps), 1)
        if isinstance(timings.get("predicted_n"), int):
            stats["completionTokens"] = int(timings["predicted_n"])
        if isinstance(timings.get("prompt_n"), int):
            stats["promptTokens"] = int(timings["prompt_n"])
    if isinstance(usage, dict):
        if isinstance(usage.get("completion_tokens"), int):
            stats["completionTokens"] = int(usage["completion_tokens"])
        if isinstance(usage.get("prompt_tokens"), int):
            stats["promptTokens"] = int(usage["prompt_tokens"])
        ptd = usage.get("prompt_tokens_details")
        if isinstance(ptd, dict) and isinstance(ptd.get("cached_tokens"), int):
            stats["cachedTokens"] = int(ptd["cached_tokens"])
    return stats or None


class _AllFallbacksRejectedError(RuntimeError):
    """Raised when both primary and fallback requests failed with HTTP 400 or 422."""

    def __init__(self, last_exc: urllib.error.HTTPError) -> None:
        self.last_exc = last_exc
        super().__init__(str(last_exc))


def _open_with_fallbacks(
    base_url: str,
    primary_payload: dict[str, object],
    candidates: list[tuple[dict[str, object], str]],
    eff_disclosures: list[str],
) -> object:
    try:
        return _open_chat_upstream(base_url, primary_payload)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422):
            last_exc: urllib.error.HTTPError = exc
            for cand_payload, cand_note in candidates:
                try:
                    upstream = _open_chat_upstream(base_url, cand_payload)
                    if cand_note and cand_note not in eff_disclosures:
                        eff_disclosures.append(cand_note)
                    return upstream
                except urllib.error.HTTPError as exc2:
                    last_exc = exc2
                    if exc2.code in (400, 422):
                        continue
                    err_body = exc2.read().decode("utf-8", errors="replace").strip()
                    raise ChatProxyError(err_body or f"Runtime returned HTTP {exc2.code}") from exc2
                except (urllib.error.URLError, TimeoutError, OSError) as exc2:
                    raise ChatProxyError(f"Could not reach runtime server: {exc2}") from exc2
            raise _AllFallbacksRejectedError(last_exc) from last_exc
        err_body = exc.read().decode("utf-8", errors="replace").strip()
        if exc.code == 503:
            raise ChatProxyError(err_body or "Model is still loading on the runtime server; retry shortly.") from exc
        raise ChatProxyError(err_body or f"Runtime returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatProxyError(f"Could not reach runtime server: {exc}") from exc


def _stream_upstream_round(
    handler: BaseHTTPRequestHandler,
    upstream: object,
    *,
    step_index: int = 0,
    emit_stats: bool = True,
) -> dict[str, object]:
    """Stream one upstream /v1/chat/completions response, collecting content and tool calls."""
    think_parser = ThinkTagStreamParser()
    saw_reasoning_field = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_acc: dict[int, dict[str, str]] = {}
    last_stats: dict[str, object] | None = None

    def _emit_delta(out: dict[str, object]) -> None:
        if "reasoning" in out:
            out["stepIndex"] = step_index
        _send_sse_event(handler.wfile, "delta", out)

    try:
        for raw_line in upstream:  # type: ignore[attr-defined]
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                rem_r, rem_c = think_parser.flush()
                if rem_r or rem_c:
                    tail_out: dict[str, object] = {}
                    if rem_r:
                        reasoning_parts.append(rem_r)
                        tail_out["reasoning"] = rem_r
                    if rem_c and not tool_acc:
                        content_parts.append(rem_c)
                        tail_out["content"] = rem_c
                    if tail_out:
                        _emit_delta(tail_out)
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue

            stream_err = _extract_stream_error(chunk)
            if stream_err:
                _send_sse_event(handler.wfile, "error", {"error": stream_err})
                return {
                    "content": "".join(content_parts),
                    "reasoning": "".join(reasoning_parts),
                    "toolCalls": [],
                    "stats": last_stats,
                    "streamError": stream_err,
                }

            stream_stats = _extract_stream_stats(chunk)
            if stream_stats:
                last_stats = stream_stats
                if emit_stats:
                    _send_sse_event(handler.wfile, "stats", stream_stats)

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")

            raw_tcs = delta.get("tool_calls")
            if isinstance(raw_tcs, list):
                for raw_tc in raw_tcs:
                    if not isinstance(raw_tc, dict):
                        continue
                    idx = int(raw_tc.get("index", 0))
                    acc = tool_acc.setdefault(idx, {"id": "", "type": "function", "name": "", "arguments": ""})
                    if raw_tc.get("id"):
                        acc["id"] = str(raw_tc["id"])
                    if raw_tc.get("type"):
                        acc["type"] = str(raw_tc["type"])
                    fn = raw_tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            acc["name"] += str(fn["name"])
                        if isinstance(fn.get("arguments"), str):
                            acc["arguments"] += fn["arguments"]

            out: dict[str, object] = {}
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                saw_reasoning_field = True
                reasoning_parts.append(delta["reasoning_content"])
                out["reasoning"] = delta["reasoning_content"]
            if isinstance(delta.get("content"), str) and delta["content"] and not tool_acc:
                if saw_reasoning_field:
                    content_parts.append(delta["content"])
                    out["content"] = delta["content"]
                else:
                    r_chunk, c_chunk = think_parser.feed(delta["content"])
                    if r_chunk:
                        reasoning_parts.append(r_chunk)
                        out["reasoning"] = r_chunk
                    if c_chunk:
                        content_parts.append(c_chunk)
                        out["content"] = c_chunk
            if finish_reason and finish_reason != "tool_calls":
                out["finishReason"] = finish_reason
            if out:
                _emit_delta(out)
    finally:
        upstream.close()  # type: ignore[attr-defined]

    ordered_tools: list[dict[str, object]] = []
    for idx in sorted(tool_acc):
        tc = tool_acc[idx]
        call_id = tc["id"] or f"call_{uuid.uuid4().hex[:8]}"
        ordered_tools.append(
            {
                "id": call_id,
                "type": tc["type"] or "function",
                "function": {
                    "name": (tc["name"] or "web_search").strip(),
                    "arguments": tc["arguments"],
                },
            }
        )

    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "toolCalls": ordered_tools,
        "stats": last_stats,
        "streamError": None,
    }


def _parse_search_tool_query(raw_args: str, fallback_prompt: str) -> str:
    query = ""
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            query = str(parsed.get("query") or parsed.get("q") or "")
    except json.JSONDecodeError:
        query = ""
    clean = " ".join(query.split()).strip()[:240]
    if clean:
        return clean
    return " ".join((fallback_prompt or "").split()).strip()[:240]


def _compute_tool_search_char_budget(
    hit_count: int,
    context_tokens: int,
    api_messages: list[dict[str, object]] | None = None,
) -> int:
    """Scale tool snippet char budget with result count while capping for live context headroom."""
    scaled = min(6000, max(2400, hit_count * 480))
    ctx_cap = max(2400, context_tokens // 2) if context_tokens > 0 else 6000
    budget = min(scaled, ctx_cap)
    if api_messages and context_tokens > 0:
        est_tokens = _estimate_messages_tokens(api_messages)
        remaining_chars = max(800, int((context_tokens - est_tokens - 512) * 3.5))
        budget = min(budget, remaining_chars)
    return budget


def _format_tool_search_results(
    query: str,
    hits: list[dict[str, str]],
    *,
    seen_urls: set[str],
    next_index: int,
    max_chars: int = 2400,
) -> tuple[str, list[dict[str, object]], int]:
    """Deduplicate search hits, assign continuous [N] indices, and format bounded tool output."""
    lines = [f"Web search snippets for '{query}' (snippet-based summary; cite as [N]):"]
    total = len(lines[0])
    tagged_results: list[dict[str, object]] = []
    idx = next_index
    max_snippet = 280 if len(hits) > 6 else 320
    for item in hits:
        url = str(item.get("url") or "").strip()
        if not url or url in seen_urls:
            continue
        title = str(item.get("title") or url).strip()
        snippet = str(item.get("snippet") or "").strip()
        if len(snippet) > max_snippet:
            snippet = snippet[: max_snippet - 1].rstrip() + "…"
        block = f"[{idx}] {title} ({url}): {snippet}"
        if total + len(block) + 1 > max_chars:
            continue
        seen_urls.add(url)
        tagged_results.append({**item, "citationIndex": idx})
        lines.append(block)
        total += len(block) + 1
        idx += 1
    return "\n".join(lines), tagged_results, idx


def _merge_round_stats(s1: dict[str, object] | None, s2: dict[str, object] | None) -> dict[str, object] | None:
    if not s1:
        return s2
    if not s2:
        return s1
    merged = dict(s2)
    c1 = int(s1.get("completionTokens") or 0) if isinstance(s1.get("completionTokens"), int) else 0
    c2 = int(s2.get("completionTokens") or 0) if isinstance(s2.get("completionTokens"), int) else 0
    if c1 or c2:
        merged["completionTokens"] = c1 + c2
    return merged


def proxy_chat_stream(
    handler: BaseHTTPRequestHandler,
    *,
    base_url: str = GENIEX_BASE_URL,
    model: str,
    api_messages: list[dict[str, object]],
    enable_think: bool,
    disclosures: list[str],
    max_tokens: int = 1536,
    payload_override: dict[str, object] | None = None,
    fallback_payload: dict[str, object] | None = None,
    fallback_payloads: list[tuple[dict[str, object], str]] | None = None,
) -> None:
    """Proxy SSE chat completions from active runtime to the browser, handling disconnect/Stop cleanly."""
    primary_payload = payload_override or {
        "model": model,
        "messages": api_messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_think": bool(enable_think),
        "max_tokens": max_tokens,
    }
    eff_disclosures = list(disclosures)
    candidates: list[tuple[dict[str, object], str]] = (
        list(fallback_payloads)
        if fallback_payloads is not None
        else ([(fallback_payload, "")] if fallback_payload is not None else [])
    )

    try:
        upstream = _open_with_fallbacks(base_url, primary_payload, candidates, eff_disclosures)
    except _AllFallbacksRejectedError as exc:
        err_body = exc.last_exc.read().decode("utf-8", errors="replace").strip()
        raise ChatProxyError(err_body or f"Runtime returned HTTP {exc.last_exc.code}") from exc

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()

    try:
        if eff_disclosures:
            _send_sse_event(handler.wfile, "budget", {"disclosures": eff_disclosures})
        res = _stream_upstream_round(handler, upstream, step_index=0, emit_stats=True)
        if res["streamError"]:
            return
        _send_sse_event(handler.wfile, "done", {"ok": True})
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        pass


def _build_candidates(req_info: dict[str, object]) -> list[tuple[dict[str, object], str]]:
    fb_list = req_info.get("fallbackPayloads")
    if isinstance(fb_list, list):
        return [(p, str(note)) for p, note in fb_list]
    fb_single = req_info.get("fallbackPayload")
    return [(fb_single, "")] if isinstance(fb_single, dict) else []


def proxy_agentic_chat_stream(
    handler: BaseHTTPRequestHandler,
    *,
    base_url: str,
    build_request_fn: object,
    api_messages: list[dict[str, object]],
    user_prompt: str,
    context_tokens: int,
    enable_think: bool,
    max_tokens_override: int | None,
    disclosures: list[str],
    search_fn: object,
    fallback_budget_fn: object,
    force_direct_search: bool = False,
    max_tool_rounds: int = 2,
) -> None:
    """Execute Think -> Web Search -> Think -> Answer via OpenAI tool calls (with 400/422 & force fallback)."""
    eff_disclosures = list(disclosures)

    def _run_direct_search_and_stream(*, send_headers: bool, fallback_note: str | None = None) -> None:
        if send_headers:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
            handler.send_header("Cache-Control", "no-store")
            handler.end_headers()

        call_id = f"direct_{uuid.uuid4().hex[:8]}"
        clean_q = " ".join((user_prompt or "").split()).strip()[:240]
        _send_sse_event(handler.wfile, "tool_start", {"id": call_id, "name": "web_search", "query": clean_q})
        try:
            search_res = search_fn(clean_q)  # type: ignore[operator]
        except Exception as exc:
            _send_sse_event(
                handler.wfile,
                "tool_result",
                {"id": call_id, "name": "web_search", "query": clean_q, "results": [], "warnings": [], "error": str(exc)},
            )
            _send_sse_event(handler.wfile, "error", {"error": f"Web search failed: {exc}"})
            return

        raw_hits = search_res.get("results") or []
        seen_urls: set[str] = set()
        formatted_ctx, tagged_hits, _ = _format_tool_search_results(
            str(search_res.get("query") or clean_q),
            raw_hits,
            seen_urls=seen_urls,
            next_index=1,
            max_chars=_compute_tool_search_char_budget(len(raw_hits), context_tokens, api_messages),
        )
        _send_sse_event(
            handler.wfile,
            "tool_result",
            {
                "id": call_id,
                "name": "web_search",
                "query": str(search_res.get("query") or clean_q),
                "provider": search_res.get("provider"),
                "results": tagged_hits,
                "warnings": search_res.get("warnings") or [],
                "error": None,
            },
        )

        fb_budgeted = fallback_budget_fn(formatted_ctx)  # type: ignore[operator]
        fb_disclosures = list(eff_disclosures)
        if fallback_note and fallback_note not in fb_disclosures:
            fb_disclosures.append(fallback_note)
        for d in fb_budgeted.get("disclosures") or []:
            if d not in fb_disclosures:
                fb_disclosures.append(d)

        fb_max_tokens = compute_max_tokens(
            context_tokens=context_tokens,
            api_messages=fb_budgeted["apiMessages"],
            enable_think=enable_think,
            max_tokens_override=max_tokens_override,
        )
        fb_req = build_request_fn(  # type: ignore[operator]
            api_messages=fb_budgeted["apiMessages"],
            max_tokens=fb_max_tokens,
            tools=None,
        )
        for d in fb_req.get("disclosures") or []:
            if d not in fb_disclosures:
                fb_disclosures.append(d)
        if fb_disclosures:
            _send_sse_event(handler.wfile, "budget", {"disclosures": fb_disclosures})

        try:
            upstream_fb = _open_with_fallbacks(
                str(fb_req.get("baseUrl") or base_url),
                fb_req["payload"],
                _build_candidates(fb_req),
                fb_disclosures,
            )
        except (ChatProxyError, _AllFallbacksRejectedError) as exc:
            _send_sse_event(handler.wfile, "error", {"error": str(exc)})
            return

        res_fb = _stream_upstream_round(handler, upstream_fb, step_index=1, emit_stats=True)
        if res_fb["streamError"]:
            return
        _send_sse_event(handler.wfile, "done", {"ok": True, "usedWebSearch": True})

    if force_direct_search:
        try:
            _run_direct_search_and_stream(send_headers=True)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        return

    # Round 0: Think and decide whether to call web_search (fallback to direct search if tools fail with 400/422)
    r0_max_tokens = compute_max_tokens(
        context_tokens=context_tokens,
        api_messages=api_messages,
        enable_think=enable_think,
        max_tokens_override=max_tokens_override,
    )
    r0_req = build_request_fn(  # type: ignore[operator]
        api_messages=api_messages,
        max_tokens=r0_max_tokens,
        tools=[WEB_SEARCH_TOOL] if max_tool_rounds >= 1 else None,
    )
    for d in r0_req.get("disclosures") or []:
        if isinstance(d, str) and d and d not in eff_disclosures:
            eff_disclosures.append(d)
    try:
        upstream_r0 = _open_with_fallbacks(
            str(r0_req.get("baseUrl") or base_url),
            r0_req["payload"],
            _build_candidates(r0_req),
            eff_disclosures,
        )
    except _AllFallbacksRejectedError:
        try:
            _run_direct_search_and_stream(
                send_headers=True,
                fallback_note="Runtime/model did not support tool calling; used direct web search.",
            )
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        return

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()

    try:
        if eff_disclosures:
            _send_sse_event(handler.wfile, "budget", {"disclosures": eff_disclosures})

        current_messages: list[dict[str, object]] = list(api_messages)
        seen_urls: set[str] = set()
        next_idx = 1
        merged_stats: dict[str, object] | None = None
        used_web_search = False
        total_rounds = max(0, max_tool_rounds) + 1

        for round_idx in range(total_rounds):
            allow_tools = round_idx < max_tool_rounds
            if round_idx == 0:
                upstream_round = upstream_r0
            else:
                r_max_tokens = compute_max_tokens(
                    context_tokens=context_tokens,
                    api_messages=current_messages,
                    enable_think=enable_think,
                    max_tokens_override=max_tokens_override,
                )
                r_req = build_request_fn(  # type: ignore[operator]
                    api_messages=current_messages,
                    max_tokens=r_max_tokens,
                    tools=[WEB_SEARCH_TOOL] if allow_tools else None,
                )
                r_disclosures: list[str] = []
                try:
                    upstream_round = _open_with_fallbacks(
                        str(r_req.get("baseUrl") or base_url),
                        r_req["payload"],
                        _build_candidates(r_req),
                        r_disclosures,
                    )
                except (ChatProxyError, _AllFallbacksRejectedError) as exc:
                    _send_sse_event(handler.wfile, "error", {"error": str(exc)})
                    return

                added_disc = False
                for d in [*(r_req.get("disclosures") or []), *r_disclosures]:
                    if isinstance(d, str) and d and d not in eff_disclosures:
                        eff_disclosures.append(d)
                        added_disc = True
                if added_disc:
                    _send_sse_event(handler.wfile, "budget", {"disclosures": eff_disclosures})

            round_res = _stream_upstream_round(handler, upstream_round, step_index=round_idx, emit_stats=False)
            if round_res["streamError"]:
                return
            merged_stats = _merge_round_stats(merged_stats, round_res["stats"])  # type: ignore[arg-type]

            raw_calls = round_res["toolCalls"] if allow_tools else []
            if not raw_calls:
                if merged_stats:
                    _send_sse_event(handler.wfile, "stats", merged_stats)
                _send_sse_event(handler.wfile, "done", {"ok": True, "usedWebSearch": used_web_search})
                return

            # Execute up to 2 search calls per round cleanly with deduplicated citation indices.
            chosen_calls = list(raw_calls[:2])  # type: ignore[index]
            tool_messages: list[dict[str, object]] = []
            for tc in chosen_calls:
                fn = tc.get("function") if isinstance(tc, dict) else {}
                call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
                fn_name = str((fn or {}).get("name") or "web_search")
                raw_args = str((fn or {}).get("arguments") or "")
                if fn_name != "web_search":
                    err_msg = f"Unsupported tool '{fn_name}'. Only 'web_search' is available."
                    tool_messages.append({"role": "tool", "tool_call_id": call_id, "name": fn_name, "content": err_msg})
                    continue

                used_web_search = True
                query = _parse_search_tool_query(raw_args, user_prompt)
                _send_sse_event(handler.wfile, "tool_start", {"id": call_id, "name": "web_search", "query": query})
                try:
                    search_res = search_fn(query)  # type: ignore[operator]
                    hits = search_res.get("results") or []
                    snippet_text, tagged_hits, next_idx = _format_tool_search_results(
                        str(search_res.get("query") or query),
                        hits,
                        seen_urls=seen_urls,
                        next_index=next_idx,
                        max_chars=_compute_tool_search_char_budget(len(hits), context_tokens, current_messages),
                    )
                    _send_sse_event(
                        handler.wfile,
                        "tool_result",
                        {
                            "id": call_id,
                            "name": "web_search",
                            "query": str(search_res.get("query") or query),
                            "provider": search_res.get("provider"),
                            "results": tagged_hits,
                            "warnings": search_res.get("warnings") or [],
                            "error": None,
                        },
                    )
                    tool_messages.append({"role": "tool", "tool_call_id": call_id, "name": "web_search", "content": snippet_text})
                except Exception as exc:
                    _send_sse_event(
                        handler.wfile,
                        "tool_result",
                        {
                            "id": call_id,
                            "name": "web_search",
                            "query": query,
                            "results": [],
                            "warnings": [],
                            "error": str(exc),
                        },
                    )
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": "web_search",
                            "content": f"Web search failed ({exc}). Answer using your existing knowledge without fabricating sources.",
                        }
                    )

            assistant_tool_msg: dict[str, object] = {
                "role": "assistant",
                "content": str(round_res["content"] or ""),
                "tool_calls": chosen_calls,
            }
            current_messages = [*current_messages, assistant_tool_msg, *tool_messages]
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        pass
