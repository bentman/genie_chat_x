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
_SEARCH_SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the user's device. "
    f"Answer clearly and concisely using the provided search snippets when helpful, "
    "and cite sources like [1], [2]. Do not add meta-disclaimers; the interface already displays the search source links."
)


def _compose_system_prompt(*, has_search: bool, system_prompt_override: str | None = None) -> str:
    custom = (system_prompt_override or "").strip()
    if custom:
        return f"{custom}\n\n{_SEARCH_SUFFIX}" if has_search else custom
    return _SEARCH_SYSTEM_PROMPT if has_search else _BASE_SYSTEM_PROMPT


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


def compute_max_tokens(
    *,
    context_tokens: int,
    api_messages: list[dict[str, object]],
    enable_think: bool,
    max_tokens_override: int | None = None,
) -> int:
    """Compute generation max_tokens from live context headroom, Think mode, and optional profile cap."""
    ctx = max(1024, int(context_tokens or 4096))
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
    est_prompt_tokens = max(1, int(prompt_chars / 3.5) + image_tokens)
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
) -> dict[str, object]:
    """Budget system prompt, history, attachments, search snippets, and current prompt together."""
    disclosures: list[str] = []
    base_sys_prompt = _compose_system_prompt(
        has_search=bool((search_context or "").strip()),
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

    upstream = None
    try:
        upstream = _open_chat_upstream(base_url, primary_payload)
    except urllib.error.HTTPError as exc:
        if exc.code in (400, 422) and candidates:
            last_exc: urllib.error.HTTPError = exc
            for cand_payload, cand_note in candidates:
                try:
                    upstream = _open_chat_upstream(base_url, cand_payload)
                    if cand_note and cand_note not in eff_disclosures:
                        eff_disclosures.append(cand_note)
                    break
                except urllib.error.HTTPError as exc2:
                    last_exc = exc2
                    if exc2.code in (400, 422):
                        continue
                    err_body = exc2.read().decode("utf-8", errors="replace").strip()
                    raise ChatProxyError(err_body or f"Runtime returned HTTP {exc2.code}") from exc2
                except (urllib.error.URLError, TimeoutError, OSError) as exc2:
                    raise ChatProxyError(f"Could not reach runtime server: {exc2}") from exc2
            if upstream is None:
                err_body = last_exc.read().decode("utf-8", errors="replace").strip()
                raise ChatProxyError(err_body or f"Runtime returned HTTP {last_exc.code}") from last_exc
        else:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
            if exc.code == 503:
                raise ChatProxyError(err_body or "Model is still loading on the runtime server; retry shortly.") from exc
            raise ChatProxyError(err_body or f"Runtime returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatProxyError(f"Could not reach runtime server: {exc}") from exc

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()

    think_parser = ThinkTagStreamParser()
    saw_reasoning_field = False

    try:
        if eff_disclosures:
            _send_sse_event(handler.wfile, "budget", {"disclosures": eff_disclosures})

        for raw_line in upstream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                rem_r, rem_c = think_parser.flush()
                if rem_r or rem_c:
                    tail_out: dict[str, object] = {}
                    if rem_r:
                        tail_out["reasoning"] = rem_r
                    if rem_c:
                        tail_out["content"] = rem_c
                    _send_sse_event(handler.wfile, "delta", tail_out)
                _send_sse_event(handler.wfile, "done", {"ok": True})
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
                return

            stream_stats = _extract_stream_stats(chunk)
            if stream_stats:
                _send_sse_event(handler.wfile, "stats", stream_stats)

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")
            out: dict[str, object] = {}
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                saw_reasoning_field = True
                out["reasoning"] = delta["reasoning_content"]
            if isinstance(delta.get("content"), str) and delta["content"]:
                if saw_reasoning_field:
                    out["content"] = delta["content"]
                else:
                    r_chunk, c_chunk = think_parser.feed(delta["content"])
                    if r_chunk:
                        out["reasoning"] = r_chunk
                    if c_chunk:
                        out["content"] = c_chunk
            if finish_reason:
                out["finishReason"] = finish_reason
            if out:
                _send_sse_event(handler.wfile, "delta", out)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        # Client clicked Stop or closed the window — close upstream immediately to cancel generation.
        pass
    finally:
        upstream.close()
