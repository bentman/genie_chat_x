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
_SEARCH_SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the user's device. "
    "Answer clearly and concisely. Use the provided search snippets when helpful, "
    "cite sources like [1], [2], and note that web answers are based on search snippets."
)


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

    def create_conversation(self, title: str = "New Chat", model: str = "") -> dict[str, object]:
        now = time.time()
        conv = {
            "id": uuid.uuid4().hex[:12],
            "title": (title or "New Chat").strip()[:80],
            "model": model,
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
                    if auto_title and (c.get("title") in ("New Chat", "", None)):
                        c["title"] = auto_title.strip()[:60] or "New Chat"
                    self._write_all_unlocked(items)
                    return c
        return None


def budget_context(
    *,
    history: list[dict[str, object]],
    attachments: list[dict[str, object]],
    search_context: str,
    user_prompt: str,
    max_prompt_chars: int = DEFAULT_PROMPT_CHAR_BUDGET,
) -> dict[str, object]:
    """Budget system prompt, history, attachments, search snippets, and current prompt together."""
    disclosures: list[str] = []
    base_sys_prompt = _SEARCH_SYSTEM_PROMPT if (search_context or "").strip() else _BASE_SYSTEM_PROMPT
    remaining = max(1_000, max_prompt_chars - len(base_sys_prompt))

    clean_prompt = (user_prompt or "").strip()
    max_user_only = min(4_500, int(remaining * 0.5))
    if len(clean_prompt) > max_user_only:
        clean_prompt = clean_prompt[:max_user_only]
        disclosures.append(f"Current prompt was truncated to {max_user_only:,} characters.")
    remaining -= len(clean_prompt)

    # Reserve up to 42% of remaining budget for attachments, up to 24% for search snippets.
    att_budget = min(4_200, int(remaining * 0.55)) if attachments else 0
    search_budget = min(2_200, int(remaining * 0.35)) if search_context else 0

    attachment_blocks: list[str] = []
    if attachments and att_budget > 120:
        per_file = max(200, att_budget // len(attachments))
        used_att = 0
        for att in attachments:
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
    elif attachments:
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

    active_sys_prompt = _SEARCH_SYSTEM_PROMPT if trimmed_search else _BASE_SYSTEM_PROMPT
    sys_msg = {"role": "system", "content": active_sys_prompt}

    api_messages = [sys_msg, *kept_prior, {"role": "user", "content": "\n\n".join(current_parts)}]
    return {
        "apiMessages": api_messages,
        "truncated": len(disclosures) > 0,
        "disclosures": disclosures,
    }


def _send_sse_event(wfile, event_name: str, payload: object) -> None:
    line = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode("utf-8")
    wfile.write(line)
    wfile.flush()


def proxy_chat_stream(
    handler: BaseHTTPRequestHandler,
    *,
    base_url: str = GENIEX_BASE_URL,
    model: str,
    api_messages: list[dict[str, str]],
    enable_think: bool,
    disclosures: list[str],
    max_tokens: int = 1536,
) -> None:
    """Proxy SSE chat completions from `geniex serve` to the browser, handling disconnect/Stop cleanly."""
    payload = json.dumps(
        {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "enable_think": bool(enable_think),
            "max_tokens": max_tokens,
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
    )

    try:
        upstream = urllib.request.urlopen(req, timeout=120)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace").strip()
        raise ChatProxyError(err_body or f"GenieX returned HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ChatProxyError(f"Could not reach GenieX server: {exc}") from exc

    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()

    try:
        if disclosures:
            _send_sse_event(handler.wfile, "budget", {"disclosures": disclosures})

        for raw_line in upstream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                _send_sse_event(handler.wfile, "done", {"ok": True})
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")
            out: dict[str, object] = {}
            if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
                out["reasoning"] = delta["reasoning_content"]
            if isinstance(delta.get("content"), str) and delta["content"]:
                out["content"] = delta["content"]
            if finish_reason:
                out["finishReason"] = finish_reason
            if out:
                _send_sse_event(handler.wfile, "delta", out)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        # Client clicked Stop or closed the window — close upstream immediately to cancel generation.
        pass
    finally:
        upstream.close()
