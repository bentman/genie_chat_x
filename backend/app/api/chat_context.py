"""Conversation persistence and prompt/context budgeting."""

from __future__ import annotations

import datetime
import json
import os
import threading
import time
import uuid
from pathlib import Path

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
    "You have access to a `web_search` tool for external or current information, "
    "and an `open_url` tool to read a result's page when its snippet is not enough. "
    "When using returned results, cite sources like [1], [2]."
)

_SEARCH_SYSTEM_PROMPT = (
    "You are a helpful local assistant running on the user's device. "
    f"Answer clearly and concisely using the provided search snippets when helpful, "
    "and cite sources like [1], [2]. Do not add meta-disclaimers; the interface already displays the search source links."
)

def _compose_system_prompt(
    *,
    has_search: bool,
    has_search_tool: bool = False,
    system_prompt_override: str | None = None,
) -> str:
    today_line = f"Current date: {datetime.date.today().isoformat()}."
    custom = (system_prompt_override or "").strip()
    if custom:
        if has_search:
            return f"{custom}\n\n{today_line}\n\n{_SEARCH_SUFFIX}"
        if has_search_tool:
            return f"{custom}\n\n{today_line}\n\n{_AGENTIC_SEARCH_SUFFIX}"
        return f"{custom}\n\n{today_line}"
    if has_search:
        return f"{_SEARCH_SYSTEM_PROMPT} {today_line}"
    if has_search_tool:
        return f"{_BASE_SYSTEM_PROMPT} {today_line} {_AGENTIC_SEARCH_SUFFIX}"
    return f"{_BASE_SYSTEM_PROMPT} {today_line}"

def _default_conversations_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / "GenieChatX" / "conversations.json"

class ConversationStoreError(RuntimeError):
    """Raised when conversation data cannot be read safely."""

class ConversationStore:
    """Thread-safe atomic JSON store for saved conversations."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_conversations_path()
        self._lock = threading.Lock()

    def _read_all_unlocked(self) -> list[dict[str, object]]:
        if not self.path.is_file():
            return []
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
            if isinstance(data, list):
                return [c for c in data if isinstance(c, dict) and c.get("id")]
            backup = self.path.with_name(f"{self.path.stem}.{int(time.time())}.damaged.bak")
            try:
                backup.write_text(raw, encoding="utf-8")
            except OSError:
                pass
            raise ConversationStoreError(
                f"Conversation data is damaged: {self.path.name} must contain a JSON list."
            )
        except json.JSONDecodeError as exc:
            backup = self.path.with_name(f"{self.path.stem}.{int(time.time())}.damaged.bak")
            try:
                backup.write_text(raw, encoding="utf-8")
            except OSError:
                pass
            raise ConversationStoreError(
                f"Conversation data is damaged or unreadable: {self.path.name}"
            ) from exc
        except OSError as exc:
            raise ConversationStoreError(
                f"Conversation data could not be read: {self.path.name}"
            ) from exc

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
    # Use the whole loaded context, keeping a quarter (up to 32K tokens) for the reply; ~3 chars per token.
    return int((ctx - min(ctx // 4, 32_768)) * 3)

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

    # The reply may use all the room left; the model stops on its own. A profile setting still caps it.
    cap = int(max_tokens_override) if isinstance(max_tokens_override, int) and max_tokens_override > 0 else remaining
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
    max_user_only = int(remaining * 0.5)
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

    # Shares of what is left, so they grow with the loaded context: 55% for text attachments, 35% for search snippets.
    att_budget = int(remaining * 0.55) if text_attachments else 0
    search_budget = int(remaining * 0.35) if search_context else 0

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
