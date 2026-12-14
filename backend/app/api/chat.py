"""GenieX chat proxy with agentic web search and streaming responses."""

from __future__ import annotations

import inspect
import json
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler

from app.api.geniex import GENIEX_BASE_URL
from app.api.search import SearchError
from app.api.chat_context import (
    _AGENTIC_SEARCH_SUFFIX,
    DEFAULT_PROMPT_CHAR_BUDGET,
    ConversationStore,
    ConversationStoreError,
    _compose_system_prompt,
    _estimate_messages_tokens,
    budget_context,
    compute_max_tokens,
    compute_prompt_char_budget,
    has_image_attachments,
)


WEB_SEARCH_TOOL: dict[str, object] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information, facts, or documentation.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query (supports exact quotes and search operators such as site:).",
                }
            },
            "required": ["query"],
        },
    },
}


class ChatProxyError(RuntimeError):
    """Raised when chat input or upstream GenieX proxy fails."""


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
        self.body = _read_error_body(last_exc)
        super().__init__(str(last_exc))


def _read_error_body(exc: urllib.error.HTTPError) -> str:
    """Read a rejected response's body and close its connection."""
    try:
        return exc.read().decode("utf-8", errors="replace").strip()
    finally:
        exc.close()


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
                    last_exc.close()
                    return upstream
                except urllib.error.HTTPError as exc2:
                    last_exc.close()
                    last_exc = exc2
                    if exc2.code in (400, 422):
                        continue
                    err_body = _read_error_body(exc2)
                    raise ChatProxyError(err_body or f"Runtime returned HTTP {exc2.code}") from exc2
                except (urllib.error.URLError, TimeoutError, OSError) as exc2:
                    last_exc.close()
                    raise ChatProxyError(f"Could not reach runtime server: {exc2}") from exc2
            raise _AllFallbacksRejectedError(last_exc) from last_exc
        err_body = _read_error_body(exc)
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


def _parse_search_tool_query(raw_args: str) -> str:
    query = ""
    try:
        parsed = json.loads(raw_args)
        if isinstance(parsed, dict):
            query = str(parsed.get("query") or parsed.get("q") or "")
    except json.JSONDecodeError:
        query = ""
    clean = " ".join(query.split()).strip()[:240]
    return clean


def _compute_tool_search_char_budget(
    hit_count: int,
    context_tokens: int,
    api_messages: list[dict[str, object]] | None = None,
) -> int:
    """Scale tool snippet char budget with result count while capping for live context headroom."""
    scaled = max(2400, hit_count * 480)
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
        err_body = exc.body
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
    max_tool_rounds: int = 3,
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
            if callable(search_fn) and "distill" in inspect.signature(search_fn).parameters:
                search_res = search_fn(clean_q, distill=True)  # type: ignore[operator]
            else:
                search_res = search_fn(clean_q)  # type: ignore[operator]
        except (SearchError, RuntimeError, OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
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

            # Execute up to 5 search calls per round cleanly with deduplicated citation indices.
            chosen_calls = list(raw_calls[:5])  # type: ignore[index]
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
                query = _parse_search_tool_query(raw_args)
                if not query:
                    err_msg = "Web search arguments did not include a usable query."
                    _send_sse_event(
                        handler.wfile,
                        "tool_result",
                        {
                            "id": call_id,
                            "name": "web_search",
                            "query": "",
                            "results": [],
                            "warnings": [],
                            "error": err_msg,
                        },
                    )
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "name": "web_search",
                            "content": err_msg,
                        }
                    )
                    continue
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
                except (SearchError, RuntimeError, OSError, TimeoutError, urllib.error.URLError, json.JSONDecodeError) as exc:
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
