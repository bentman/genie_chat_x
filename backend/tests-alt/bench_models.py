"""Simple model benchmark and accuracy check against cached models.

Usage (from repo root):
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py --model granite
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py --include-qairt

Writes human-readable output to stdout and `backend/tests-alt/<YYYYMMDD_HHMMSS>_bench.log`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path

TESTS_ALT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_ALT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.search import SearchConfigStore
from app.server import create_http_server, create_services

TESTS = [
    {
        "name": "basic-prompt",
        "prompt": "What is 17 * 24? Reply with just the number.",
        "enableThink": False,
        "webSearch": False,
        "check": lambda txt, tools: "408" in txt,
    },
    {
        "name": "think-prompt",
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost in cents? Reply with the number and a one-sentence explanation."
        ),
        "enableThink": True,
        "webSearch": False,
        "check": lambda txt, tools: bool(re.search(r"\b5\b|\$0\.05|five\s+cents", txt, re.I)),
    },
    {
        "name": "search-prompt",
        "prompt": "What is the current latest stable Python 3 release version? Cite your source.",
        "enableThink": False,
        "webSearch": True,
        "check": lambda txt, tools: ("web_search" in tools) and bool(re.search(r"\b3\.1[2-9]\.\d+\b", txt)),
    },
]


def parse_sse_chat(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    timeout: float = 240.0,
) -> dict[str, object]:
    """Send a /api/chat request and collect SSE events, timing, and stats."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    t0 = time.perf_counter()
    first_delta_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools: list[str] = []
    disclosures: list[str] = []
    stats: dict[str, object] = {}
    error: str | None = None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            event_name = "message"
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line:
                    event_name = "message"
                    continue
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                try:
                    obj = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue

                if event_name == "delta":
                    if first_delta_t is None:
                        first_delta_t = time.perf_counter() - t0
                    if obj.get("content"):
                        content_parts.append(str(obj["content"]))
                    if obj.get("reasoning"):
                        reasoning_parts.append(str(obj["reasoning"]))
                elif event_name == "tool_start":
                    name = str(obj.get("name") or "")
                    if name:
                        tools.append(name)
                elif event_name == "budget":
                    for d in obj.get("disclosures") or []:
                        if d and d not in disclosures:
                            disclosures.append(str(d))
                elif event_name == "stats" and isinstance(obj, dict):
                    stats = obj
                elif event_name == "error":
                    error = str(obj.get("error") or obj)
    except urllib.error.HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.read().decode('utf-8', errors='replace')}"
    except Exception as exc:
        error = str(exc)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "ttft_s": round(first_delta_t, 2) if first_delta_t is not None else None,
        "content": "".join(content_parts).strip(),
        "reasoning_chars": len("".join(reasoning_parts).strip()),
        "tools": tools,
        "disclosures": disclosures,
        "stats": stats,
        "error": error,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark cached genie_chat_x models.")
    parser.add_argument("--model", help="Optional substring filter for model IDs.")
    parser.add_argument("--skip", help="Optional comma-separated substrings to skip.")
    parser.add_argument("--include-qairt", action="store_true", help="Include qualcomm/* AI Hub models.")
    parser.add_argument("--provider", default="searxng", help="Search provider for search-prompt (default: searxng).")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = TESTS_ALT_DIR / f"{stamp}_bench.log"

    def log(msg: str = "") -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    with tempfile.TemporaryDirectory(prefix="genie_bench_") as tmp:
        tmp_dir = Path(tmp)
        user_search = SearchConfigStore().get_raw()
        searxng_url = str(user_search.get("searxngUrl") or "http://127.0.0.1:8080")
        search_cfg_path = tmp_dir / "search_config.json"
        search_cfg_path.write_text(
            json.dumps(
                {
                    "defaultProvider": args.provider,
                    "maxResults": int(user_search.get("maxResults") or 5),
                    "includeWikipedia": False,
                    "searxngUrl": searxng_url,
                }
            ),
            encoding="utf-8",
        )

        svc = create_services(
            port=0,
            conversations_path=tmp_dir / "conversations.json",
            search_config_path=search_cfg_path,
        )
        server, svc = create_http_server(port=0, services=svc)
        threading.Thread(target=server.serve_forever, daemon=True).start()

        base_url = f"http://127.0.0.1:{svc.port}"
        headers = {
            "Content-Type": "application/json",
            "Host": f"127.0.0.1:{svc.port}",
            "Origin": base_url,
            "X-Session-Token": svc.session_token,
        }

        try:
            rt = svc.runtimes.get_active()
            all_models: list[str] = []
            for m in rt.list_installed_models():
                ext = m.get("externalModelId")
                if ext:
                    all_models.append(str(ext))
                    continue
                name = str(m.get("name") or "")
                precs = m.get("precisions") or []
                if rt.runtime_id != "geniex" and precs:
                    all_models.extend(f"{name}:{p}" for p in precs)
                elif name:
                    all_models.append(name)
            skips = [s.strip().lower() for s in str(args.skip or "").split(",") if s.strip()]
            models = [
                m for m in all_models
                if (args.include_qairt or not m.startswith("qualcomm/"))
                and (not args.model or args.model.lower() in m.lower())
                and not any(s in m.lower() for s in skips)
            ]

            log(f"=== genie_chat_x Model Benchmark ({stamp}) ===")
            log(f"Runtime: {rt.runtime_id} | Search: {args.provider} ({searxng_url})")
            log(f"Models ({len(models)}): {', '.join(models) or 'none'}")
            log()

            if not models:
                log("No matching cached models found.")
                return 1

            if rt.runtime_id == "geniex":
                rt.ensure_started(app_origin=base_url)
            else:
                rt.ensure_started(app_origin=base_url, model=models[0])

            rows: list[dict[str, object]] = []
            for model in models:
                log(f"--- {model} ---")
                for test in TESTS:
                    payload: dict[str, object] = {
                        "model": model,
                        "prompt": test["prompt"],
                        "history": [],
                        "attachments": [],
                        "enableThink": test["enableThink"],
                        "webSearch": test["webSearch"],
                    }
                    if test["webSearch"]:
                        payload["searchProvider"] = args.provider

                    res = parse_sse_chat(f"{base_url}/api/chat", headers, payload)
                    passed = (not res["error"]) and bool(test["check"](res["content"], res["tools"]))
                    stats = res["stats"] if isinstance(res["stats"], dict) else {}
                    tok_s = stats.get("decodeTokPerSec")
                    rows.append({"model": model, "test": test["name"], "passed": passed, "tok_s": tok_s, **res})

                    status = "PASS" if passed else "FAIL"
                    preview = str(res["content"]).replace("\n", " ")[:140]
                    log(
                        f"  [{test['name']:<13}] {status} | {res['elapsed_s']:>6}s "
                        f"(ttft={res['ttft_s']}s, tok/s={tok_s}, think={res['reasoning_chars']}ch, tools={res['tools']})"
                    )
                    if res["disclosures"]:
                        log(f"    disclosures: {res['disclosures']}")
                    if res["error"]:
                        log(f"    ERROR: {res['error']}")
                    else:
                        log(f"    reply: {preview}")
                log()

            log("=== Summary ===")
            log(f"{'Model':<46} {'Test':<14} {'Pass':<6} {'Time':>7} {'TTFT':>7} {'Tok/s':>7}")
            log("-" * 92)
            for r in rows:
                ttft = f"{r['ttft_s']}s" if r["ttft_s"] is not None else "-"
                tok = f"{r['tok_s']}" if r["tok_s"] is not None else "-"
                log(
                    f"{str(r['model']):<46} {str(r['test']):<14} "
                    f"{('PASS' if r['passed'] else 'FAIL'):<6} {str(r['elapsed_s']) + 's':>7} {ttft:>7} {tok:>7}"
                )
            log(f"\nLog written to: {log_path}")
        finally:
            try:
                svc.runtimes.get_active().stop_owned()
            except Exception as exc:
                log(f"Warning stopping owned runtime: {exc}")
            server.shutdown()
            server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
