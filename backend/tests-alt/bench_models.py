"""Simple model benchmark and accuracy check against cached models.

Usage (from repo root):
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py --runtime geniex-npu,llama.cpp-gpu
    backend\\.venv\\Scripts\\python.exe -B backend\\tests-alt\\bench_models.py --runtime all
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
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

TESTS_ALT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_ALT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.geniex import get_memory_info
from app.api.search import SearchConfigStore
from app.environment import _probe_nvidia_smi
from app.server import create_http_server, create_services

CORE_TESTS = [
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

CAPITAL_TESTS = [
    {
        "name": "cap-q1",
        "prompt": "what is the capital of united states?",
        "enableThink": False,
        "webSearch": False,
        "check": lambda txt, tools: bool(re.search(r"washington", txt, re.I)),
    },
    {
        "name": "cap-q2",
        "prompt": "what other locations were considered as the capital for the united states?",
        "enableThink": False,
        "webSearch": True,
        "check": lambda txt, tools: bool(
            re.search(r"philadelphia|new york|baltimore|lancaster|annapolis|trenton|princeton|york", txt, re.I)
        ),
    },
    {
        "name": "cap-q3",
        "prompt": "what could the united states look like if philadelphia had been selected instead?",
        "enableThink": True,
        "webSearch": True,
        "check": lambda txt, tools: bool(re.search(r"philadelphia", txt, re.I)) and len(txt.strip()) >= 80,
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


def _resolve_requested_runtimes(raw: str | None, svc: object) -> list[str]:
    """Resolve CLI --runtime / --runtimes aliases to concrete RuntimeRegistry IDs."""
    env = getattr(svc, "environment", {}) or {}
    native_arch = str((env.get("os") or {}).get("nativeArch") or "unknown").lower()
    available = svc.runtimes.available_runtimes()  # type: ignore[attr-defined]
    usable_ids = [str(r["id"]) for r in available if r.get("usable")]
    all_arch_ids = [str(r["id"]) for r in available]

    if not raw or not raw.strip():
        return [svc.runtimes.get_active().runtime_id]  # type: ignore[attr-defined]

    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if "all" in tokens:
        return usable_ids or [svc.runtimes.get_active().runtime_id]  # type: ignore[attr-defined]

    gpu_rt = "llama-opencl" if native_arch == "arm64" else "llama-cuda"
    aliases = {
        "geniex-npu": "geniex",
        "geniex": "geniex",
        "llama.cpp-gpu": gpu_rt,
        "llama-gpu": gpu_rt,
        "llama-opencl": "llama-opencl",
        "llama-cuda": "llama-cuda",
        "llama.cpp-cpu": "llama-cpu",
        "llama-cpu": "llama-cpu",
    }
    resolved: list[str] = []
    for tok in tokens:
        rt_id = aliases.get(tok)
        if not rt_id:
            raise ValueError(
                f"Unknown runtime '{tok}'. Choose from: geniex-npu, llama.cpp-gpu, llama.cpp-cpu, "
                "geniex, llama-opencl, llama-cuda, llama-cpu, all."
            )
        if rt_id not in all_arch_ids:
            raise ValueError(f"Runtime '{rt_id}' (from '{tok}') is not applicable on {native_arch}.")
        if rt_id not in resolved:
            resolved.append(rt_id)
    return resolved


def describe_serving(rt: object, svc: object, model: str) -> list[str]:
    """How the model is being served: what the server was started with, and what it reports after loading."""
    status = rt.get_status(svc.environment)  # type: ignore[attr-defined]
    lines: list[str] = []
    if status.get("externalServer"):
        lines.append("server: already running, not started by this app (its start settings are unknown)")
    else:
        manager = getattr(rt, "manager", rt)
        args = [str(a) for a in getattr(getattr(manager, "_process", None), "args", None) or []]
        # The preset path is this app's own temporary file; its contents are listed below.
        if "--models-preset" in args:
            at = args.index("--models-preset")
            args[at:at + 2] = []
        if args:
            lines.append("command: " + " ".join([Path(args[0]).name, *args[1:]]))
        if rt.runtime_id != "geniex":  # type: ignore[attr-defined]
            port = urllib.parse.urlsplit(rt.base_url).port  # type: ignore[attr-defined]
            preset = rt.gguf_store.catalog_path.with_name(f"llama-preset-{port}.ini")  # type: ignore[attr-defined]
            if args and preset.is_file():
                settings = [ln for ln in preset.read_text(encoding="utf-8").splitlines() if " = " in ln and not ln.startswith("version")]
                lines.append("settings sent: " + ", ".join(settings))
                sent = {ln.split(" = ", 1)[0] for ln in settings}
                auto = [name for name in ("ctx-size", "gpu-layers") if name not in sent]
                if auto:
                    lines.append(f"left to llama: {', '.join(auto)}")

    profile = svc.profiles.resolve(model)  # type: ignore[attr-defined]
    effective = profile.get("effective") or {}
    layers = [str(src.get("name") or src.get("kind")) for src in profile.get("sources") or []]
    shown = {k: v for k, v in effective.items() if k != "systemPrompt" and v not in (None, {})}
    lines.append(f"profile ({' + '.join(layers) or 'none'}): {json.dumps(shown, ensure_ascii=False)}")

    ready = bool(status.get("serverRunning"))
    context = rt.effective_context_tokens(svc.environment, model=model, profile=effective) if ready else None  # type: ignore[attr-defined]
    loaded = [re.sub(r"^version:\s*", "", str(status.get("cliVersion") or "version unknown"))]
    if not ready:
        loaded.append("model not loaded")
    elif rt.runtime_id == "geniex":  # type: ignore[attr-defined]
        geniex = effective.get("geniex") or {}
        compute = "npu" if model.startswith("qualcomm/") else geniex.get("compute") or "default (npu)"
        loaded += [f"context={context:,}", f"compute={compute}", f"power={geniex.get('powerMode') or 'default'}"]
    else:
        loaded += [
            f"context={context:,}",
            f"device={status.get('loadedDevice')}",
            f"drafter={status.get('loadedDrafter') or 'none'}",
            f"moe split={'yes' if status.get('moeSplit') else 'no'}",
        ]
        if status.get("moeSplit"):
            loaded.append(f"expert cache={status.get('moeCacheMib') or 0} MiB")
    lines.append("loaded: " + ", ".join(loaded))

    memory = get_memory_info()
    gib = 1024**3
    parts = [f"RAM {memory['availBytes'] / gib:.1f} of {memory['totalBytes'] / gib:.1f} GiB free"]
    if rt.runtime_id == "llama-cuda":  # type: ignore[attr-defined]
        for gpu in _probe_nvidia_smi()[0]:
            if gpu.get("totalVramBytes") and gpu.get("freeVramBytes") is not None:
                parts.append(f"GPU {gpu['freeVramBytes'] / gib:.1f} of {gpu['totalVramBytes'] / gib:.1f} GiB free")
    lines.append("memory now: " + ", ".join(parts))
    return lines


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark cached genie_chat_x models.")
    parser.add_argument(
        "--runtime",
        "--runtimes",
        dest="runtime",
        help="Comma-separated runtimes to benchmark: geniex-npu, llama.cpp-gpu, llama.cpp-cpu, or 'all'.",
    )
    parser.add_argument("--model", help="Optional substring filter for model IDs.")
    parser.add_argument("--skip", help="Optional comma-separated substrings to skip.")
    parser.add_argument("--include-qairt", action="store_true", help="Include qualcomm/* AI Hub models.")
    parser.add_argument("--provider", default="searxng", help="Search provider for search-prompt (default: searxng).")
    parser.add_argument("--suite", choices=("all", "core", "capital"), default="all", help="Test suite to run.")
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
            runtime_config_path=tmp_dir / "runtime_config.json",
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
            target_runtimes = _resolve_requested_runtimes(args.runtime, svc)
            avail_by_id = {str(r["id"]): r for r in svc.runtimes.available_runtimes()}
            skips = [s.strip().lower() for s in str(args.skip or "").split(",") if s.strip()]

            log(f"=== genie_chat_x Model Benchmark ({stamp}) ===")
            log(f"Runtimes: {', '.join(target_runtimes)} | Search: {args.provider} ({searxng_url})")
            log()

            rows: list[dict[str, object]] = []
            for rt_id in target_runtimes:
                rt_meta = avail_by_id.get(rt_id) or {}
                if not rt_meta.get("usable"):
                    log(f"Skipping {rt_id}: [{rt_meta.get('status', 'unavailable')}] {rt_meta.get('reason', '')}")
                    log()
                    continue

                rt = svc.runtimes.select(rt_id)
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
                models = [
                    m for m in all_models
                    if (args.include_qairt or not m.startswith("qualcomm/"))
                    and (not args.model or args.model.lower() in m.lower())
                    and not any(s in m.lower() for s in skips)
                ]

                log(f"=== Runtime: {rt.runtime_id} ({rt.display_name}) ===")
                log(f"Models ({len(models)}): {', '.join(models) or 'none'}")
                log()

                if not models:
                    log(f"No matching cached models found for {rt.runtime_id}.")
                    log()
                    continue

                try:
                    if rt.runtime_id == "geniex":
                        rt.ensure_started(app_origin=base_url)
                    else:
                        rt.ensure_started(app_origin=base_url, model=models[0])
                except Exception as exc:
                    log(f"ERROR starting {rt.runtime_id}: {exc}")
                    log()
                    rt.stop_owned()
                    continue

                for model in models:
                    log(f"--- [{rt.runtime_id}] {model} ---")
                    runs: list[tuple[dict[str, object], list[dict[str, str]]]] = []
                    if args.suite in ("all", "core"):
                        for test in CORE_TESTS:
                            runs.append((test, []))
                    cap_history: list[dict[str, str]] = []
                    if args.suite in ("all", "capital"):
                        for test in CAPITAL_TESTS:
                            runs.append((test, cap_history))

                    for number, (test, history) in enumerate(runs):
                        payload: dict[str, object] = {
                            "model": model,
                            "prompt": test["prompt"],
                            "history": list(history),
                            "attachments": [],
                            "enableThink": test["enableThink"],
                            "webSearch": test["webSearch"],
                        }
                        if test["webSearch"]:
                            payload["searchProvider"] = args.provider

                        res = parse_sse_chat(f"{base_url}/api/chat", headers, payload)
                        if number == 0:  # The first request loads the model.
                            try:
                                for line in describe_serving(rt, svc, model):
                                    log(f"  {line}")
                            except Exception as exc:
                                log(f"  serving details unavailable: {exc}")
                        if history is cap_history and not res["error"] and res["content"]:
                            cap_history.append({"role": "user", "content": str(test["prompt"])})
                            cap_history.append({"role": "assistant", "content": str(res["content"])})
                        passed = (not res["error"]) and bool(test["check"](res["content"], res["tools"]))
                        stats = res["stats"] if isinstance(res["stats"], dict) else {}
                        tok_s = stats.get("decodeTokPerSec")
                        rows.append({"runtime": rt.runtime_id, "model": model, "test": test["name"], "passed": passed, "tok_s": tok_s, **res})

                        status = "PASS" if passed else "FAIL"
                        preview = str(res["content"]).replace("\n", " ")[:140]
                        cfg = f"T={'on' if test['enableThink'] else 'off'},S={'on' if test['webSearch'] else 'off'}"
                        log(
                            f"  [{test['name']:<13}] {status} | {res['elapsed_s']:>6}s "
                            f"({cfg} -> ttft={res['ttft_s']}s, tok/s={tok_s}, think={res['reasoning_chars']}ch, tools={res['tools']})"
                        )
                        if res["disclosures"]:
                            log(f"    disclosures: {res['disclosures']}")
                        if res["error"]:
                            log(f"    ERROR: {res['error']}")
                        else:
                            log(f"    reply: {preview}")
                    log()

                rt.stop_owned()

            if not rows:
                log("No benchmark results collected.")
                return 1

            log("=== Summary ===")
            log(f"{'Runtime':<14} {'Model':<44} {'Test':<14} {'Pass':<6} {'Time':>7} {'TTFT':>7} {'Tok/s':>7}")
            log("-" * 104)
            for r in rows:
                ttft = f"{r['ttft_s']}s" if r["ttft_s"] is not None else "-"
                tok = f"{r['tok_s']}" if r["tok_s"] is not None else "-"
                log(
                    f"{str(r['runtime']):<14} {str(r['model']):<44} {str(r['test']):<14} "
                    f"{('PASS' if r['passed'] else 'FAIL'):<6} {str(r['elapsed_s']) + 's':>7} {ttft:>7} {tok:>7}"
                )
            log(f"\nLog written to: {log_path}")
        finally:
            try:
                svc.runtimes.stop_all_owned()
            except Exception as exc:
                log(f"Warning stopping owned runtime: {exc}")
            server.shutdown()
            server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
