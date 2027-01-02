"""Benchmark how the app serves each cached model, with that model's settings as saved in the app (or its defaults).

The questions are there to check that the app sends Think and Search; right answers are only a side check.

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
import http.client
import json
import re
import shutil
import socket
import statistics
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path

TESTS_ALT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = TESTS_ALT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api import chat
from app.api.geniex import get_memory_info
from app.api.search import SearchConfigStore
from app.environment import _probe_nvidia_smi
from app.runtimes.geniex_adapter import GENIEX_SUPPORTED_SAMPLERS
from app.runtimes.registry import RuntimeConfigStore
from app.server import create_http_server, create_services

SUMMARY_CHARS = 250
# Added to every question, so all models reply in the same shape.
REPLY_FORMAT = (
    "\n\nReply in exactly this format, with nothing before or after it:\n"
    "Final answer: <the answer alone, as short as possible>\n"
    f"Final summary: <why, in plain sentences, at most {SUMMARY_CHARS} characters>"
)
# The newest stable Python and its release date, read from python.org when a run starts; None when it cannot be read.
latest_python: tuple[str, date] | None = None

_MONTHS = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")
_DATE = (
    r"(?:(?P<y1>\d{4})-(?P<m1>\d{2})-(?P<d1>\d{2})"
    r"|(?P<m2>[A-Z][a-z]{2,8})\.?\s+(?P<d2>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<y2>\d{4})"
    r"|(?P<d3>\d{1,2})(?:st|nd|rd|th)?\s+(?P<m3>[A-Z][a-z]{2,8})\.?,?\s+(?P<y3>\d{4}))"
)
_AMOUNT = r"(?P<dollar>\$)?\s*(?P<number>\d+(?:\.\d+)?|\.\d+|five|ten|fifty)\s*(?P<unit>cents?\b|¢|dollars?\b)?"


def _as_date(found: re.Match[str]) -> date | None:
    part = found.groupdict()
    month = part["m1"] or part["m2"] or part["m3"]
    try:
        number = int(month) if month.isdigit() else _MONTHS.index(month[:3].lower()) + 1
        return date(int(part["y1"] or part["y2"] or part["y3"]), number, int(part["d1"] or part["d2"] or part["d3"]))
    except ValueError:
        return None


def read_latest_python() -> tuple[str, date] | None:
    try:
        with urllib.request.urlopen("https://www.python.org/downloads/", timeout=15) as resp:
            page = resp.read().decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return None
    version = re.search(r"Download Python (3\.\d+\.\d+)", page)
    if not version:
        return None
    listed = re.search(rf'Python {re.escape(version[1])}</a></span>\s*<span class="release-date">{_DATE}', page)
    released = _as_date(listed) if listed else None
    return (version[1], released) if released else None


def is_408(txt: str) -> bool:
    """The last number in the reply is 408 (a reply may repeat the sum first)."""
    numbers = re.findall(r"\d+(?:[.,]\d+)*", txt)
    return bool(numbers) and re.fullmatch(r"408(?:\.0+)?", numbers[-1]) is not None


def names_latest_python(txt: str) -> bool | None:
    """The first version the reply gives is the newest, and so is any release date given with it. None: cannot be checked."""
    plain = re.sub(r"[*_`]", "", txt)
    first = re.search(r"(?<![\d.])3\.\d+\.\d+(?![\d.]*\d)", plain)
    if not first:
        return False
    if not latest_python:
        return None
    version, released = latest_python
    # 3.15.3rc1 is a test version, not the stable release.
    if first[0] != version or re.match(r"[-. ]?(?:a|b|rc|alpha|beta)\.?\d", plain[first.end():], re.I):
        return False
    # Up to the next version: a date after that belongs to another release.
    about = re.split(r"(?<![\d.])3\.\d+\.\d+", plain[first.end():])[0]
    given = re.search(rf"[Rr]eleas\w*(?:\s+[Dd]ate)?\W*(?:on\W+)?{_DATE}", about)
    return not given or _as_date(given) == released


def capital_is_washington(txt: str) -> bool:
    """Washington is named as the capital: not ruled out, and not after another city given as the answer."""
    plain = re.sub(r"[*_`]", "", txt)
    if not re.search(r"\bwashington\b", plain, re.I):
        return False
    denied = r"\bno (?:single |official )|\b(?:not|isn't|never|rather than|instead of)\s+(?:in\s+)?washington\b|\bwashington(?:,?\s*d\.?c\.?)?,?\s+(?:is not|isn't|was never)\b"
    other = r"^\W*(?:the capital (?:of [\w .]+? )?is\s+)?(?:new york|philadelphia|baltimore|boston|chicago|los angeles)\b"
    return not re.search(denied, plain, re.I) and not re.search(other, plain, re.I)


def _in_cents(found: re.Match[str]) -> float:
    words = {"five": 5.0, "ten": 10.0, "fifty": 50.0}
    number = words.get(found["number"].lower()) or float(found["number"])
    unit = (found["unit"] or "").lower()
    # The question asks for cents, so a bare number is cents, unless it can only be a part of a dollar.
    in_dollars = found["dollar"] or unit.startswith("dollar") or (not unit and number < 1)
    return round(number * 100 if in_dollars else number, 4)


def ball_costs_five_cents(txt: str) -> bool:
    """Every price the reply states as its answer (at the start, and after "the ball costs") is five cents."""
    plain = re.sub(r"[*_`]", "", txt)
    starts = re.match(rf"\W*?(?:(?:answer|cents)\W+)?{_AMOUNT}", plain, re.I)
    says = re.search(rf"(?<!if )(?<!if the )\bball(?:'s)?(?: must| would)? (?:costs?|is(?: worth| priced at)?|price is|cost is)\s*:?\s*{_AMOUNT}", plain, re.I)
    stated = [_in_cents(m) for m in (starts, says) if m]
    return bool(stated) and all(cents == 5 for cents in stated)


def grade(correct: bool | None, test: dict[str, object], res: dict[str, object]) -> str:
    """PASS, OPTED (right without the search or thinking it was offered), FAIL (wrong or no answer), SKIP (not checkable)."""
    if correct is None:
        return "SKIP"
    if not correct:
        return "FAIL"
    skipped_search = test["webSearch"] and "web_search" not in res["tools"]  # type: ignore[operator]
    skipped_think = test["enableThink"] and not res["reasoning_chars"]
    return "OPTED" if skipped_search or skipped_think else "PASS"


def think_and_search_sent(payload: dict[str, object]) -> tuple[bool, bool]:
    """Whether a request to the model server turned thinking on and offered the web search."""
    template = payload.get("chat_template_kwargs")
    think = payload.get("enable_think") or (isinstance(template, dict) and template.get("enable_thinking"))
    tools = payload.get("tools") or []
    return bool(think), any((t.get("function") or {}).get("name") == "web_search" for t in tools)  # type: ignore[attr-defined,union-attr]


def serving_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """One line per model, quickest first. The first request loads the model, so it gives the load time and no speed."""
    groups: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        groups.setdefault((str(r["runtime"]), str(r["model"])), []).append(r)

    def middle(group: list[dict[str, object]], key: str) -> float | None:
        values = [float(r[key]) for r in group[1:] if not r["error"] and r[key] is not None]  # type: ignore[arg-type]
        return statistics.median(values) if values else None

    out = []
    for (runtime, model), group in groups.items():
        asked_think = [r for r in group if r["enableThink"]]
        asked_search = [r for r in group if r["webSearch"]]
        out.append({
            "runtime": runtime, "model": model, **group[0]["serving"],  # type: ignore[dict-item]
            "load_s": group[0]["ttft_s"], "tok_s": middle(group, "tok_s"), "ttft_s": middle(group, "ttft_s"),
            "think": f"{sum(bool(r['think_sent']) for r in asked_think)}/{sum(bool(r['reasoning_chars']) for r in asked_think)}/{len(asked_think)}",
            "search": f"{sum(bool(r['search_sent']) for r in asked_search)}/{sum('web_search' in r['tools'] for r in asked_search)}/{len(asked_search)}",  # type: ignore[operator]
            "right": f"{sum(r['status'] in ('PASS', 'OPTED') for r in group)}/{sum(r['status'] != 'SKIP' for r in group)}",
        })
    return sorted(out, key=lambda r: (r["runtime"], -(r["tok_s"] or 0)))  # type: ignore[operator]


def split_reply(txt: str) -> tuple[str, str] | None:
    """The final answer and final summary of a reply; None when it does not keep to the format."""
    plain = re.sub(r"[*_`#]", "", txt)
    found = re.search(r"final answer\s*:\s*(.+?)\s*final summary\s*:\s*(.+)", plain, re.I | re.S)
    return (found[1].strip(), " ".join(found[2].split())) if found else None


# Each check gets the final answer and the whole reply; both are the whole reply when it is not in the format.
CORE_TESTS = [
    {
        "name": "basic-prompt",
        "prompt": "What is 17 * 24?",
        "enableThink": False,
        "webSearch": False,
        "check": lambda answer, reply: is_408(answer),
    },
    {
        "name": "think-prompt",
        "prompt": (
            "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
            "How much does the ball cost in cents?"
        ),
        "enableThink": True,
        "webSearch": False,
        "check": lambda answer, reply: ball_costs_five_cents(answer),
    },
    {
        "name": "search-prompt",
        "prompt": "What is the current latest stable Python 3 release version? Name your source in the summary.",
        "enableThink": False,
        "webSearch": True,
        "check": lambda answer, reply: names_latest_python(reply),
    },
]

CAPITAL_TESTS = [
    {
        "name": "cap-q1",
        "prompt": "what is the capital of united states?",
        "enableThink": False,
        "webSearch": False,
        "check": lambda answer, reply: capital_is_washington(answer),
    },
    {
        "name": "cap-q2",
        "prompt": "what other locations were considered as the capital for the united states?",
        "enableThink": False,
        "webSearch": True,
        "check": lambda answer, reply: bool(
            re.search(r"philadelphia|new york|baltimore|lancaster|annapolis|trenton|princeton|york", answer, re.I)
        ),
    },
    {
        "name": "cap-q3",
        "prompt": "what could the united states look like if philadelphia had been selected instead?",
        "enableThink": True,
        "webSearch": True,
        "check": lambda answer, reply: bool(re.search(r"philadelphia", reply, re.I)) and len(reply.strip()) >= 80,
    },
]


def parse_sse_chat(
    url: str,
    headers: dict[str, str],
    payload: dict[str, object],
    timeout: float = 360.0,
) -> dict[str, object]:
    """Send a /api/chat request and collect SSE events, timing, and stats."""
    data = json.dumps(payload).encode("utf-8")
    target = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(target.netloc, timeout=min(240.0, timeout))
    t0 = time.perf_counter()
    first_delta_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tools: list[str] = []
    disclosures: list[str] = []
    stats: dict[str, object] = {}
    error: str | None = None

    # A socket timeout alone never fires while reasoning tokens keep arriving.
    # Disconnect this prompt just like Stop in the app, even during a blocked read.
    def disconnect(sock: socket.socket) -> None:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # The response already closed.

    timer = None
    try:
        conn.connect()
        timer = threading.Timer(max(0, timeout - (time.perf_counter() - t0)), disconnect, (conn.sock,))
        timer.start()
        conn.request("POST", target.path, body=data, headers=headers)
        with conn.getresponse() as resp:
            if resp.status >= 400:
                raise RuntimeError(f"HTTP {resp.status}: {resp.read().decode('utf-8', errors='replace')}")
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
    except Exception as exc:
        error = str(exc)
    finally:
        if timer is not None:
            timer.cancel()
        conn.close()

    if time.perf_counter() - t0 >= timeout:
        error = f"Prompt exceeded {timeout:g}s limit; disconnected"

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


def describe_serving(rt: object, svc: object, model: str, payload: dict[str, object]) -> tuple[list[str], dict[str, object]]:
    """How the model is being served: what the server was started with and sent, and what it reports after loading."""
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
    request = {k: v for k, v in payload.items() if k not in ("model", "messages", "stream", "stream_options", "tools")}
    lines.append(f"request sent: {json.dumps(request, ensure_ascii=False)}")
    if rt.runtime_id == "geniex":  # type: ignore[attr-defined]
        known = ("nctx", "compute", "power_mode", "spec_type", *GENIEX_SUPPORTED_SAMPLERS)
        lines.append(f"left to GenieX: {', '.join(k for k in known if k not in request) or 'nothing'}")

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
    return lines, {"context": context, "drafter": status.get("loadedDrafter"), "free": " / ".join(p.split()[1] for p in parts)}


def fixture_row(rt: object, svc: object, model: str, serving: dict[str, object], url: str, headers: dict[str, str]) -> dict[str, object]:
    """What the app knew before it loaded the model, its estimate, and the result: a line for tests/fixtures/bench_runs.jsonl."""
    with urllib.request.urlopen(urllib.request.Request(f"{url}/api/models/installed", headers=headers), timeout=60) as resp:
        installed = json.loads(resp.read())["models"]
    versions = [(model in (v.get("id"), item.get("name")), v) for item in installed for v in (item.get("variants") or {}).values()]
    file = next(v for match, v in versions if match)
    fit = file["memoryFit"]
    gpu = next((g for g in svc.environment.get("gpus") or [] if g.get("vendor") == "nvidia"), None)  # type: ignore[attr-defined]
    profile = svc.profiles.resolve(model)["effective"]  # type: ignore[attr-defined]
    left = _probe_nvidia_smi()[0] if gpu else []
    return {
        "runtime": rt.runtime_id, "model": model,  # type: ignore[attr-defined]
        "profile": {k: profile[k] for k in ("contextSize", "llama", "geniex") if profile.get(k)},
        "memory": {k: rt.memory_without_model(svc.environment)[k] for k in ("availBytes", "totalBytes")},  # type: ignore[attr-defined]
        "gpus": [{k: gpu.get(k) for k in ("vendor", "name", "computeCap", "totalVramBytes", "freeVramBytes")}] if gpu else [],
        "sizeBytes": file.get("loadBytes") or file["sizeBytes"], "ggufMeta": file["ggufMeta"],
        "drafterBytes": (fit.get("memoryBreakdown") or {}).get("drafterBytes") or 0,
        "estimate": {k: fit.get(k) for k in ("autoContext", "estimatedNeedBytes", "tier", "offloadMode")},
        "real": {"context": serving["context"], "drafter": serving.get("drafter"), "freeRamBytes": get_memory_info()["availBytes"], "freeVramBytes": left[0]["freeVramBytes"] if left else None},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark cached genie_chat_x models.")
    parser.add_argument(
        "--runtime",
        "--runtimes",
        dest="runtime",
        help="Comma-separated runtimes to benchmark: geniex-npu, llama.cpp-gpu, llama.cpp-cpu, or 'all'.",
    )
    parser.add_argument("--model", help="Optional substring filter for model IDs.")
    parser.add_argument("--prompt-timeout", type=int, default=360, metavar="SECONDS",
                        help="Total time per prompt, including loading and search (default: 360 seconds).")
    parser.add_argument("--skip", help="Optional comma-separated substrings to skip.")
    parser.add_argument("--include-qairt", action="store_true", help="Include qualcomm/* AI Hub models.")
    parser.add_argument("--provider", default="searxng", help="Search provider for search-prompt (default: searxng).")
    parser.add_argument("--suite", choices=("all", "core", "capital"), default="all", help="Test suite to run.")
    args = parser.parse_args()
    if args.prompt_timeout <= 0:
        parser.error("--prompt-timeout must be positive")
    sys.stdout.reconfigure(errors="replace")  # type: ignore[union-attr]  # a reply can hold characters the console cannot show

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

        # A copy of the app's own settings (default context, GenieX options), so picking runtimes here changes nothing saved.
        runtime_cfg_path = tmp_dir / "runtime_config.json"
        saved_cfg_path = RuntimeConfigStore().path
        if saved_cfg_path.is_file():
            shutil.copyfile(saved_cfg_path, runtime_cfg_path)

        # Keep what the app really sends to the model server; a request the server turned down is not kept.
        sent: list[dict[str, object]] = []
        open_upstream = chat._open_chat_upstream

        def open_and_keep(server_url: str, payload: dict[str, object]) -> object:
            response = open_upstream(server_url, payload)
            sent.append(payload)
            return response

        chat._open_chat_upstream = open_and_keep

        svc = create_services(
            port=0,
            conversations_path=tmp_dir / "conversations.json",
            search_config_path=search_cfg_path,
            runtime_config_path=runtime_cfg_path,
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
            global latest_python
            latest_python = read_latest_python()
            log(f"Runtimes: {', '.join(target_runtimes)} | Search: {args.provider} ({searxng_url})")
            log(f"Time limit per prompt: {args.prompt_timeout}s")
            if latest_python:
                log(f"Right answer for search-prompt: Python {latest_python[0]}, released {latest_python[1]:%B %d, %Y}")
            else:
                log("python.org could not be read, so a version given for search-prompt is not scored (SKIP)")
            log("PASS = right, OPTED = right without using the search or thinking it was offered, FAIL = wrong or no answer")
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
                    # llama serve starts with each model's first request, as in the app; GenieX has to be running before.
                    if rt.runtime_id == "geniex":
                        rt.ensure_started(app_origin=base_url)
                except Exception as exc:
                    log(f"ERROR starting {rt.runtime_id}: {exc}")
                    log()
                    rt.stop_owned()
                    continue

                for model in models:
                    log(f"--- [{rt.runtime_id}] {model} ---")
                    serving: dict[str, object] = {"context": None, "free": "-"}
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
                            "prompt": str(test["prompt"]) + REPLY_FORMAT,
                            "history": list(history),
                            "attachments": [],
                            "enableThink": test["enableThink"],
                            "webSearch": test["webSearch"],
                        }
                        if test["webSearch"]:
                            payload["searchProvider"] = args.provider

                        sent.clear()
                        res = parse_sse_chat(f"{base_url}/api/chat", headers, payload, timeout=args.prompt_timeout)
                        if number == 0:  # The first request loads the model.
                            try:
                                lines, serving = describe_serving(rt, svc, model, sent[0] if sent else {})
                                for line in lines:
                                    log(f"  {line}")
                                log(f"  fixture: {json.dumps(fixture_row(rt, svc, model, serving, base_url, headers))}")
                            except Exception as exc:
                                log(f"  serving details unavailable: {exc}")
                        if history is cap_history and not res["error"] and res["content"]:
                            cap_history.append({"role": "user", "content": str(test["prompt"])})
                            cap_history.append({"role": "assistant", "content": str(res["content"])})
                        reply = str(res["content"])
                        parts = split_reply(reply)
                        passed = False if res["error"] else test["check"](parts[0] if parts else reply, reply)
                        status = grade(passed, test, res)
                        stats = res["stats"] if isinstance(res["stats"], dict) else {}
                        tok_s = stats.get("decodeTokPerSec")
                        # A search is offered in the first round; the last round may leave it out so the model answers.
                        think_sent, search_sent = think_and_search_sent(sent[0]) if sent else (False, False)
                        rows.append({
                            "runtime": rt.runtime_id, "model": model, "test": test["name"], "status": status, "webSearch": test["webSearch"],
                            "enableThink": test["enableThink"], "think_sent": think_sent, "search_sent": search_sent,
                            "serving": serving, "tok_s": tok_s, **res,
                        })

                        cfg = f"T={'on' if test['enableThink'] else 'off'},S={'on' if test['webSearch'] else 'off'}"
                        log(
                            f"  [{test['name']:<13}] {status:<5} | {res['elapsed_s']:>6}s "
                            f"({cfg} -> ttft={res['ttft_s']}s, tok/s={tok_s}, think={res['reasoning_chars']}ch, tools={res['tools']})"
                        )
                        for name, asked, was_sent in (("Think", test["enableThink"], think_sent), ("Search", test["webSearch"], search_sent)):
                            if sent and bool(asked) != was_sent:
                                log(f"    NOT AS ASKED: {name} was {'on' if asked else 'off'} but the app sent it {'on' if was_sent else 'off'}")
                        if res["disclosures"]:
                            log(f"    disclosures: {res['disclosures']}")
                        if res["error"]:
                            log(f"    ERROR: {res['error']}")
                        elif parts:
                            over = f" (over the limit: {len(parts[1])} characters)" if len(parts[1]) > SUMMARY_CHARS else ""
                            log(f"    final answer: {' '.join(parts[0].split())}")
                            log(f"    final summary: {parts[1][:SUMMARY_CHARS]}{over}")
                        else:
                            log(f"    reply (not in the format): {' '.join(reply.split())[:SUMMARY_CHARS]}")
                    log()

                rt.stop_owned()

            if not rows:
                log("No benchmark results collected.")
                return 1

            log("=== Summary ===")
            log(f"{'Runtime':<14} {'Model':<44} {'Test':<14} {'Result':<6} {'Time':>7} {'TTFT':>7} {'Tok/s':>7}")
            log("-" * 104)
            for r in rows:
                ttft = f"{r['ttft_s']}s" if r["ttft_s"] is not None else "-"
                tok = f"{r['tok_s']}" if r["tok_s"] is not None else "-"
                log(
                    f"{str(r['runtime']):<14} {str(r['model']):<44} {str(r['test']):<14} "
                    f"{str(r['status']):<6} {str(r['elapsed_s']) + 's':>7} {ttft:>7} {tok:>7}"
                )
            log()
            log("=== Serving (quickest first; Tok/s and TTFT are the middle value after the first request, which loads the model) ===")
            log("Load = wait for the first word, loading included. Think and Search = sent by the app / used by the model / asked for.")
            log(
                f"{'Runtime':<14} {'Model':<52} {'Load':>7} {'Context':>9} {'Tok/s':>6} {'TTFT':>7} {'GiB free RAM/GPU':>17} "
                f"{'Think':>6} {'Search':>6} {'Right':>6}"
            )
            log("-" * 140)
            for r in serving_rows(rows):
                load = f"{r['load_s']:.1f}s" if r["load_s"] is not None else "-"
                context = f"{r['context']:,}" if r["context"] else "-"
                tok = f"{r['tok_s']:.1f}" if r["tok_s"] is not None else "-"
                ttft = f"{r['ttft_s']:.2f}s" if r["ttft_s"] is not None else "-"
                log(
                    f"{r['runtime']:<14} {r['model']:<52} {load:>7} {context:>9} {tok:>6} {ttft:>7} {r['free']:>17} "
                    f"{r['think']:>6} {r['search']:>6} {r['right']:>6}"
                )
            log(f"\nLog written to: {log_path}")
        finally:
            chat._open_chat_upstream = open_upstream
            try:
                svc.runtimes.stop_all_owned()
            except Exception as exc:
                log(f"Warning stopping owned runtime: {exc}")
            server.shutdown()
            server.server_close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
