# genie_chat_x — Multi-Runtime Handoff

## 2026-12-07 — Windows 11 ARM64 / Qualcomm Snapdragon X (`X1P64100`, 15.6 GiB RAM, `geniex` v0.12.1)

### Changes & Additions
- **Mid-stream SSE errors (`backend/app/api/chat.py`, `frontend/app.js`)**: Parse upstream SSE `{"error": ...}` chunks on both `geniex` and `llama-server`, emit `event: error` (omitting `done`), and surface in chat.
- **Active model & speed telemetry (`backend/app/api/geniex.py`, `backend/app/runtimes/geniex_adapter.py`, `llamacpp_adapter.py`, `chat.py`, `frontend/app.js`, `styles.css`)**:
  - Poll `GET /status` + `GET /health` (`503`) on GenieX for `loadedModel`, `loadedDevice` (`HTP0`), `loadState`, and `keepAliveSeconds`; `LlamaCppAdapter` exposes matching `loadedDevice` (`CUDA` / `CPU`).
  - Pass `stream_options: {"include_usage": true}` (fallback preserved on `llama.cpp`), emit `event: stats`, and render `tok/s • tokens • cached` below replies.
- **GGUF `nctx` override on GenieX (`geniex_adapter.py`, `base.py`, `registry.py`, `server.py`, `frontend/index.html`, `app.js`)**: QAIRT models stay at `4096`; `llama_cpp` GGUFs default to `8192` (or `contextSize`) with per-request `"nctx"`. Context setting exposed on ARM64 while hiding custom `llama.exe` path.
- **Image attachments for VLM models (`files.py`, `chat.py`, `server.py`, adapters, `frontend/*`)**: Accept `.png/.jpg/.jpeg/.webp/.gif` (`<= 6 MiB`, magic-byte check, max 3/msg), emit OpenAI `image_url` parts, render thumbnails, raise `MAX_JSON_BYTES` to `16 MiB`, and reject (`HTTP 400`) images sent to text-only models on both runtimes.
- **Keepalive tuning (`geniex.py`, `registry.py`, `frontend/*`)**: Raised default `geniex serve --keepalive` from `300s` to `900s` (`keepAliveSeconds`, `60–86400s`, configurable on ARM64).

### Validated Results
- `run.py --check` / `--check --json`: native `arm64`, `geniex` `v0.12.1` (`detected`, `defaultRuntime`), `llama-cuda`/`llama-cpu` `incompatible`, `backend\.venv` Python `3.13.17` (`arm64`, `pypdf==6.21.4`, `ddgs==9.16.1`).
- `.\backend\.venv\Scripts\python.exe -X utf8=0 -m unittest discover -s .\backend\tests -v`: **34 / 34 passed (`6.276s` — `OK`)**, including mock `llama-server` `stats`, mid-stream `event: error`, image budget, and `GenieXAdapter` `/status`/`nctx` tests.
- Live Snapdragon X ARM64 run against `geniex.exe`: verified owned start/stop + external server preservation, `21` AI Hub models, HF inspect (`Q4_0`), bare-delete `HTTP 400` guard, empty-PDF `HTTP 400` guard, `auto` + SearXNG (`http://192.168.0.89`) search, conversations CRUD, QAIRT SSE (`qualcomm/Qwen3-0.6B:W4A16`), GGUF NPU SSE + stats (`unsloth/Ministral-3-3B-Instruct-2512-GGUF:Q4_0`, `21.0 tok/s`, `/status` `HTP0`, `keepalive=900`), PNG VLM chat (`'Dark blue'`) + text-only LLM image `HTTP 400` guard, `POST /api/runtime/config` (`contextSize: 8192`, `keepAliveSeconds: 1200`), and Stop cancel.
- **Not run on this host**: live x64 CUDA GPU inference and `localfs` / live variant deletion against `%USERPROFILE%\.cache\geniex\models` (both covered by unit tests).

---

## Prior Entry — Windows 11 x64 / NVIDIA CUDA (`i9-12900K`, `RTX 3060 12 GiB CC 8.6`, `llama-cuda`)

### What We Did
Extended `genie_chat_x` from a Qualcomm ARM64 (`geniex`) desktop app into a single-codebase multi-runtime Windows app supporting:
- **Qualcomm ARM64 (`geniex`)** — preserved unchanged.
- **Windows x64 NVIDIA CUDA (`llama-cuda`)** — via official `llama.exe` (`llama serve` from `llama.app`) or `llama-server.exe`.
- **Windows x64 CPU (`llama-cpu`)** — best-effort x64 fallback (Vulkan / AMD / Intel GPU acceleration is intentionally deferred in execution, while detected and surfaced in diagnostics/advice).

## How We Implemented It (Zero New Pip/Frontend Deps)
- **Environment & Compatibility Detection (`backend/app/environment.py`)**:
  - Stdlib-only probes for Windows build, native vs. process arch & emulation (`IsWow64Process2` + PE `Machine` header reader `read_pe_machine`), CPU/cores/AVX2, live RAM/disk, all display adapters (`nvidia-smi` + 64-bit registry `qwMemorySize` + WMI fallback), CUDA Toolkit installations (including CUDA 13.x `bin\x64` DLL layout + `CUDA UMD Version`), GPU compute-capability/driver compatibility matrix, Qualcomm NPU/GenieX, installed Pythons + `backend\.venv`, and `llama.exe` (`llama serve`) / `llama-server.exe` builds.
  - Non-destructive diagnostics via `python backend\run.py --check` (`--json`).
- **Small Runtime Adapter Layer (`backend/app/runtimes/`)**:
  - `RuntimeAdapter` (`base.py`), `GenieXAdapter` (`geniex_adapter.py`), `LlamaCppAdapter` (`llamacpp_adapter.py`), and `RuntimeRegistry` (`registry.py`).
  - `GgufModelStore` (`%LOCALAPPDATA%\GenieChatX\gguf_models.json`): link-in-place default for local `.gguf` files/shards (unlinking **never** deletes source files) and optional copy/HF streaming downloads into `%LOCALAPPDATA%\GenieChatX\models\gguf\` with `.part` staging + SHA256 verification (`models.py`).
  - Owned-only process lifecycle (`127.0.0.1:18182`), external server preservation (including surfacing externally loaded models), stderr OOM/CUDA error capture, and `build_cuda_subprocess_env()` for CUDA DLL lookup.
- **Algorithmic Context & Token Budgeting (`backend/app/api/chat.py`, `backend/app/server.py`)**:
  - Added `effective_context_tokens()` (`GET /props` `n_ctx` on `llama.cpp`, `4096` static safe default on `geniex`) + `compute_prompt_char_budget()` + `compute_max_tokens()` (scales `max_tokens` by `n_ctx`, prompt length, and `Think` state: `1536`/`3072`/`4096` off; `2560`/`4096`/`6144` on).
  - Added `ThinkTagStreamParser` for inline `<think>...</think>` models alongside `delta.reasoning_content`, plus HTTP 400/422 `chat_template_kwargs` fallback retry and tightened `_SEARCH_SYSTEM_PROMPT` to stop small reasoning models from looping on meta-disclaimers.
- **Launcher & Lightweight UI (`Launch GenieChatX.cmd`, `backend/run.py`, `frontend/*`)**:
  - `Launch GenieChatX.cmd` auto-creates `backend\.venv` from the highest-ranked compatible native Python only when `backend\.venv` does not exist; existing broken/wrong-arch `.venv` directories are flagged, never auto-rebuilt.
  - UI adds a conditional runtime selector (shown only when `>= 2` usable runtimes exist), collapsible Environment & Setup Diagnostics card, VRAM + FP16 KV-cache + partial-offload advice, link-vs-copy local GGUF controls, and cross-runtime conversation replacement suggestions.

## Verified So Far
- **Portable + Loopback Automated Tests**: `.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v` → **32/32 passed (`OK`)** across `test_api.py` (existing Qualcomm/search/files/chat/security tests), `test_environment.py`, and `test_runtimes.py`.
- **Live Windows x64 NVIDIA Test** (Win 11 x64, i9-12900K, RTX 3060 12 GiB CC 8.6, CUDA Toolkit 13.5, `llama.exe` 1.1.1-dev build 13004):
  - Verified `--check`, auto-creation of `backend\.venv`, HF GGUF download (`unsloth/Qwen3.5-4B-GGUF:Q8_0`), plain chat, local SearXNG search, Think + Search reasoning separation (`~2.2k` reasoning tokens + full final reply), post-load topbar status update, and persisted state in `%LOCALAPPDATA%\GenieChatX\`.

## Expectations for Next Sessions

### 1. Qualcomm Snapdragon X (ARM64) Regression Checklist
- Run `python .\backend\run.py --check`: expect native `arm64`, Qualcomm SoC/NPU detected, native ARM64 `.venv`, `geniex [detected]` as `defaultRuntime`, and `llama-cuda`/`llama-cpu` excluded from `availableRuntimes` (runtime selector hidden in UI).
- Launch via `Launch GenieChatX.cmd` and run `.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v`.
- Verify live `geniex serve` auto-start (and external preservation on **Quit App**), Qualcomm AI Hub tab (chipset-filtered), HF `Q4_0` advisor, `localfs` import, `<model>:<precision>` safe delete, SSE streaming, `Think`, `Stop`, `Retry`, attachments, and web search.

### 2. Other NVIDIA GPU / x64 Matrix Checklist
- Test across varied VRAM tiers (4–8 GiB tight VRAM, 16–24 GiB+) and GPU generations (Pascal CC 6.1 must reject CUDA 13.x builds; Blackwell CC 12.0 requires CUDA 12.8+/13.x).
- Verify:
  - Partial GPU offload (`partial_offload` warning + conservative `-ngl`, noticeably slower PCIe note) and readable OOM error messages when oversized models exceed VRAM + RAM.
  - `n_ctx` & `max_tokens` scaling (`4096` / `8192` / `16384`), model switching (`prepare_model` restarts owned `llama serve`), mid-stream `Stop` cancellation, link-in-place GGUF unlink preserves source files, and opening Qualcomm-saved conversations suggests a compatible replacement.
  - **Known minor item**: `read_gguf_metadata()` in `llamacpp_adapter.py` aborts scanning if it hits a large array (>2048 items, e.g. tokenizer vocab) before `block_count`, causing `ggufMeta` to stay `{}` and fall back to the parameter-count heuristic. Refine to skip large arrays by byte size if exact layer counts are needed for tight-VRAM partial-offload tuning.
