# genie_chat_x — Multi-Runtime Handoff

## Current Configuration

### Supported Platforms & Runtimes
- **Windows 11 ARM64 (`geniex`)**: Qualcomm Snapdragon X Hexagon NPU / Adreno GPU via `geniex.exe` (`127.0.0.1:18181`).
- **Windows x64 (`llama-cuda`, `llama-cpu`)**: NVIDIA GTX/RTX CUDA and x64 CPU fallback via official `llama.exe` (`irm https://llama.app/install.ps1 | iex`, `127.0.0.1:18182`).
- **Deferred (`llama-vulkan`)**: AMD/Intel GPUs are detected and reported as deferred in diagnostics; execution uses `llama-cpu`.
- **Dependencies**: Stdlib-first Python backend (`backend/requirements.txt`: `pypdf==6.21.4`, `ddgs==9.16.1`) and plain HTML/CSS/JS frontend (`frontend/`).

### Storage Layout
- **App state (`%LOCALAPPDATA%\GenieChatX\`)**: `conversations.json`, `search_config.json`, `runtime_config.json`, `instance.json`, `edge-profile\`, plus optional `gguf_models.json` when local `.gguf` files are linked in place.
- **Model caches**:
  - ARM64 (`geniex`): `~\.cache\geniex\models` and `~\.cache\huggingface\hub`.
  - x64 (`llama.exe`): `~\.cache\huggingface\hub` (overridable via `LLAMA_CACHE`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, or `HF_HOME`).

### Runtime & Feature Behavior
- **ARM64 (`GenieXAdapter`, `backend/app/runtimes/geniex_adapter.py`)**:
  - Model lifecycle via `geniex pull` (`aihub`, `hf`, `localfs`), `geniex list --format json`, and variant-safe `geniex remove <model>:<precision> -y`.
  - `geniex serve --keepalive` defaults to `900s` (configurable `60–86400s` on ARM64).
  - Polls `GET /status` and `GET /health` (`503`) for `loadedModel`, `loadedDevice` (`HTP0`), `loadState`, and `keepAliveSeconds`.
  - QAIRT models use `4096` context; `llama_cpp` GGUFs default to `8192` (or `contextSize`) via per-request `nctx`.
- **x64 (`LlamaCppAdapter`, `backend/app/runtimes/llamacpp_adapter.py`)**:
  - HF pulls run `llama download -hf <repo>:<quant>` (`PullJobManager.start_llama_pull`) with live progress polled from `blobs/*.downloadInProgress` and subprocess cleanup on app shutdown (`PullJobManager.stop_all`).
  - Discovery uses `llama serve --cache-list` enriched from `~\.cache\huggingface\hub` (taking priority over `gguf_models.json`); variant deletion removes `<repo>:<quant>` files (and the repo directory when the final quant is deleted).
  - Serves HF-cached models via `llama serve -hf <repo>:<quant> --offline` (`--mmproj-auto`, `--reasoning-format auto`, `--reasoning-budget` `1280`/`2048`/`3072` scaled by `n_ctx`) and linked local GGUFs via `llama serve -m <path>` (unlinking never deletes source files).
  - Owned-only process lifecycle, external server preservation, CUDA Toolkit DLL path prepending (including CUDA 13.x `bin\x64`), and `loadedDevice` (`CUDA` / `CPU`) reporting.
- **Shared Backend, UI & Tests (`backend/`, `frontend/`, `README.md`)**:
  - Diagnostics: `python backend\run.py --check` (`--json`). `Launch GenieChatX.cmd` auto-creates `backend\.venv` only when missing; existing broken/wrong-arch `.venv` directories are flagged without modification.
  - Chat streaming: `ThinkTagStreamParser` + `reasoning_content`, mid-stream `event: error`, `stream_options: {"include_usage": true}` + `event: stats` (`tok/s`, tokens, cached tokens), and `compute_max_tokens()` derived from `n_ctx` + Think state.
  - Attachments: `.pdf`, `.docx`, text extraction, and VLM images (`.png/.jpg/.jpeg/.webp/.gif`, `<= 6 MiB`, max 3/msg, `MAX_JSON_BYTES = 16 MiB`); images sent to text-only models are rejected (`HTTP 400`) before `prepare_model()`.
  - Web search: `auto`, `ddgs`, `google_free`, `searxng`, `tavily`, and Wikipedia with `distill_search_query()` stripping conversational command prefixes.
  - Docs & tests cleanup: User-facing copy simplified across `README.md`, `frontend/index.html`, and `frontend/app.js` (technical/test details kept out of `README.md`); `backend/tests/test_api.py` unused `GenieXManager` import removed and `backend/tests/test_runtimes.py` split into `test_geniex_adapter_context_vision_status_and_config` (`37` total tests).

## Verified Results
- **Automated Suite**: `.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v` — **37 / 37 passed (`OK`)** across `test_api.py`, `test_environment.py`, and `test_runtimes.py`; `node --check frontend/app.js` and `index.html`/`app.js` DOM ID check (`90` IDs, `0` missing) passed.
- **Windows 11 x64 (`i9-12900K`, `RTX 3060 12 GiB CC 8.6`, CUDA `13.5`, `llama.exe` 1.1.1-dev build `13004`, Python `3.12.10` x64)**:
  - Verified `run.py --check`, `llama download -hf`, `llama serve --cache-list`, `llama serve -hf ... --offline` on CUDA (`contextLength: 8192`, `gpuLayers: 99`, `loadedDevice: CUDA`), live VLM PNG inference (`'Red'`, `50.1 tok/s`), `--reasoning-budget 2048` (`61.3 tok/s`, clean final answer), text-only image `HTTP 400` guard, SearXNG search, Stop cancel, owned cleanup, and HF variant deletion.
- **Windows 11 ARM64 (`Snapdragon X X1P64100`, `15.6 GiB RAM`, `geniex` v0.12.1, Python `3.13.17` ARM64)**:
  - Verified `run.py --check`, owned start/stop + external preservation, `21` AI Hub models, HF inspect (`Q4_0`), bare-delete & empty-PDF `HTTP 400` guards, `auto` (`ddgs_auto`) + SearXNG search, conversations CRUD, QAIRT & GGUF NPU SSE + stats (`20.3 tok/s`, `HTP0`, `keepalive=900`), PNG VLM chat (`'Dark blue'`) + text-only image `HTTP 400` guard, `contextSize`/`keepAliveSeconds` config, Think SSE (`Qwen3.5-4B:Q4_0`), and Stop cancel.

## Next Regression Targets & Known Items
- **ARM64 (`Snapdragon X`)**: Smoke test interactive Edge App launch via `Launch GenieChatX.cmd` and re-verify Windows x64 after doc/test cleanup.
- **Additional x64 NVIDIA GPUs**: Test tight VRAM tiers (4–8 GiB partial offload, 16–24 GiB+) and other GPU generations (Pascal CC 6.1, Blackwell CC 12.0).
- **Known minor item**: `read_gguf_metadata()` in `backend/app/runtimes/llamacpp_adapter.py` aborts scanning if it encounters an array > 2048 items (e.g., tokenizer vocab) before `block_count`, causing `ggufMeta` to stay `{}` and fall back to the parameter-count heuristic for partial-offload layer estimates.
