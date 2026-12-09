# genie_chat_x — Multi-Runtime Handoff

## Current Configuration

### Supported Platforms & Runtimes
- **Windows 11 ARM64 (`geniex`)**: Qualcomm Snapdragon X Hexagon NPU / Adreno GPU via `geniex.exe` (`127.0.0.1:18181`).
- **Windows x64 (`llama-cuda`, `llama-cpu`)**: NVIDIA GTX/RTX CUDA and x64 CPU fallback via official `llama.exe` (`irm https://llama.app/install.ps1 | iex`, `127.0.0.1:18182`).
- **Deferred (`llama-vulkan`)**: AMD/Intel GPUs are detected and reported as deferred in diagnostics; execution uses `llama-cpu`.
- **Dependencies**: Stdlib-first Python backend (`backend/requirements.txt`: `pypdf==6.21.4`, `ddgs==9.16.1`) and plain HTML/CSS/JS frontend (`frontend/`).

### Storage Layout
- **App state (`%LOCALAPPDATA%\GenieChatX\`)**: `conversations.json`, `search_config.json`, `runtime_config.json`, `model_profiles.json`, `instance.json`, `edge-profile\`, plus optional `gguf_models.json` when local `.gguf` files are linked in place.
- **Model caches**:
  - ARM64 (`geniex`): `~\.cache\geniex\models` and `~\.cache\huggingface\hub`.
  - x64 (`llama.exe`): `~\.cache\huggingface\hub` (overridable via `LLAMA_CACHE`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, or `HF_HOME`).

### Runtime & Feature Behavior
- **Per-Model Profiles (`backend/app/runtimes/profiles.py`, `backend/app/runtimes/builtin_profiles.json`)**:
  - **Built-in presets** (enabled by default, toggleable via `Use built-in presets`): 8 family presets aligned with `MODEL_EXAMPLES.md` (`qwen3.5`, `ministral-3-reasoning`, `minicpm5`, `lfm3-vl`, `lfm3`, `lfm2.5`, `granite-4.2`, `gemma-4`), matched by narrow wildcard specificity with deterministic alphabetical tie-breaking and publisher `sourceUrl` citations.
  - **Resolution order** (deep-merging non-null nested fields): hardware/runtime defaults → built-in preset → base-repo user override → exact-variant user override → per-request Think toggle.
  - **Validated fields**: `systemPrompt`, `contextSize` (`1024..131072`), `maxTokens` (`128..32768`), `sampling` (`temperature`, `top_p`, `top_k`, `min_p`, `repeat_penalty`, `presence_penalty`), `think` (`supported`, `defaultEnabled`, `reasoningBudget`, `thinkSampling`), and `llama` (`gpuLayers`, `flashAttn`, `kvCacheTypeK`, `kvCacheTypeV` `f16`/`q8_0` with Flash Attention compatibility validation).
  - **Reset & API**: `/api/profiles`, `/api/profiles/resolve`, `POST /api/profiles/reset` (`scope`: `variant` or `model`), and `DELETE /api/profiles/<key>`.
- **ARM64 (`GenieXAdapter`, `backend/app/runtimes/geniex_adapter.py`)**:
  - Model lifecycle via `geniex pull` (`aihub`, `hf`, `localfs`), `geniex list --format json`, and variant-safe `geniex remove <model>:<precision> -y`.
  - `geniex serve --keepalive` defaults to `900s` (configurable `60–86400s` on ARM64).
  - Polls `GET /status` and `GET /health` (`503`) for `loadedModel`, `loadedDevice` (`HTP0`), `loadState`, and `keepAliveSeconds`.
  - QAIRT models use `4096` context; `llama_cpp` GGUFs default to `8192` (or profile/runtime `contextSize`) via per-request `nctx`.
  - Verifies sampler compatibility against GenieX v0.12.1 `/docs/swagger.yaml` (`GENIEX_SUPPORTED_SAMPLERS`: `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `presence_penalty`), translates profile `repeat_penalty` → `repetition_penalty`, discloses unsupported/ignored settings, and preserves `temperature`/`top_p`/`presence_penalty` on 400/422 fallbacks.
- **x64 (`LlamaCppAdapter`, `backend/app/runtimes/llamacpp_adapter.py`)**:
  - HF pulls run `llama download -hf <repo>:<quant>` (`PullJobManager.start_llama_pull`) with live progress polled from `blobs/*.downloadInProgress` and subprocess cleanup on app shutdown (`PullJobManager.stop_all`).
  - Discovery uses `llama serve --cache-list` enriched from `~\.cache\huggingface\hub`; `read_gguf_metadata()` skips large scalar/string arrays (`O(1)` seek for scalar arrays) and preserves partially parsed fields.
  - VRAM & KV-cache fit estimator (`estimate_llama_fit()`, `inspect_hf_repo()`): uses `1.5%` tensor alignment padding, context-scaled CUDA runtime buffer, architecture/metadata-aware KV cache (`qwen35`, `lfm2`/`lfm3`, `gemma3`/`gemma4`, exact GGUF `blockCount`/`headCountKv`/`headDimK`/`headDimV`, and `q8_0` KV quant), Hugging Face `gguf.architecture`/`gguf.total`, and live `nvidia-smi` free VRAM.
  - Serves HF-cached models via `llama serve -hf <repo>:<quant> --offline` (applying `--reasoning-format`, `--reasoning-budget`, `-fa`, `-ctk`, `-ctv` when supported) and linked local GGUFs via `llama serve -m <path>` (unlinking never deletes source files).
  - Smart reload via `_loaded_launch_signature`: restarts owned server only when launch-time params change (`model`, `ctx`, `ngl`, `reasoningBudget`, `-fa`, `-ctk`, `-ctv`); sampling/system-prompt updates apply immediately without reload. External servers are never restarted, with unapplied launch settings disclosed.
  - Fallback chain on HTTP `400`/`422` preserves all sampling parameters first (dropping `chat_template_kwargs`/`stream_options`), then drops non-OpenAI samplers (`top_k`, `min_p`, `repeat_penalty`) with SSE disclosure while preserving `temperature`/`top_p`/`presence_penalty`.
- **Shared Backend, UI & Tests (`backend/`, `frontend/`, `README.md`)**:
  - Diagnostics: `python backend\run.py --check` (`--json`). `Launch GenieChatX.cmd` auto-creates `backend\.venv` only when missing; existing broken/wrong-arch `.venv` directories are flagged without modification.
  - Chat streaming: `ThinkTagStreamParser` + `reasoning_content`, mid-stream `event: error`, `stream_options: {"include_usage": true}` + `event: stats`, `budget_context()` preserving search citation instructions alongside custom `systemPrompt`, and `compute_max_tokens()` honoring profile `maxTokens` clamped to live headroom.
  - Agentic Web Search (`proxy_agentic_chat_stream()`): routes Web Search prompts as `Think → web_search → Think → Answer` via OpenAI tool calling (capped at `max_tool_rounds=2` search rounds before a final no-tools synthesis round) with continuous deduplicated `[N]` citations and automatic HTTP `400`/`422` + `forceSearch` direct pre-search fallback.
  - UI: Collapsible **Model Profile** editor under **Models → Installed Models** with separate **Reset Variant** and confirmed **Reset Whole Model** actions; Chat header places **Think** left of **Web Search** (auto-disabling Think with tooltip when `thinkSupported === false`); messages render chronological `.msg-steps` (`Thinking`, `Searching web`) and a **Search anyway** button when Web Search is enabled and `usedWebSearch === false`.

## Verified Results
- **Automated Suite**: `.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v` — **49 tests (`48 passed, 1 skipped`, `14.371s`, `OK`)** on x64 RTX 3060 across `test_api.py`, `test_environment.py`, `test_profiles.py`, `test_runtimes.py`, and `test_hardware.py` (real `skipUnless` host probes passing for Windows, NVIDIA CUDA, and `llama.exe`/HF GGUF cache while skipping ARM64 GenieX); `compileall`, `node --check frontend/app.js`, and HTML/JS DOM ID check (`0` missing) all passed.
- **Windows 11 x64 (`i9-12900K`, `RTX 3060 12 GiB CC 8.6`, CUDA `13.5`, `llama.exe` 1.1.1-dev build `13004`, Python `3.12.10` x64)**:
  - Verified `read_gguf_metadata()` on real `openbmb/MiniCPM5-2B-GGUF:Q8_0` (`2.68 GB`): parsed `{architecture: "llama", blockCount: 42, headCountKv: 2, contextLength: 131072}`.
  - Verified live `MiniCPM5-2B-GGUF:Q8_0` CUDA inference with `minicpm5` preset + `-fa on -ctk q8_0 -ctv q8_0 --reasoning-budget 2048` across 3 coding prompts (`103.2–103.5 tok/s` decode, `2307.5–3462.8 tok/s` prompt, clean output, zero repetition, same server PID `35564` preserved after `temperature=0.2` update).
  - Verified live `unsloth/Qwen3.5-9B-GGUF:Q6_K` (`7.80 GiB` incl. `mmproj`) on RTX 3060 12 GiB: `8.73 GiB` estimate → `Full GPU fit` (`-ngl 99`, `2,094 MiB` free VRAM remaining), **`41.6–42.1 tok/s`** decode and **`457.8–745.9 tok/s`** prompt across 3 turns including Web Search and Think (`--reasoning-budget 2048`), plus live agentic search (`43.9 tok/s` skipping search on pure math; `44.0 tok/s` running `think:0 → tool_start/tool_result → think:1 → answer` on a pronoun follow-up).
  - Previously verified `run.py --check`, `llama download -hf`, `llama serve --cache-list`, `Qwen3.5-4B-GGUF:Q8_0` VLM PNG inference (`'Red'`, `50.1 tok/s`), `--reasoning-budget 2048` (`61.3 tok/s`), text-only image `HTTP 400` guard, SearXNG search, Stop cancel, owned cleanup, and HF variant deletion.
- **Windows 11 ARM64 (`Snapdragon X X1P64100`, `15.6 GiB RAM`, `geniex` v0.12.1, Python `3.13.17` ARM64)**:
  - Previously verified `run.py --check`, owned start/stop + external preservation, `21` AI Hub models, HF inspect (`Q4_0`), bare-delete & empty-PDF `HTTP 400` guards, `auto` (`ddgs_auto`) + SearXNG search, conversations CRUD, QAIRT & GGUF NPU SSE + stats (`20.3 tok/s`, `HTP0`, `keepalive=900`), PNG VLM chat (`'Dark blue'`) + text-only image `HTTP 400` guard, `contextSize`/`keepAliveSeconds` config, Think SSE (`Qwen3.5-4B:Q4_0`), and Stop cancel (predates model profiles).

## Untested Configurations / Next Targets
- **Windows 11 ARM64 (`Snapdragon X`)**: Live smoke test of `GenieXAdapter` `/docs/swagger.yaml` sampler verification, `repetition_penalty` / `min_p` / `presence_penalty` forwarding, per-model profile disclosures, UI Profile card, and live `web_search` tool calling after model-profile and agentic-search updates.
- **Low-VRAM x64 GPUs (`GTX 1650 SUPER 4 GiB`, `RTX 2060 6 GiB`)**: Live partial-offload + `-fa on -ctk q8_0 -ctv q8_0` verification on tight 4–6 GiB VRAM budgets (as well as Pascal CC 6.1 / Blackwell CC 12.0).
- **Other `MODEL_EXAMPLES.md` families**: Live hardware sampling checks on `LFM3`, `LFM3-VL`, `LFM2.5`, `Ministral-3-Reasoning`, `Granite 4.2`, and `Gemma 4`.
