# ⚡ genie_chat_x

A lightweight, local-first Windows desktop chat & model manager supporting **Qualcomm GenieX** (`Windows 11 ARM64` Hexagon NPU + Adreno GPU), **NVIDIA GTX/RTX CUDA** (`Windows x64` via `llama.cpp`), and **Windows x64 CPU** (`llama.cpp`).

* No Electron runtime pretending a chat box needs 400 MB of RAM before loading a model.
* No cloud account, vector database, or manual terminal juggling every time you want to ask a question.
* Built because finding a simple, native Snapdragon NPU desktop app with chat, document drop, web search, and sane quant guidance turned out to be harder than just building one.

> Copilot+ PCs promised effortless on-device AI.  
> Turns out the silicon arrived before the desktop software did—so here we are.

---

## ❔ Why This Exists

Most local desktop chat clients either ignore Qualcomm's Hexagon NPU on Snapdragon X laptops, wrap heavyweight runtimes (Electron + large Python ML stacks), or leave you juggling terminal flags and localhost ports across different hardware. **genie_chat_x** puts a clean Microsoft Edge App Mode window in front of a small stdlib-first Python backend, auto-detects your hardware and Python environment, routes to **GenieX** on Qualcomm ARM64 or **llama.cpp** (`CUDA` / `CPU`) on Windows x64, and gives realistic memory/VRAM guidance instead of pretending every laptop or GPU can run everything comfortably.

---

## 📐 Prerequisites & Runtimes

1. **Microsoft Edge** (ships with Windows 11; used for standalone `--app=` windowing, falls back to default browser if missing).
2. **Python 3.12 / 3.13** matching your machine's native architecture (`ARM64` or `x64`) for `backend\.venv` (`pypdf==6.21.4` and `ddgs==9.16.1`).
3. **Runtime Binary (by platform)**:
   * **Qualcomm Snapdragon X (Windows 11 ARM64):** Install **Qualcomm GenieX CLI** (`geniex.exe` on `PATH` or `%LOCALAPPDATA%\GenieX CLI\geniex.exe`) and keep **Adreno GPU** / **Hexagon NPU** drivers updated via **Snapdragon Control Panel**.
   * **Windows x64 NVIDIA GTX/RTX (`llama-cuda`):** Install `llama.exe` via `irm https://llama.app/install.ps1 | iex` (adds `llama.exe` to `PATH`), or point **Custom llama.exe Path** in **Models** at your copy.
   * **Windows x64 CPU (`llama-cpu`):** Uses `llama.exe` (`-ngl 0`).
   * *Note:* AMD/Intel GPUs are detected and reported accurately; Vulkan GPU acceleration is deferred to a future update, with `llama-cpu` used as the current x64 fallback.

Check your host architecture, GPU/driver CUDA compatibility, `.venv`, and runtime binaries non-destructively at any time:

```powershell
python .\backend\run.py --check
```

---

## 🚀 Quick Start

Double-click **`Launch GenieChatX.cmd`** in the repo root (or run from PowerShell):

```powershell
.\Launch GenieChatX.cmd
```

First-time `.venv` setup (if cloning fresh):

```powershell
python -m venv .\backend\.venv
.\backend\.venv\Scripts\python.exe -m pip install -r .\backend\requirements.txt
```

What happens on launch:
1. If `backend\.venv` does not exist yet, `Launch GenieChatX.cmd` checks your system and creates `backend\.venv` from a compatible native-architecture Python (if an existing `.venv` is incomplete or wrong-architecture, it warns cleanly instead of silently rebuilding it).
2. Checks `%LOCALAPPDATA%\GenieChatX\instance.json` — if already running, reopens the window against the existing instance instead of spawning a duplicate server.
3. Detects your host hardware and selects the active runtime automatically:
   * **Qualcomm ARM64 (`geniex`)**: probes `127.0.0.1:18181/v1/models` and starts `geniex serve` only if offline.
   * **Windows x64 (`llama-cuda` / `llama-cpu`)**: reuses an externally running `llama.exe` server on `127.0.0.1:18182` if present, or launches an owned `llama serve` process on demand when you send a chat message.
   * On **Quit App**, only processes spawned by `genie_chat_x` are stopped; externally managed servers are left untouched.
4. Starts the local loopback server on `127.0.0.1:18383` (or an ephemeral port if `18383` is occupied) and opens Edge App Mode.

---

## 🧬 What It Does

* **Chat & Conversations:** Proxied SSE streaming through Python (`Stop`, `Retry`, optional **Think** toggle keeping reasoning separate, and clean mid-stream error handling), live loaded-model & device status (`HTP0` / `CUDA` / `CPU`), per-reply speed stats (`tok/s` and token counts so you have bragging rights), cross-runtime conversation history (offering a compatible replacement if a chat's original model isn't on the active runtime), and automatic prompt + response token budgeting.
* **Local Document & Image Drop:** Drag & drop `.pdf`, `.docx`, or plain text/code files directly into the chat—or drop images (`.png`, `.jpg`, `.webp`, `.gif`) for vision-capable models. Scanned/image-only PDFs with no selectable text are rejected clearly (OCR and vector DBs sold separately), and sending an image to a text-only model is stopped immediately before wasting time loading it.
* **Configurable Web Search:** Selectable from the header pull-down and configurable under the **Search** tab:
  * **Auto** (tries `ddgs` auto meta-search → Google Free → Bing/Yahoo, plus optional Wikipedia)
  * **DDGS (Auto Meta)** & **Google (Free)** — zero-key local search via `ddgs`
  * **SearXNG (Local / Self-hosted)** — configurable endpoint URL (requires `format=json`)
  * **Tavily (API or Local Endpoint)** — configurable URL + optional API key / `TAVILY_API_KEY`
  * Sends only the distilled query (never attachments or conversation history), labels snippet-based answers, shows clickable links, and offers **Continue without search** on failure.
* **Model Selection, Download & Maintenance:**
  * **Qualcomm GenieX (`geniex`):** Reads installed models via `geniex list --format json`, supports **Qualcomm AI Hub** chipset-filtered NPU models, Hugging Face GGUF (`Q4_0` NPU starting point + dynamic RAM fit), `localfs` copy import, variant-safe `<model>:<precision>` deletion, configurable GGUF context length, and an adjustable keepalive timeout (`900s` default, so the model doesn't wander off while you grab coffee).
  * **NVIDIA CUDA / CPU (`llama.exe`):** Supports Hugging Face GGUF search, VRAM + FP16 KV-cache + partial-offload recommendations, native pulls via `llama download -hf` into `~\.cache\huggingface\hub` (overridable via `LLAMA_CACHE` / `HF_HUB_CACHE` / `HF_HOME`), `llama serve --cache-list` discovery, variant deletion, and **link-in-place** local GGUF registration (unlinking never deletes your source files).

---

## 🏗️ Architecture & Layout

```mermaid
flowchart LR
    Launch["Launch GenieChatX.cmd"] --> Run["backend/run.py<br/>(--check + single-instance + Edge)"]
    Run --> Server["backend/app/server.py<br/>(127.0.0.1:18383 · Host/Origin/Token)"]
    Server --> Env["environment.py<br/>(OS/Arch/GPU/CUDA/NPU/.venv)"]
    Server --> Runtimes["runtimes/registry.py<br/>(GenieXAdapter · LlamaCppAdapter)"]
    Server --> Shared["chat.py · models.py · files.py · search.py"]
    Runtimes -->|"127.0.0.1:18181"| GenieX["geniex serve<br/>(Qualcomm ARM64 NPU/GPU)"]
    Runtimes -->|"127.0.0.1:18182"| Llama["llama serve<br/>(Windows x64 CUDA / CPU)"]
```

| Path | Role |
|---|---|
| `Launch GenieChatX.cmd` | Single-click Windows launcher |
| `frontend\` | Plain HTML/CSS/JS UI (`index.html`, `styles.css`, `app.js`) |
| `backend\run.py` | Single-instance lock, `--check` diagnostics, port fallback, Edge App Mode launcher |
| `backend\app\environment.py` | Non-destructive OS/arch/emulation, GPU/CUDA, Qualcomm, Python/`.venv`, and runtime detection |
| `backend\app\runtimes\` | Small runtime adapters (`GenieXAdapter`, `LlamaCppAdapter`, `RuntimeRegistry`) |
| `backend\app\server.py` | Loopback HTTP router + `Host` / `Origin` / `X-Session-Token` checks |
| `backend\app\api\geniex.py` | `geniex serve` health/owned lifecycle + Windows RAM/disk telemetry |
| `backend\app\api\models.py` | GenieX & HF GGUF catalog/advisor, pull job management, safe deletion |
| `backend\app\api\files.py` | `.pdf` (`pypdf`), `.docx` (`zipfile` + XML), text extraction, and VLM image validation |
| `backend\app\api\search.py` | Search config store + `ddgs` auto meta-search, Google, SearXNG, Tavily, Wikipedia |
| `backend\app\api\chat.py` | SSE proxy (`reasoning_content` + `<think>` stream parser), context budgeter, `conversations.json` |

Runtime state lives under `%LOCALAPPDATA%\GenieChatX\` (`conversations.json`, `search_config.json`, `runtime_config.json`, `instance.json`, `edge-profile\`, plus optional `gguf_models.json` if you link local GGUFs). Model weights are stored in `~\.cache\geniex\models` (GenieX) and `~\.cache\huggingface\hub` (Hugging Face downloads for both GenieX and `llama.exe`).

---

## ✅ Verification

```powershell
.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v
```

---

## 🪪 License

MIT License — see [LICENSE](LICENSE).
