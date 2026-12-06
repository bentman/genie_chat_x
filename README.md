# genie_chat_x

A lightweight, local-first Windows 11 ARM64 desktop chat & model manager built around **Qualcomm GenieX** (`Hexagon NPU` + `Adreno GPU`).

* No Electron runtime pretending a chat box needs 400 MB of RAM before loading a model.
* No cloud account, vector database, or manual terminal juggling every time you want to ask a question.
* Built because finding a simple, native Snapdragon NPU desktop app with chat, document drop, web search, and sane quant guidance turned out to be harder than just building one.

> Copilot+ PCs promised effortless on-device AI. Turns out the silicon arrived before the desktop software did—so here we are.

---

## Why This Exists

Most Windows ARM64 chat clients either ignore the Hexagon NPU and fall back to CPU/GPU, wrap `geniex serve` with unvetted binaries, or expect you to live in PowerShell remembering precision tags and localhost ports. **genie_chat_x** puts a clean Microsoft Edge App Mode window in front of `geniex`, keeps the backend small under `backend\app\api\`, and handles model maintenance without pretending a 16 GB laptop can comfortably run everything.

---

## Prerequisites & Drivers (Important on Snapdragon X)

1. **Qualcomm GenieX CLI** installed (`geniex.exe` on `PATH` or `%LOCALAPPDATA%\GenieX CLI\geniex.exe`).
2. **Microsoft Edge** (ships with Windows 11; used for standalone `--app=` windowing, falling back to your default browser if missing).
3. **Python 3.13 (ARM64)** for `backend\.venv` (`pypdf==6.21.4` and `ddgs==9.16.1`).
4. **Updated Snapdragon GPU & NPU Drivers:**
   > Windows Update's Microsoft-validated Surface/OEM drivers can lag several months behind what `geniex` (`QAIRT` / `llama.cpp` HTP) expects. Install Qualcomm's **Snapdragon Control Panel** (via the Microsoft Store) and use its **Software Update** view to keep both the **Adreno GPU** and **Hexagon NPU** drivers current before blaming the laptop.

---

## Quick Start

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
1. Checks `%LOCALAPPDATA%\GenieChatX\instance.json`—if already running, reopens the window against the existing instance instead of spawning a duplicate server.
2. Health-checks `127.0.0.1:18181/v1/models` and starts `geniex serve` only if offline (and only stops `geniex serve` on **Quit App** if this app spawned it).
3. Starts the local loopback server on `127.0.0.1:18383` (or an ephemeral port if `18383` is occupied) and opens Edge App Mode.

---

## What It Does

* **Chat & Conversations:** Proxied SSE streaming through Python (`Stop`, `Retry`, optional **Think** toggle keeping `reasoning_content` separate), atomic conversation persistence (create, rename, delete), and combined context budgeting across history, attachments, and search snippets with explicit truncation disclosures.
* **Local Document Drop:** Drag & drop `.pdf`, `.docx`, or plain text/code files directly into the chat. Scanned/image-only PDFs with no selectable text are rejected clearly instead of silently attaching empty context (OCR and vector DBs sold separately).
* **Configurable Web Search:** Selectable from the header pull-down and configurable under the **Search** tab:
  * **Auto** (tries `ddgs` auto-routing → Google Free → Bing/Yahoo → DuckDuckGo, plus optional Wikipedia)
  * **Google (Free)** & **DuckDuckGo (`ddgs`)** — zero-key local search via `ddgs`
  * **SearXNG (Local / Self-hosted)** — configurable endpoint URL (requires `format=json`)
  * **Tavily (API or Local Endpoint)** — configurable URL + optional API key / `TAVILY_API_KEY`
  * Sends only the distilled query (never attachments or conversation history), labels snippet-based answers, shows clickable links, and offers **Continue without search** on failure.
* **Model Selection, Download & Maintenance:**
  * Installed models read via `geniex list --format json`.
  * **Qualcomm AI Hub** catalog defaults to chipset-compatible NPU models (`geniex model list`).
  * **Hugging Face (GGUF)** search + repo inspection groups split shards (`-00001-of-00002.gguf`) and `mmproj` projectors, recommends **`Q4_0`** as the Hexagon NPU starting point, and separates accelerator compatibility from a conservative dynamic free-RAM fit estimate.
  * **Local Import (`localfs`)** copies a model folder or AI Hub `.zip` into GenieX's cache after checking free disk space.
  * **Variant-Safe Deletion** requires explicit `<model>:<precision>` targets (`geniex remove <model>:<precision> -y`) so deleting one quant never wipes sibling precisions by accident.

---

## Architecture & Layout

```mermaid
flowchart LR
    Launch["Launch GenieChatX.cmd"] --> Run["backend/run.py<br/>(single-instance + Edge App Mode)"]
    Run --> Server["backend/app/server.py<br/>(127.0.0.1:18383 · Host/Origin/Token)"]
    Server --> Chat["api/chat.py"]
    Server --> Models["api/models.py"]
    Server --> Files["api/files.py"]
    Server --> Search["api/search.py"]
    Chat -->|"--host 127.0.0.1:18181 --origins ..."| GenieX["geniex serve<br/>(Hexagon NPU / Adreno GPU)"]
```

| Path | Role |
|---|---|
| `Launch GenieChatX.cmd` | Single-click Windows launcher |
| `frontend\` | Plain HTML/CSS/JS UI (`index.html`, `styles.css`, `app.js`) |
| `backend\run.py` | Single-instance lock, port fallback, Edge App Mode launcher |
| `backend\app\server.py` | Loopback HTTP router + `Host` / `Origin` / `X-Session-Token` checks |
| `backend\app\api\geniex.py` | `geniex serve` health/owned lifecycle + Windows RAM/disk telemetry |
| `backend\app\api\models.py` | `geniex list --format json`, AI Hub, HF quant advisor, pull jobs, `localfs` |
| `backend\app\api\files.py` | `.pdf` (`pypdf`), `.docx` (`zipfile` + XML), and text extraction |
| `backend\app\api\search.py` | Search config store + Google/DuckDuckGo (`ddgs`), SearXNG, Tavily, Wikipedia |
| `backend\app\api\chat.py` | SSE proxy, combined context budgeter, saved `conversations.json` store |

Runtime state lives under `%LOCALAPPDATA%\GenieChatX\` (`conversations.json`, `search_config.json`, `instance.json`, `edge-profile\`); model weights stay in GenieX's own cache (`%USERPROFILE%\.cache\geniex\models`).

---

## Verification

```powershell
.\backend\.venv\Scripts\python.exe -m unittest discover -s .\backend\tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
