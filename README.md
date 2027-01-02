# <img src="frontend/assets/jade.png" width="48" height="48" alt="" align="center"> genie_chat_x

![Lamp address: 127.0.0.1](https://img.shields.io/badge/Lamp_address-127.0.0.1-0c6b67)
[![Wishes: Memory permitting](https://img.shields.io/badge/Wishes-Memory_permitting-6743c4)](MODEL_EXAMPLES.md)
[![Windows 11: x64 + ARM64](https://img.shields.io/badge/Windows_11-x64_%2B_ARM64-1d5fc4)](#manual-setup-or-if-you-prefer-doing-things-by-hand)
![Status: Active](https://img.shields.io/badge/Status-Active-2a7330)
[![License: MIT](https://img.shields.io/badge/License-MIT-44525e)](LICENSE)

Private, local AI chat and coding-agent launcher for Windows 11.

- Not an Electron app pretending a chat box needs 400 MB of RAM before loading a model.
- No cloud account, vector database, or terminal juggling every time you want to ask a question.

> Copilot+ PCs on ARM64 promised effortless on-device AI.  
> Turns out the silicon arrived before the desktop software did—so here we are.

---

## 📐 1. Setup

### Quick-Start (Recommended)

Run in PowerShell to install or update. No Git required:

```powershell
irm https://raw.githubusercontent.com/bentman/genie_chat_x/main/install.ps1 | iex
```

The installer downloads Genie Chat X, then checks for Python and your PC's model runtime (`geniex.exe` on Snapdragon X, `llama.exe` on x64) and offers to install anything missing.

- **App folder:** `%LOCALAPPDATA%\Programs\GenieChatX` (or `%GENIE_HOME%` if set).
- **Chats and settings:** `%LOCALAPPDATA%\GenieChatX`, kept even if you install elsewhere or uninstall.

To pass options (`-GenieHome`, `-WhatIf`, or `-Uninstall`), run the scriptblock with arguments:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/bentman/genie_chat_x/main/install.ps1))) -Uninstall
```

For a custom install folder, pass the same `-GenieHome` when updating or uninstalling.

### Manual Setup (or if you prefer doing things by hand)

1. **System requirements:** Windows 11, Microsoft Edge, and native Windows Python 3.10+ (3.12 or 3.13 recommended).
   ```powershell
   winget install Python.Python.3.13
   ```
2. **Download or clone** this repository, then open the folder in PowerShell.
3. **Install your hardware runtime:**

   - **Snapdragon X (ARM64):**
     1. Update graphics and NPU drivers via **[Snapdragon Control Panel](https://apps.microsoft.com/detail/9nf8h0h7wmlt?hl=en-US&gl=US)** → **Software Update**.
     2. Install Qualcomm GenieX CLI (default NPU runtime):
        ```powershell
        winget install --id Qualcomm.GenieX.CLI --exact --source winget --architecture arm64 --scope user
        ```
     3. *(Optional, parallel)* Install native ARM64 `llama.cpp` (`llama-server.exe`) for Adreno OpenCL GPU / CPU:
        ```powershell
        winget install --id ggml.llamacpp --exact --source winget --architecture arm64 --scope user
        ```

   - **Windows x64 — NVIDIA GPU:**
     1. Update your GPU driver in the **[NVIDIA App](https://www.nvidia.com/en-us/software/nvidia-app/)** (**Drivers → Download → Install**).
     2. Install the CUDA Toolkit:
        ```powershell
        winget install Nvidia.CUDA
        ```
     3. Install [llama.app](https://llama.app/docs/installation):
        ```powershell
        irm https://llama.app/install.ps1 | iex
        ```

   - **Windows x64 — CPU only:**
     Install llama.app; `genie_chat_x` will use CPU mode:
     ```powershell
     irm https://llama.app/install.ps1 | iex
     ```

> AMD GPU and Intel GPU/NPU support is not ready yet—currently in the "best-effort" workshop.

---

## 🚀 2. Launch

Double-click **`GenieChatX.cmd`** or run it from PowerShell:

```powershell
& ".\GenieChatX.cmd"
```

First launch creates `backend\.venv`, installs dependencies, starts the local backend, and opens the UI in Microsoft Edge App Mode (falling back to your default browser if Edge isn't available).

To check Python, hardware, and runtime status without changing anything:

```powershell
.\backend\.venv\Scripts\python.exe .\backend\run.py --check
```

---

## 💬 3. Using the App

### Add a Model

Open **Models → Explore** (see [MODEL_EXAMPLES.md](MODEL_EXAMPLES.md) for curated picks by GPU memory):

- **Hugging Face (GGUF):** Browse Trending, Most downloaded, Most liked, or Newest models, filter by family chip (`Qwen`, `DeepSeek`, `Gemma`, `Llama`, `Mistral`, and more), or search by name. When a family has a suitable match, **Suggested** marks the first model and **Best** marks the preferred version.
- **Snapdragon X:** `Q4_0` runs best on the NPU. Switch to **Qualcomm AI Hub (NPU)** for Hub bundles (fixed at 4,096 tokens and often temperamental), or **Local file or folder** to import a folder or `.zip`.
- **Windows x64:** Switch to **Local file or folder** to link a local `.gguf` file without copying it.

Before downloading from Hugging Face, check both badges:
- **Memory Estimate** shows whether the model fits your GPU/RAM for everyday chat (with a VRAM/RAM breakdown bar).
- **Coding Fit** shows whether it can hold enough context (32K+) on your GPU for coding agents.

### Chat, Files, Images & Search

Open **Chat**, pick a model, and start typing:

- **Files:** Drop or paste PDF, Word (`.docx`), or plain-text/code files (`.txt`, `.md`, `.csv`, `.json`, `.py`, `.ps1`, and friends). Other formats are politely turned away.
- **Images:** Drop or paste `.png`, `.jpg`, `.webp`, or `.gif` images (with a vision-capable model).
- **Think:** Toggle reasoning mode on for harder questions, off for quick answers.
- **Web Search:** Send sanitized keywords (passwords and ID numbers stripped) to a search provider; the model reads short result summaries (and can open pages on demand), not your chat history.
- **Extras:** Edit and resend messages, copy replies, or export the conversation as Markdown.

### Configure Search (Optional)

Open the **Web search** tab. **DDGS (auto-meta)** (the default) and **Google** work out of the box with no setup.

For your own backend, add a local **SearXNG** URL (`format=json` enabled), or configure **Tavily** (cloud `api.tavily.com` requires an API key; a local proxy can omit it).

### Faster Replies with Drafters (Optional)

A **drafter** is a small helper model that guesses the next few words so the big model only has to check them. Think of an eager intern finishing your sentences: sometimes brilliant, sometimes just in the way.

Open **Models → Your models**, pick a model, and look for **Drafter** (you can also pick and download one directly when downloading a model in **Explore**):

- **Recommended** in Explore marks a drafter from the model’s own repository that fits the selected version. Third-party drafters marked **Compatible** require manual selection.
- **Automatic** in llama.cpp uses only built-in drafters or those downloaded from the model's own repository. GenieX defaults to no drafter.
- **Find drafters on Hugging Face:** With llama.cpp, the app checks for matches when you open a model. On GenieX, click to search. After downloading a drafter, select it to save your choice. Downloaded drafters can also be deleted from **Downloaded drafters** below the model list.
- **Repeat text from the chat** (GenieX only): nothing to download. Handy when editing text or code.
- **No drafter:** no intern today.

Replies got slower? Switch it to **No drafter**. No feelings will be hurt.

### Knobs for Tinkerers (Also Optional)

Select an installed model under **Models → Your models** to view its details and tune context length, temperature, GPU/KV memory settings, MoE split, drafter, sampling, thinking behavior, or the system prompt (built-in family presets are on by default). Runtime settings and the server log live under **Models → Hardware & setup**. Not sure what any of that means? Leave it alone. The defaults won't be offended.

Also in **Models → Your models**, for those who can't see a button without pressing it:

- **MoE model split (llama.cpp):** for Mixture-of-Experts models, **Model split (MoE)** defaults to **Automatic**. On NVIDIA, large models can keep experts in system RAM and cache them on the GPU. Force **Experts in RAM + GPU cache** or **Whole model on GPU**, or fine-tune **Expert cache on GPU (MiB)**, **Expert layers in RAM**, and **CPU share of cache misses** under **Advanced — Server settings**.
- **llama.cpp (x64):** under **Advanced — Server settings**, set how many replies run at once, or unload the model when it's been idle (your GPU enjoys a nap too).
- **GenieX:** choose **Run on** (NPU, graphics, processor, or mixed) and **NPU power**.
- **Extra options:** one per line, for llama (in **Your models**) or GenieX (under **Hardware & setup**).

> ⚠️ Options such as `--tools`, `--agent`, or MCP let the model run commands and change files on your PC. If you wouldn't hand your keyboard to a confident stranger, skip them.

---

## ⌨️ 4. Coding Agents (`genie`)

If you use **Claude Code**, **Codex CLI**, **Copilot CLI**, or **Antigravity CLI (`agy`)**, `genie` can point them at your local model for a single session—without touching your normal cloud setup.

### From the App
Open **Coding agents** in GenieChatX, copy the command, and paste it into PowerShell in your project folder. GenieChatX closes first to free memory for the agent (your chats are already saved; if a reply, unsent message, or download is active, it stays open and tells you why).

### From the Terminal
Run this once, then open a new terminal:

```powershell
.\genie.cmd --install
```

Then, in any project folder:

```powershell
genie claude
genie codex --model unsloth/Qwen3.5-4B-GGUF:Q4_0
genie copilot -- -p "explain this project"
```

Everything after `--` goes straight to the agent. Use `genie --list` to see installed models and agents, and `genie --uninstall` to remove the command.

### Options & Examples

| Option | Effect |
|---|---|
| `-h`, `--help` | Show `genie` help |
| `--model MODEL` | Installed model to use (any unambiguous part of its name works) |
| `--context TOKENS` | Context size, 24,576 to 1,048,576 (default: the one saved in the app, or what fits) |
| `--think` / `--no-think` | Turn the model's thinking on or off |
| `--mcp` | Also load your MCP servers (left out by default) |
| `--list` | List installed models and agents |
| `--install` | Make `genie` available from any folder |
| `--uninstall` | Undo `--install` |

```powershell
genie agy --model gemma-4-12b             # match a model by part of its name
genie claude --context 32768              # pick the context size yourself
genie codex --no-think                    # skip the model's thinking
genie claude -- --help                    # show the agent's own help, not genie's
genie claude --model qwen3.5 --context 65536 --think -- -p "explain this project"
```

### Good to Know

- **Session-only:** Typing `claude`, `codex`, `copilot`, or `agy` on its own still uses your usual cloud model.
- **Local replies, agent tools:** Model replies come from your local GPU/NPU; the agent's own web tools or extensions may still go online (Copilot runs in offline mode).
- **Memory & context:** `genie` loads a model with the settings saved in the app (**Models → Your models**); `--context` and `--think` change them for one session. Agents need room, so a saved context below 32K is raised to 32K. If 32K does not fit on an NVIDIA GPU, `genie` stores the conversation in a smaller format (Q8, then Q5, then Q4), then in system RAM, and tells you. Below 24K it stops, so 4,096-token Qualcomm AI Hub models cannot be used.
- **MCP servers:** Their tools can fill much of a local model's context, so Claude, Codex, and Copilot start without them; add `--mcp` to load them for one session. `agy` has no such switch and always loads its own.
- **Codex defaults:** Web search and ChatGPT account connectors are off, and plugins are off below 100,000 tokens. Pass `-- -c features.apps=true -c features.plugins=true` to re-enable them.
- **Reality check:** Small models can be slow or make mistakes (big ones too, just more confidently). Press `Esc` or `Ctrl+C` to stop a stuck model, and review changes before keeping them.

---

## 🛠️ Troubleshooting

- **App won't start?** Run the diagnostic check in PowerShell:
  ```powershell
  .\backend\.venv\Scripts\python.exe .\backend\run.py --check
  ```
  If `backend\.venv` doesn't exist yet, `GenieChatX.cmd` runs this check automatically when setup fails.
- **Model won't load after you changed a setting?** Open **Models → Hardware & setup → Server log** (llama.cpp) to see what it's complaining about, or use **Reset variant** in **Models → Your models** to start fresh.
- **Hardware or runtime looks wrong?** Open **Models → Hardware & setup** in the app (or run the `--check` command above).

---

## 🪪 License

MIT License — see [LICENSE](LICENSE).
