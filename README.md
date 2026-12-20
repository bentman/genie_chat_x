# 🧞‍♂️ genie_chat_x

Private, local AI chat for Windows 11 using LLM and VLM models.

* Not an Electron runtime pretending a chat box needs 400 MB of RAM before loading a model.
* No cloud account, vector database, or terminal juggling every time you want to ask a question.

> Copilot+ PCs on ARM64 promised effortless on-device AI.  
> Turns out the silicon arrived before the desktop software did—so here we are.

---

## 📐 1. Setup

### Install (Quick-Start)

Run in PowerShell to install or update. No Git required.

```powershell
irm https://raw.githubusercontent.com/bentman/genie_chat_x/main/install.ps1 | iex
```

The installer downloads Genie Chat X, then checks for Python and your PC's model runtime (`geniex.exe` on Snapdragon X, `llama.exe` on x64) and offers to install any missing pieces.

- **App:** `%LOCALAPPDATA%\Programs\GenieChatX` by default, or `%GENIE_HOME%` if set. Run `GenieChatX.cmd` from that folder.
- **Chats and settings:** `%LOCALAPPDATA%\GenieChatX`, even if you install the app elsewhere. Uninstall keeps this folder.

To pass options (`-GenieHome`, `-WhatIf`, or `-Uninstall`), run the scriptblock with arguments—for example:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/bentman/genie_chat_x/main/install.ps1))) -Uninstall
```

For a custom folder, pass the same `-GenieHome` when updating or uninstalling.

### Manual install

Download or clone this repository, then open it in PowerShell.

### Requirements

* Windows 11
* Microsoft Edge
* A native Windows Python 3.10 or newer; Python 3.12 or 3.13 is recommended

Install Python if needed:

```powershell
winget install Python.Python.3.13
```

The app's launcher creates `backend\.venv` and installs the Python dependencies on first launch.

### Snapdragon X (ARM64)

1. Update the graphics and NPU drivers with **[Snapdragon Control Panel](https://apps.microsoft.com/detail/9nf8h0h7wmlt?hl=en-US&gl=US)**:
   **Software Update**

2. Install the Qualcomm GenieX CLI:
   ```powershell
   winget install Qualcomm.GenieX.CLI
   ```

### Windows x64

#### NVIDIA GPU

1. Download and install the **[NVIDIA App](https://www.nvidia.com/en-us/software/nvidia-app/)**.
2. Open **Drivers → Download → Install** and update the GPU driver.
3. Install the CUDA Toolkit:
   ```powershell
   winget install Nvidia.CUDA
   ```
4. Install [llama.app](https://llama.app/docs/installation):
   ```powershell
   irm https://llama.app/install.ps1 | iex
   ```

#### CPU only

Install llama.app; genie_chat_x will use CPU mode:

```powershell
irm https://llama.app/install.ps1 | iex
```

> AMD GPU and Intel GPU/NPU is not yet supported - coming soon: "best-effort" support in development.

---

## 🚀 2. Launch

Double-click **`GenieChatX.cmd`** or run:

```powershell
& ".\GenieChatX.cmd"
```

The first launch creates `backend\.venv`, installs dependencies, starts the local backend, and opens the app in Microsoft Edge App Mode. If Edge is unavailable, it opens in your default browser.

To check Python, hardware, and runtime status without changing anything:

```powershell
.\backend\.venv\Scripts\python.exe .\backend\run.py --check
```

---

## 🧬 3. Using the App

### 1. Add a model

Open **Models**:

* **Snapdragon X:** Search Hugging Face for GGUF models (Q4_0 runs best on the NPU), or import a local folder or `.zip`. Qualcomm AI Hub models are also listed, but they are fixed at 4,096 tokens and may not work reliably.
* **Windows x64:** Search Hugging Face for GGUF models or add a local `.gguf` file without copying it.

Select **Profile** beside an installed model to adjust context length, GPU memory settings, sampling, thinking behavior, or the system prompt. Built-in family presets are enabled by default.

Optional runtime settings are under **Models → Hardware & Setup**.

### 2. Start a chat

Open **Chat**, select a model, and enter a message.

You can:

* Drop or paste PDF, Word (`.docx`), and plain-text or code files (`.txt`, `.md`, `.csv`, `.json`, `.py`, `.ps1`, and friends). Other formats are politely turned away.
* Drop or paste `.png`, `.jpg`, `.webp`, or `.gif` images
* Enable **Think** for reasoning
* Enable **Web Search** for current information. Your question's keywords (with passwords and ID numbers removed) are sent to the search service, and the model reads the short result summaries, not the full pages.
* Edit and resend messages, copy replies, or export the chat as Markdown

### 3. Configure search (optional)

Open **Search**. **DuckDuckGo**, **DDGS**, and **Google** work without configuration.

For another provider, add a local SearXNG URL, or a Tavily endpoint (plus an API key if yours wants one).

---

## ⌨️ 4. Using 'genie' in cli-agent

If you have Claude Code, Codex CLI, Copilot CLI, or Antigravity CLI (`agy`) installed, it can run on your local model.

In the app, select **Coding agents**, copy a command, and paste it into PowerShell in your project folder. GenieChatX closes first, so the agent can use the memory. Your chats are already saved; if a reply is still being written, a message is unsent, or a model is downloading, it stays open and tells you why.

Or use the terminal directly. Run this once, then open a new terminal:

```powershell
.\genie.cmd --install
```

After that, in any project folder:

```powershell
genie claude
genie codex --model unsloth/Qwen3.5-4B-GGUF:Q4_0
genie copilot -- -p "explain this project"
```

Everything after `--` goes to the agent. `genie --list` shows installed models and agents, and `genie --uninstall` removes the command.

Options (`genie --help` shows the same list):

| Option | Effect |
|---|---|
| `-h`, `--help` | Show genie's help |
| `--model MODEL` | Installed model to use; any unambiguous part of its name works |
| `--context TOKENS` | Context size, 8,192 to 1,048,576 (default: the most the model supports that fits in memory) |
| `--think` / `--no-think` | Turn the model's thinking on or off |
| `--list` | List installed models and agents |
| `--install` | Make `genie` work from any folder |
| `--uninstall` | Undo `--install` |

Examples:

```powershell
genie agy --model granite               # pick a model by part of its name
genie claude --context 32768            # pick the context size yourself
genie codex --no-think                  # skip the model's thinking
genie claude -- --help                  # the agent's own help, not genie's
genie claude --model qwen3.5 --context 65536 --think -- -p "explain this project"   # all together now
```

* Settings apply to that session only; your usual agent setup is not changed.
* Replies come only from the local model. The agent's own web tools and extensions may still go online. Copilot runs in its offline mode.
* This applies only when you start the agent with `genie`. Typing `copilot` or `codex` on its own uses its usual cloud model.
* `genie` gives the model hints, such as PowerShell equivalents for Linux commands, but never stops it or turns its tools off. 
  - Press Esc or Ctrl+C in the agent to stop a model that is stuck.
* `genie` uses the most context the model supports that fits comfortably in free memory (GPU memory on NVIDIA). 
  - Use `--context 32768` to choose a size yourself; smaller uses less memory.
* Agents work best with 32,768 tokens of context or more. `genie` warns below that and refuses models with less than 16,384, so Qualcomm AI Hub models (4,096) cannot be used.
* Small models can be slow or make mistakes (big ones too, just more confidently). Review changes before keeping them.
* For Codex, web search and ChatGPT account connectors are off, and so are plugins when the context is under 100,000 tokens. 
  - Add `-- -c features.apps=true -c features.plugins=true` to turn them on.

---

## 🛠️ Troubleshooting

* **App won't start?** Run the diagnostic check in PowerShell:
  ```powershell
  .\backend\.venv\Scripts\python.exe .\backend\run.py --check
  ```
  If `backend\.venv` doesn't exist yet, `GenieChatX.cmd` runs this check for you when setup fails.
* **App starts, but hardware or a runtime looks wrong?** Open **Models → Hardware & Setup** inside the app (or run the same `--check` command above).

---

## 🪪 License

MIT License — see [LICENSE](LICENSE).
