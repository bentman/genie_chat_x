# ⚡ genie_chat_x

Private, local AI chat for Windows 11—no cloud account required.

* No Electron runtime pretending a chat box needs 400 MB of RAM before loading a model.
* No cloud account, vector database, or manual terminal juggling every time you want to ask a question.

> Copilot+ PCs on ARM64 promised effortless on-device AI.  
> Turns out the silicon arrived before the desktop software did—so here we are.

---

## 📐 1. Setup (Pick Your PC)

All PCs use **Microsoft Edge** (built into Windows 11) and **Python 3.12+**:

```powershell
winget install Python.Python.3.13
```
*Python 3.12 works too — e.g. `Python.Python.3.13`* 👍 *& maybe `Python.Python.3.14`* 🤷‍♂️

### Snapdragon X (ARM64)
1. Update your graphics and NPU drivers using **Snapdragon Control Panel** (Microsoft Store → Software Update).

2. Install **Qualcomm GenieX CLI**:
   ```powershell
   winget install Qualcomm.GenieX.CLI
   ```

### Windows x64 (NVIDIA GPU or CPU)
1. **NVIDIA GPU users:** Keep your NVIDIA graphics driver up to date and install the CUDA Toolkit **first** (then open a new PowerShell window):
   ```powershell
   winget install Nvidia.CUDA
   ```
   *(Skip for CPU-only PCs. AMD and Intel graphics currently run in CPU mode — "best-effort" support is coming soon.)*

2. Install `llama.exe` in PowerShell:
   ```powershell
   irm https://llama.app/install.ps1 | iex
   ```

---

## 🚀 2. Launch

Double-click **`Launch GenieChatX.cmd`** (or run `.\Launch GenieChatX.cmd` in PowerShell).

First launch sets up automatically and opens the app window.

---

## 🧬 3. Using the App

1. **Models tab — Add a model:**
   * **Snapdragon X:** Install from **Qualcomm AI Hub**, download GGUF models from **Hugging Face**, or import a local folder/`.zip`.
   * **Windows x64:** Search and download GGUF models from **Hugging Face** (with GPU memory guidance), or link local `.gguf` files in place without copying.
   * Context length and GPU offload auto-size to your hardware by default; click **Profile** beside any installed model to adjust memory controls (context, and on x64: GPU layers, Flash Attention, KV cache), sampling, Think behavior, or system prompt (built-in family presets apply automatically and can be toggled on/off).
   * Optional runtime settings (context length, GenieX keep-warm time so the model doesn't wander off while you grab coffee, or a custom `llama.exe` path) live under **Models → Hardware & Setup**.
2. **Chat tab — Ask & attach:**
   * Pick a model above the chat and type a message (context meter, edit/resend, one-click copy, Markdown export, and per-reply speed stats included for bragging rights).
   * Drop files (`.pdf`, `.docx`, `.txt`/code — OCR and vector DBs sold separately) or drop/paste images (`.png`, `.jpg`, `.webp`, `.gif` on vision models).
   * Toggle **Think** for step-by-step reasoning and **Web Search** to let the model search the web on demand when needed (with a **Search anyway** button if it answers directly).
3. **Search tab — Optional provider setup:**
   * Free web search (**Auto**, **DDGS**, **Google**) works out of the box with no configuration.
   * Optionally configure a **SearXNG** URL or **Tavily** endpoint/key.

---

## 🛠️ Troubleshooting

* **App won't start?** Run the diagnostic check in PowerShell:
  ```powershell
  python .\backend\run.py --check
  ```
* **App starts, but hardware or a runtime looks wrong?** Open **Models → Hardware & Setup** inside the app (or run the same `--check` command above).

---

## 🪪 License

MIT License — see [LICENSE](LICENSE).
