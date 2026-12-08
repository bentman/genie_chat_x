# ⚡ genie_chat_x

Private, local AI chat for Windows 11—no cloud account required.

---

## 1. Setup (Pick Your PC)

All PCs use **Microsoft Edge** (built into Windows 11) for the app window.

### Snapdragon X (ARM64)
1. Install **Python 3.12 or 3.13 (ARM64)**.
2. Install **Qualcomm GenieX CLI** (`geniex.exe`).
3. Keep your graphics and NPU drivers updated using **Snapdragon Control Panel** (Microsoft Store → Software Update).

### Windows x64 (NVIDIA GPU or CPU)
1. Install **Python 3.12 or 3.13 (x64)**.
2. Install `llama.exe` in PowerShell:
   ```powershell
   irm https://llama.app/install.ps1 | iex
   ```
3. **NVIDIA GPU users:** Keep your NVIDIA graphics driver up to date. *(AMD and Intel graphics currently run in CPU mode.)*

---

## 2. Launch

Double-click **`Launch GenieChatX.cmd`** (or run `.\Launch GenieChatX.cmd` in PowerShell).

First launch sets up automatically and opens the app window.

---

## 3. Using the App

1. **Models tab — Add a model:**
   * **Snapdragon X:** Install from **Qualcomm AI Hub**, download GGUF models from **Hugging Face**, or import a local folder/`.zip`.
   * **Windows x64:** Search and download GGUF models from **Hugging Face** (with GPU memory guidance), or link local `.gguf` files in place without copying.
   * Optional hardware/runtime settings (such as context length, GenieX keep-warm time, or a custom `llama.exe` path) are under **Models → Hardware & Setup**.
2. **Chat tab — Ask & attach:**
   * Pick a model from the top bar and type a message.
   * Drop files (`.pdf`, `.docx`, `.txt`/code) or images (`.png`, `.jpg`, `.webp`, `.gif` on vision models).
   * Toggle **Web Search** for live web results or **Think** for step-by-step reasoning.
3. **Search tab — Optional provider setup:**
   * Free web search (**Auto**, **DDGS**, **Google**) works out of the box with no configuration.
   * Optionally configure a **SearXNG** URL or **Tavily** endpoint/key.

---

## Troubleshooting

If the app does not start or your hardware isn't detected:
* Open **Models → Hardware & Setup** inside the app, **or**
* Run this check in PowerShell:
  ```powershell
  python .\backend\run.py --check
  ```

---

MIT License — see [LICENSE](LICENSE).
