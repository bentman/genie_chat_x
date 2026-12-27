# `agy` (Antigravity CLI) Usage Summary — `genie_chat_x`

- **Role & Harness:** Google Antigravity CLI (`agy`) is a Go-based terminal coding agent harness (successor to Gemini CLI) that supports non-interactive runs (`-p` / `--prompt`), execution modes (`--mode=accept-edits`), slash commands (`/config`, `/model`, `/agents`, `/mcp`), and workspace/global rules (`~/.gemini/antigravity-cli/settings.json`, `.agents/rules/`).
- **API-Key & Base-URL Mode:** Since `agy` `1.1.13+`, setting `"modelProvider": "gemini"` in `~/.gemini/antigravity-cli/settings.json` together with `GEMINI_API_KEY` enables API-key mode rather than browser/keyring OAuth; `GOOGLE_GEMINI_BASE_URL` can point Gemini-format requests at an alternate endpoint (such as a local loopback translation proxy). genie-launch supplies `"modelProvider": "gemini"` in a session settings file passed with `agy --settings <file>`, not in `~/.gemini/antigravity-cli/settings.json`.
- **Local `llama.cpp` Translation Architecture (`genie_chat_x`):** Because `llama.cpp` (`llama-server` / `llama serve`) exposes OpenAI/Anthropic-style endpoints rather than Gemini's native `generateContent` (`/v1beta`) API, `agy` is wired through a local loopback proxy, the genie gateway (`http://127.0.0.1:<gateway-port>`), that translates Gemini `contents`/`parts`/system instructions, tool declarations/calls/responses, streaming events, and model names to the model server (`http://127.0.0.1:<port>/v1/chat/completions`).
- **Session launch (as implemented):**
  - `agy --settings <session folder>\agy.settings.json --model genie-local`, with `GEMINI_API_KEY=<session key>` and `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:<gateway-port>`.
  - Session settings file:

    ```json
    {
      "modelProvider": "gemini",
      "customModelsConfig": {
        "customModels": {
          "genie-local": {
            "modelName": "gemini-api://127.0.0.1:<gateway-port>/models/genie-local",
            "label": "<model id> (local)",
            "maxTokens": 32768,
            "maxOutputTokens": 4096
          }
        }
      }
    }
    ```

  - `maxTokens` is the session context (values between `32,768` and `65,535` are clamped to `32,768`). `maxOutputTokens` is capped at `4,096` below `65,536` tokens, and otherwise a quarter of `maxTokens` (at most `32,000`), so agy compacts before the context is full.
- **Implementation Guardrails for `agy`:**
  - `~/.gemini/antigravity-cli/settings.json` is not edited. `GOOGLE_GEMINI_BASE_URL` and `GEMINI_API_KEY` are set only in the agent process environment.
  - `agy` is given the custom model `genie-local`; the gateway answers for it with the active model, whose server alias is the installed model id.
  - Start only owned local processes (an existing model server is never reused). The launcher waits for the model server's `/health` to return 200; the gateway runs inside the launcher and is listening before `agy` starts.
