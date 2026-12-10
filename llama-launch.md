# llama-launch (wrapper)

Run local coding agents with a model hosted by llama.cpp's `llama serve` command.

`llama serve` is the in-scope server command. `llama-server` is not used by this guide.

## Wrapper Concept

The project should provide one Ollama-like launcher for all supported coding agents:

```text
llama-launch claude <model>
llama-launch codex <model>
llama-launch copilot <model>
llama-launch agy <model>
```

The wrapper manages the shared server lifecycle and dispatches provider-specific configuration to the selected agent. It does not replace any coding agent with a generic chat client.

### Responsibilities

The wrapper should:

1. Resolve one model from a Hugging Face cached (or local GGUF path) model reference.
2. Assign a stable model alias, using `local` as the default.
3. Start `llama serve` with an explicit host, port, context size, and parallel setting.
4. Wait for `/v1/models` and verify that the requested alias is advertised.
5. Detect whether the required protocol endpoint is available before starting the agent.
6. Apply only the selected provider's session configuration.
7. Pass unrecognized launcher options through to the agent CLI.
8. Propagate the agent process exit code.
9. Remove only resources and processes created by this invocation.

The wrapper should never terminate or alter a pre-existing server it does not own. If a compatible server already owns the selected endpoint, reuse it after readiness and model verification.

### Suggested Command Shape

```powershell
llama-launch <provider> <model> [options]

llama-launch claude <owner>/<repo>:<quant> # uses  `~\.cache\huggingface\hub\models--<owner>--<repo>--<model>`
llama-launch codex C:\models\model.gguf --ctx-size 32768 # default settings aligned with established GenieChatX
llama-launch copilot hf:<owner>/<repo>:<quant> --port 9931 # tbd - ? port setting aligned with established GenieChatX
llama-launch agy C:\models\model.gguf # if agy, `--proxy-port 4000` is applied for compatibilty by default
```

Options beginning with provider-specific launcher settings can be handled by the provider block. Unsupported or unknown options should be forwarded to the agent CLI only after the server and provider configuration are valid.

### Shared Server Lifecycle

Use `llama serve` rather than `llama-server`:

```powershell
llama serve `
  -m "C:\models\model.gguf" `
  --alias local `
  --host 127.0.0.1 `
  --port 9931 `
  --ctx-size 32768 `
  --parallel 1 `
  --jinja
```

For a Hugging Face model:

```powershell
llama serve `
  -hf "<owner>/<repository>:<quantization>" `
  --alias local `
  --host 127.0.0.1 `
  --port 9931 `
  --ctx-size 32768 `
  --parallel 1 `
  --jinja
```

The wrapper should start and track the server as a child process only when no suitable server is already running. It should perform a bounded readiness loop, inspect `/v1/models`, and stop only the server it started during cleanup.

### Provider Dispatch

| Provider | llama.cpp route | Wrapper configuration |
|---|---|---|
| `claude` | Anthropic Messages at `/v1/messages` | Session environment or temporary settings file |
| `codex` | OpenAI Responses at `/v1/responses` | Per-invocation model-provider configuration |
| `copilot` | OpenAI Chat Completions at `/v1/chat/completions` | Temporary provider configuration |
| `agy` | Gemini API through a local translating proxy | Session Gemini settings and loopback proxy environment |

The provider block must not change the user's normal configuration outside the invocation. Agent-specific variables and temporary files must be cleaned up when the agent exits.

## Scope

- Target agents: `agy`, `claude`, `codex`, and `copilot`
- Server: llama.cpp `llama serve`
- Network: loopback only
- Model format: local GGUF or a Hugging Face model resolved by llama.cpp
- No cloud fallback is expected or configured

## Server Options

Consult the installed build before launch:

```powershell
llama serve --help
```

Specific model classes may require adjustments in addition to the basic options. Common areas to check in `llama serve --help` include:

- `-m`, `-hf`, `--alias`, and model selection
- `--host`, `--port`, and loopback binding
- `--ctx-size`, batch sizes, and parallel requests
- GPU and CPU layer/offload settings
- `--jinja`, chat templates, tool-call handling, and reasoning/think-mode settings
- tensor overrides for architecture-specific or hardware-specific layouts

Use the options exposed by the exact installed `llama serve` build. Do not copy `llama-server` examples or assume undocumented defaults.

## Start a Server

```powershell
llama serve `
  -m "C:\models\model.gguf" `
  --alias local `
  --host 127.0.0.1 `
  --port 9931 `
  --ctx-size 32768 `
  --parallel 1 `
  --jinja
```

For a Hugging Face model:

```powershell
llama serve `
  -hf "<owner>/<repository>:<quantization>" `
  --alias local `
  --host 127.0.0.1 `
  --port 9931 `
  --ctx-size 32768 `
  --parallel 1 `
  --jinja
```

Choose `--ctx-size`, offloading, and batch settings for the selected model and hardware. Coding or instruction-tuned models are preferable to base models.

## Verify the Server

```powershell
$BaseUrl = "http://127.0.0.1:9931"

Invoke-RestMethod "$BaseUrl/v1/models"
Invoke-RestMethod "$BaseUrl/health"
```

Confirm that the requested model alias is present. Then verify the API and features required by the agent:

- Chat Completions for `agy` translation or Copilot compatibility
- Anthropic Messages for Claude Code
- Responses for Codex
- Streaming
- Tool calls

Presence in `/v1/models` does not prove protocol or tool-call support.

## Claude Code

Set a Claude session to use llama.cpp's Anthropic Messages API:

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:9931",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "local",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "local",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "local"
  }
}
```

Launch Claude with a per-session settings file:

```powershell
claude --settings "C:\temp\llamacpp.settings.json" --model local
```

The wrapper should save inherited Claude variables, create or select the settings file for this invocation, launch Claude, and restore the inherited variables in `try/finally`. The settings file or environment changes must not remain active after the Claude process exits.

Do not append `/v1` to `ANTHROPIC_BASE_URL`; Claude Code appends `/v1/messages`.

Claude Code can use llama.cpp directly through Anthropic Messages; no translation proxy is required for this integration.

## Codex CLI

Configure a named llama.cpp provider:

```toml
[model_providers.llamacpp]
name = "llama.cpp"
base_url = "http://127.0.0.1:9931/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

Launch Codex with the provider and model:

```powershell
codex `
  --model local `
  -c 'model_provider="llamacpp"' `
  -c 'model_providers.llamacpp.name="llama.cpp"' `
  -c 'model_providers.llamacpp.base_url="http://127.0.0.1:9931/v1"' `
  -c 'model_providers.llamacpp.wire_api="responses"' `
  -c 'model_providers.llamacpp.requires_openai_auth=false' `
  -c 'model_providers.llamacpp.supports_websockets=false' `
  -c 'model_context_window=32768'
```

Set `model_context_window` to the server's actual context size.

The wrapper should prefer `-c` overrides or a temporary profile. It should not make llama.cpp the user's default top-level Codex provider.

## Copilot CLI

Configure Copilot's external provider only after verifying the provider schema supported by the installed Copilot CLI release. Point it at:

```text
http://127.0.0.1:9931/v1
```

Use the local model alias as the model ID. Verify Chat Completions or Responses behavior, tool calls, streaming, and context limits against the selected llama.cpp and Copilot versions.

The wrapper should generate a temporary provider file for the invocation and set `COPILOT_PROVIDERS_CONFIG` to that file. It should restore inherited Copilot variables and delete the temporary file after the process exits. Managed `local_model` mode is an alternative provider mode, but it is not a safe second server: Copilot would manage and load its own model copy.

## `agy`

`agy` uses Gemini-format requests. When native llama.cpp endpoints do not provide the required Gemini API, use a local loopback proxy that translates Gemini requests to llama.cpp's Chat Completions endpoint:

```text
agy Gemini API
  -> http://127.0.0.1:<proxy-port>
  -> http://127.0.0.1:9931/v1/chat/completions
```

The proxy should:

- Bind only to loopback
- Translate Gemini system instructions, parts, tools, tool results, model names, and streaming events
- Map the `agy` requested model to the active llama.cpp alias
- Preserve `agy` session and workspace behavior
- Never replace a missing local model or failed local inference with cloud fallback

The wrapper should generate or update only session-specific Gemini settings, scope `GEMINI_API_KEY` and `GOOGLE_GEMINI_BASE_URL` to the child process, and stop the proxy only if it started the proxy itself.

## Reference Documentation

Consult these source pages for the exact installed release; accessed 2026-12-10.

- llama.cpp: [server API and command-line options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- Llama App: [using llama.cpp as a coding-agent backend](https://llama.app/docs/agents)
- Claude Code: [LLM gateway protocol and `ANTHROPIC_BASE_URL`](https://code.claude.com/docs/en/llm-gateway-protocol)
- Codex CLI: [one-off configuration overrides](https://learn.chatgpt.com/docs/config-file/config-advanced) and [custom model-provider settings](https://learn.chatgpt.com/docs/config-file/config-reference)
- GitHub Copilot CLI: [configuration directory and `providers.json`](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference)
- Antigravity: [CLI authentication and endpoint setup](https://antigravity.google/docs/cli/install)

## Process and Session Behavior

- Start a server explicitly or reuse an existing server only when the agent configuration is compatible
- Track process ownership
- Clean up only processes started by the launcher
- Leave the user's normal Claude, Codex, Copilot, and `agy` configuration unchanged
- Preserve loopback-only endpoints
- Propagate agent and server failures

## Testing Checklist

For each agent:

1. Start `llama serve` with an explicit model, alias, port, and context size.
2. Confirm `/v1/models` exposes the selected alias.
3. Test the required protocol endpoint.
4. Test streaming.
5. Test a tool call and tool-result round trip.
6. Test multi-turn context behavior.
7. Confirm no other server or cloud endpoint is substituted for local inference.
