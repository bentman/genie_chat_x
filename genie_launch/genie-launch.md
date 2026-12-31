# genie-launch

Runs a terminal coding agent on a local GenieChatX model. Supported agents: Claude Code (`claude`), Codex CLI (`codex`), Copilot CLI (`copilot`), and Antigravity CLI (`agy`).

## Usage

```powershell
.\genie.cmd claude                                   # model last chosen in GenieChatX
.\genie.cmd codex --model unsloth/Qwen3.5-4B-GGUF:Q4_0
.\genie.cmd copilot -- -p "explain this project"     # everything after -- goes to the agent
.\genie.cmd --list                                   # installed models and agents
.\genie.cmd --install                                # add `genie` to the user PATH (--uninstall removes it)
```

| Option | Effect |
|---|---|
| `--model <name>` | Installed model: full id, id without quant, or an unambiguous part of it |
| `--context <tokens>` | Context size, 24,576 to 1,048,576, capped at the model's maximum (default: the app's saved size, or what fits) |
| `--think` / `--no-think` | Model thinking on or off (default: the model profile) |
| `--mcp` | Also load the user's MCP servers (left out by default) |

Model choice when `--model` is omitted: the model last selected in GenieChatX, else the only usable model, else a numbered prompt.

The app's **Coding agents** window shows the same command for each agent, ready to copy. It uses `genie` when installed on PATH, otherwise the full path to `genie.cmd`.

## How a session runs

1. Resolve the model from GenieChatX's installed models. Qualcomm AI Hub models (4,096 tokens) are refused.
2. If GenieChatX is running, close it to free memory (see [App handoff](#app-handoff)).
3. Start a private model server on a free loopback port: `geniex serve` on ARM64, `llama serve` on x64. A Windows job object ends it if the launcher exits.
4. Start the gateway on another loopback port with a per-session key.
5. Write the agent's session configuration to a temporary folder and start the agent in the current terminal.
6. When the agent exits, stop the gateway and model server and delete the temporary folder. The agent's exit code is returned.

```
agent -> gateway (127.0.0.1, session key) -> geniex serve / llama serve /v1/chat/completions
```

The model server is never shared with GenieChatX and is never left running.

## Gateway

One gateway serves all agents. Each API format has its own translator to and from Chat Completions.

| Agent | API format | Routes |
|---|---|---|
| claude | Anthropic Messages | `/v1/messages`, `/v1/messages/count_tokens` |
| codex | OpenAI Responses | `/v1/responses` |
| copilot | OpenAI Chat Completions | `/v1/chat/completions` |
| agy | Gemini | `/v1beta/models/<m>:generateContent`, `:streamGenerateContent`, `:countTokens` |

- Model listings (`/v1/models`, `/v1beta/models`) report one model, `genie-local`, with the session's context size.
- Access: `Host` must be `127.0.0.1` or `localhost` on the gateway port, no `Origin` header, and the session key in `Authorization`, `x-api-key`, `x-goog-api-key`, or `?key=`.
- Streaming, tool calls, images (vision models), and token counting are translated per format.
- A request that cannot fit the context is answered with the format's own context-overflow error, so the agent can compact.

## Agent configuration

Each agent uses its own per-session mechanism. Saved agent settings are not edited.

| Agent | Mechanism | Notes |
|---|---|---|
| claude | `--settings <file>` with `ANTHROPIC_BASE_URL`, `ANTHROPIC_AUTH_TOKEN`, context and output limits | Inherited `ANTHROPIC_*` and `CLAUDE_CODE_USE_*` variables are dropped; nonessential traffic is off |
| codex | `-c` overrides for a `genie` model provider (`wire_api = "responses"`) | Account connectors off; web search dropped by the gateway; auto-compact at 75% of context; with `--mcp`, servers whose program is missing are disabled |
| copilot | `COPILOT_PROVIDERS_CONFIG` provider file, `COPILOT_OFFLINE=true` | No GitHub sign-in, indexing, telemetry, or cloud models |
| agy | `--settings <file>` registering a custom Gemini model; `GOOGLE_GEMINI_BASE_URL`, `GEMINI_API_KEY` | Model label shows the real model name; compaction uses the session context |

MCP servers are left out unless `--mcp` is given: `--strict-mcp-config` for claude, `mcp_servers.<name>.enabled=false` for codex, `--disable-mcp-server` for copilot (names from the agent's own `mcp list --json`). Servers added by Codex plugins follow the plugin setting. agy has no per-session option, so its servers still load.

Agents typed without `genie` use their usual cloud models.

## Context and limits

- The model loads with the settings saved in GenieChatX, through the app's own launch code: context length (per model, or under Hardware & setup), GPU layers, KV cache, drafter, MoE, reasoning, extra options. `--context` and `--think` override them for the session.
- A saved context below 32,768 tokens is raised to 32,768 for the session. With none saved, the app's automatic size is used.
- NVIDIA, when 32,768 tokens do not fit on the GPU: the KV cache steps down from its saved type (`f16` -> `q8_0` -> `q5_0` -> `q4_0`), then moves to system RAM (`--no-kv-offload`, unless the model is set to graphics card memory), then part of the model does. `llama fit-params` finds the step before loading, so the model normally loads once. A set context of 32,768 or more, set GPU layers, memory-related extra options, and mixture-of-experts models load exactly as in the app.
- ARM64 (`geniex serve`): the app's context sizing and its extra GenieX options apply; there are no KV cache steps.
- Below 32,768 tokens, the user is warned.
- Below 24,576 tokens the launcher stops, whether the model is that short or free memory is.
- Reply size: a quarter of the context, at most 32,000 tokens.
- Below 100,000 tokens: Claude's per-file read size is reduced and Codex plugins are off.
- Tool descriptions are shortened only when tools exceed 35% of the context.

## Hints to the model

Added to the prompt, the same for every agent. Hints add information only; no tool is removed and no reply is stopped.

- PowerShell equivalents for common Linux commands, when the agent runs commands but has no Bash tool.
- A note on a tool result identical to an earlier call's result.

## App handoff

A running GenieChatX is closed before the model server starts, so two models do not compete for memory.

1. The launcher asks each open app window whether it is safe to close (`/api/launch/handoff`).
2. The app stays open, and the launcher stops with a message, when a window is writing a reply, has an unsent message or attachment, or has a message or model settings open for editing, or when a model is downloading.
3. Otherwise the windows close and the app shuts down the normal way. Chats are already saved.
4. An app running with no open window is stopped only after a `[Y/n]` prompt.

The app remembers the model selected in its chat (`launch_selection.json` in the app data folder); `genie` uses it as the default.

## Files

| Path | Role |
|---|---|
| `genie.cmd`, `backend/genie.py` | Entry points |
| `backend/agent_launch/cli.py` | Arguments, model choice, session lifecycle |
| `backend/agent_launch/agents.py` | Launch recipe per agent |
| `backend/agent_launch/serving.py` | Context choice, model server process |
| `backend/agent_launch/gateway.py` | HTTP server, access checks, routing |
| `backend/agent_launch/engine.py` | Upstream requests, streaming, cancellation |
| `backend/agent_launch/common.py` | Shared request and reply shape |
| `backend/agent_launch/format_*.py` | One translator per API format |
| `backend/agent_launch/coaching.py` | Hints added to the model's prompt |
| `backend/agent_launch/app_handoff.py` | Closes a running GenieChatX |
| `backend/agent_launch/install.py` | `--install` and `--uninstall` (user PATH) |
| `backend/app/api/launch.py`, `frontend/launch_ui.js` | **Coding agents** window in the app |
| `backend/tests/test_agent_launch.py` | Tests |
| `genie_launch/genie-cli_*.md` | Per-agent connection notes |

## Diagnostics

- `GENIE_LAUNCH_LOG=<file>` turns on the gateway log: request outcomes only, no prompts or replies.
- Session folders are `%TEMP%\genie-launch-*`. A folder left by a launcher that was closed abruptly is removed by the next launch.

## References

- llama.cpp: [server API and command-line options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- Claude Code: [LLM gateway protocol and `ANTHROPIC_BASE_URL`](https://code.claude.com/docs/en/llm-gateway-protocol)
- Codex CLI: [configuration overrides](https://learn.chatgpt.com/docs/config-file/config-advanced), [model-provider settings](https://learn.chatgpt.com/docs/config-file/config-reference)
- GitHub Copilot CLI: [configuration directory and providers](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference)
- Antigravity: [CLI install and endpoint setup](https://antigravity.google/docs/cli/install)
