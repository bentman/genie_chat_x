# Codex CLI — Local llama.cpp Integration

Codex handles agent orchestration, filesystem access, shell execution, sandboxing, approvals, and tool execution. The genie gateway accepts Codex Responses API requests (`backend/agent_launch/format_responses.py`) and translates them to the model server's `/v1/chat/completions` (`llama serve` on x64, `geniex serve` on ARM64).

## Reference Usage

The launcher starts the local model server:

```powershell
llama serve -m $ModelPath `
  --host 127.0.0.1 `
  --port <free-port> `
  -t <threads> `
  --alias <model id>
```

On x64, `llama serve` fits context and GPU layers to free memory automatically unless `--context` is passed; reasoning, Flash Attention, and KV-cache flags are added from the model's GenieChatX profile.

It launches Codex with per-session configuration overrides pointing at
the gateway, and puts the gateway's session key in `GENIE_SESSION_KEY`:

```powershell
codex `
  --model genie-local `
  --no-daemon `
  -c 'model_provider="genie"' `
  -c 'model_providers.genie.name="genie-launch"' `
  -c 'model_providers.genie.base_url="http://127.0.0.1:<gateway-port>/v1"' `
  -c 'model_providers.genie.wire_api="responses"' `
  -c 'model_providers.genie.env_key="GENIE_SESSION_KEY"' `
  -c 'model_providers.genie.requires_openai_auth=false' `
  -c 'model_providers.genie.supports_websockets=false' `
  -c 'model_providers.genie.stream_idle_timeout_ms=3600000' `
  -c 'model_context_window=32768' `
  -c 'model_auto_compact_token_limit=24576' `
  -c 'features.apps=false' `
  -c 'features.plugins=false'
```

The context and compaction limits above are examples. Actual values
come from the selected model and available hardware; compaction is set
to three quarters of the context. `features.plugins=false` is added
only below 100,000 tokens of context. User MCP servers whose program
no longer exists are turned off with `mcp_servers.<name>.enabled=false`.

## Notes

- Codex sees the model as `genie-local`; the model server's alias is the installed model id.
- Codex has deprecated `-c`; genie still uses it for settings that have no flag of their own. Its web search tool runs on OpenAI's servers, so the gateway drops it.
- `--no-daemon` is added when the installed Codex offers it: the shared background server cannot take `-c` settings or the session key, and Codex warns if it has to skip it on its own.
- Per-invocation `-c` overrides leave the user's normal Codex configuration unchanged.
- Local inference does not necessarily eliminate all external connections from MCP servers, plugins, or web-search tools.

## Research References

- Official llama.cpp agent integration:
  https://llama.app/docs/agents

- Official Codex configuration reference:
  https://learn.chatgpt.com/docs/config-file/config-reference

- Codex agent architecture:
  https://openai.com/index/unrolling-the-codex-agent-loop/

- llama.cpp server API:
  https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md

- Known Codex Responses API compatibility issue:
  https://github.com/ggml-org/llama.cpp/issues/30859

- Existing compatibility adapter for reference, if needed:
  https://github.com/hoho/codex-llama.cpp-bridge
