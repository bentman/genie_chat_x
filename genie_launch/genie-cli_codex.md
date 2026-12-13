# Codex CLI — Local llama.cpp Integration

## Objective

Extend `genie_chat_x` to launch the native OpenAI Codex CLI using a
local model hosted by `llama serve` or `llama-server`, similar to
Ollama's agent-launch functionality.

Codex remains responsible for agent orchestration, filesystem access,
shell execution, sandboxing, approvals, and tool execution.
The genie gateway accepts Codex's Responses API requests and translates
them to the model server's Chat Completions endpoint
(`/v1/chat/completions`), where llama.cpp provides model inference.

## Reference Usage

The launcher starts the local model server:

```powershell
llama serve -m $ModelPath `
  --host 127.0.0.1 `
  --port <free-port> `
  -c 32768 `
  -ngl <gpu-layers> `
  -t <threads> `
  --alias <model id>
```

Reasoning, Flash Attention, and KV-cache flags are added from the
model's GenieChatX profile.

It launches Codex with per-session configuration overrides pointing at
the gateway, and puts the gateway's session key in `GENIE_SESSION_KEY`:

```powershell
codex `
  -c 'model="genie-local"' `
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
  -c 'web_search="disabled"' `
  -c 'features.apps=false' `
  -c 'features.plugins=false'
```

The context and compaction limits above are examples. Actual values
come from the selected model and available hardware; compaction is set
to three quarters of the context. `features.plugins=false` is added
only below 100,000 tokens of context. User MCP servers whose program
no longer exists are turned off with `mcp_servers.<name>.enabled=false`.

## Implementation Requirements

- Integrate with existing model discovery, hardware estimation,
  backend selection, and server management in `genie_chat_x`.
- The gateway presents the model as `genie-local`; the model server's
  alias is the installed model id.
- Readiness is `/health` on the model server returning 200.
- Codex uses the OpenAI Responses API with the gateway; the gateway uses
  Chat Completions with the model server.
- Use per-invocation Codex configuration overrides rather than
  modifying the user's existing Codex configuration.
- Match Codex context and compaction limits to server capacity.
- Preserve Codex's normal sandbox and approval behavior.
- Support additional user-supplied Codex CLI arguments.
- Preserve existing cloud-based Codex usage.
- Never silently fall back to cloud inference.
- Propagate Codex's exit code and clean up only owned processes.

## Compatibility Considerations

Native Responses API support does not guarantee complete Codex
compatibility. Codex may send custom tools, namespace tools,
additional_tools items, and other protocol extensions.

genie-launch uses a Responses API compatibility adapter: the genie
gateway (`backend/agent_launch/format_responses.py`).

Local inference does not necessarily eliminate all external
connections from Codex, MCP servers, plugins, or web-search tools.

## Acceptance Criteria

- Interactive and noninteractive (`codex exec`) operation.
- Streaming responses.
- Multi-turn conversations and context compaction.
- Successful file reading, editing, and shell tool execution.
- Correct tool-call and tool-result round trips.
- Verified local inference without cloud fallback.
- Normal Codex configuration remains unchanged.
- Proper process ownership and cleanup.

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

## Validation Status

Direct integration is officially documented by llama.app.
End-to-end compatibility must still be validated against the installed
Codex and llama.cpp versions and the selected local model.
