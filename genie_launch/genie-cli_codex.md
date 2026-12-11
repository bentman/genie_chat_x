# Codex CLI — Local llama.cpp Integration

## Objective

Extend `genie_chat_x` to launch the native OpenAI Codex CLI using a
local model hosted by `llama serve` or `llama-server`, similar to
Ollama's agent-launch functionality.

Codex remains responsible for agent orchestration, filesystem access,
shell execution, sandboxing, approvals, and tool execution.
llama.cpp provides model inference through its native Responses API.

## Reference Usage

Start the local model server:

```powershell
llama serve -m $ModelPath `
  --alias local `
  --host 127.0.0.1 `
  --port 9931 `
  --ctx-size 32768 `
  --parallel 1 `
  --jinja
```

Launch Codex using per-session configuration overrides:

```powershell
codex --model local `
  -c 'model_provider="llamacpp"' `
  -c 'model_providers.llamacpp.name="llama.cpp"' `
  -c 'model_providers.llamacpp.base_url="http://127.0.0.1:9931/v1"' `
  -c 'model_providers.llamacpp.wire_api="responses"' `
  -c 'model_providers.llamacpp.requires_openai_auth=false' `
  -c 'model_providers.llamacpp.supports_websockets=false' `
  -c 'model_context_window=32768' `
  -c 'model_auto_compact_token_limit=24576'
```

The context and compaction limits above are examples. Derive actual
values from the selected model and available hardware.

## Implementation Requirements

- Integrate with existing model discovery, hardware estimation,
  backend selection, and server management in `genie_chat_x`.
- Resolve the actual advertised model ID through `/v1/models`.
- Verify readiness through `/health` and `POST /v1/responses`.
- Use the OpenAI Responses API, not Chat Completions.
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

Prefer direct integration. If the installed versions prove
incompatible, evaluate supported feature overrides or a minimal
Responses API compatibility adapter.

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