# Claude Code with a local llama.cpp server

## Concept
Claude Code treats any `ANTHROPIC_BASE_URL` as an Anthropic endpoint and sends
it the same requests it sends to api.anthropic.com. In genie-launch,
`ANTHROPIC_BASE_URL` points at the genie gateway on loopback, not at llama.cpp.
The gateway accepts Anthropic Messages at `/v1/messages` and translates each
request to the model server's `/v1/chat/completions` (`llama serve` on x64,
`geniex serve` on ARM64).

## Server requirements
- GGUF model with tool calling. The launcher starts `llama serve` with
  loopback `--host`, a free `--port`, and `--alias <model id>` (adding `-c <context>`
  only when `--context` is passed); it does not pass `--jinja`. Claude Code sees
  the model as `genie-local`.
- Streaming must deliver the full SSE event sequence; Claude Code aborts
  streams that go idle. The gateway sends `ping` events every 5 seconds while
  the model works.
- `/v1/messages/count_tokens` is answered by the gateway with an estimate.

## Per-session configuration
Launch with `claude --settings <path-to-json> --model genie-local`. Values in
the settings file's `env` block replace same-named variables inherited from the
shell, for that session only; the shell and `~/.claude/settings.json` are
unchanged. Pass a file path rather than inline JSON. The launcher also removes
inherited `ANTHROPIC_*` and `CLAUDE_CODE_USE_*` variables from the agent's
environment.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:<gateway-port>",
    "ANTHROPIC_AUTH_TOKEN": "<session key>",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "genie-local",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "genie-local",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "genie-local",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "8192",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "API_TIMEOUT_MS": "3600000"
  }
}
```

- `ANTHROPIC_BASE_URL`: no `/v1`; Claude Code appends the path.
- `ANTHROPIC_AUTH_TOKEN`: the per-session gateway key; sent as
  `Authorization: Bearer`. The gateway rejects requests without it.
- `ANTHROPIC_API_KEY: ""`: blanks a key inherited from the shell. Without it,
  an inherited key is also sent as `x-api-key`.
- `ANTHROPIC_DEFAULT_*_MODEL`: every alias, subagent, and background task
  resolves to the local model.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS`: equals the server `-c` context size.
  Unrecognized model IDs are otherwise assumed to have a 1M window, so
  auto-compaction never triggers before the server rejects the request.
- `CLAUDE_CODE_MAX_OUTPUT_TOKENS`: a quarter of the context, at most 32,000.
- `CLAUDE_CODE_FILE_READ_MAX_OUTPUT_TOKENS`: the context / 16 (at least 2,048),
  set while that is below Claude Code's own 25,000 (contexts under 400,000).
- `CLAUDE_CODE_ATTRIBUTION_HEADER=0`: removes the `x-anthropic-billing-header`
  block from the start of the system prompt, keeping the prefix stable for
  llama.cpp's prefix KV cache.
- `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`: omits pre-release beta headers
  and paired request fields (e.g. `context_management`) that a non-Anthropic
  server may reject.
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`: limits traffic outside the
  local endpoint.
- `API_TIMEOUT_MS=3600000`: allows slow local replies.

## Runtime behavior
- Unknown model IDs receive `thinking: {"type": "adaptive"}` and effort
  fields; when the server rejects them, Claude Code retries with alternatives
  automatically.
- Gateway model discovery lists only IDs containing `claude`; the local model
  is selected with `--model`.
- Fast-mode availability and the WebFetch domain safety check call
  api.anthropic.com directly; offline, those fail while local inference works.

## Verification
- `genie claude -- -p "/context"` reports `<used> / <context>`; `/ 1m` means
  the context override did not apply.
- POST to `/v1/messages` with a tool definition returns a `tool_use` block.
- With `GENIE_LAUNCH_LOG=<file>`, each logged reply's usage shows cached
  prompt tokens; zero cached tokens on every turn indicates a changing prompt
  prefix.
