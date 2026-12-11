# Claude Code with a local llama.cpp server

## Concept
llama.cpp's server (`llama-server` / `llama serve`) implements the Anthropic
Messages API at `/v1/messages`. Claude Code treats any `ANTHROPIC_BASE_URL` as
an Anthropic endpoint and sends it the same requests it sends to
api.anthropic.com. No proxy or translation layer is involved.

## Server requirements
- GGUF model with tool calling; start with `--jinja`, a fixed `--alias`
  (e.g. `local`), loopback `--host`, explicit `--port`, explicit `--ctx-size`.
- Streaming must deliver the full SSE event sequence; Claude Code aborts
  streams that go idle.
- `/v1/messages/count_tokens` is optional; without it, context usage is a
  character-based estimate.

## Per-session configuration
Launch with `claude --settings <path-to-json> --model local`. Values in the
settings file's `env` block replace same-named variables inherited from the
shell, for that session only; the shell and `~/.claude/settings.json` are
unchanged. Pass a file path rather than inline JSON.

```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "http://127.0.0.1:9931",
    "ANTHROPIC_AUTH_TOKEN": "local",
    "ANTHROPIC_API_KEY": "",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "local",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "local",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "local",
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "32768",
    "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
    "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1"
  }
}
```

- `ANTHROPIC_BASE_URL`: no `/v1`; Claude Code appends the path.
- `ANTHROPIC_AUTH_TOKEN`: any non-empty value; sent as `Authorization: Bearer`.
- `ANTHROPIC_API_KEY: ""`: blanks a key inherited from the shell. Without it,
  an inherited key is also sent as `x-api-key`.
- `ANTHROPIC_DEFAULT_*_MODEL`: every alias, subagent, and background task
  resolves to the local model.
- `CLAUDE_CODE_MAX_CONTEXT_TOKENS`: equals the server `--ctx-size`. Unrecognized
  model IDs are otherwise assumed to have a 1M window, so auto-compaction
  never triggers before the server rejects the request.
- `CLAUDE_CODE_ATTRIBUTION_HEADER=0`: removes the `x-anthropic-billing-header`
  block from the start of the system prompt, keeping the prefix stable for
  llama.cpp's prefix KV cache.
- `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1`: omits pre-release beta headers
  and paired request fields (e.g. `context_management`) that a non-Anthropic
  server may reject.
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`: limits traffic outside the
  local endpoint.

## Runtime behavior
- Unknown model IDs receive `thinking: {"type": "adaptive"}` and effort
  fields; when the server rejects them, Claude Code retries with alternatives
  automatically.
- Gateway model discovery lists only IDs containing `claude`; the local model
  is selected with `--model`.
- Fast-mode availability and the WebFetch domain safety check call
  api.anthropic.com directly; offline, those fail while local inference works.

## Verification
- `claude -p "/context" --settings <path> --model local` reports
  `<used> / <ctx-size>`; `/ 1m` means the context override did not apply.
- POST to `/v1/messages` with a tool definition returns a `tool_use` block.
- llama.cpp logs show prompt-cache reuse between turns; "forcing full prompt
  re-processing" on every turn indicates a changing prompt prefix.