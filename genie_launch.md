# genie-launch (wrapper)

Run local coding agents with a model hosted by llama.cpp's `llama serve` command. `genie-launch` is the wrapper's name; `genie` is its shorter alias.

This is a conceptual design document for a tool, not an implementation plan. It describes the intended experience, possible approaches, and the connection needed for each of the four requested agents. Command examples illustrate the design; they are not implemented commands or a claim of tested compatibility.

## Goal and Relationship to GenieChatX

GenieChatX provides a local chat and research application. genie-launch provides a different function: preparing a local model server and connecting an existing coding agent to it. The coding agent retains its own tools, workspace, permissions, and session behavior.

The tool should build on GenieChatX's accomplishments in hardware detection, model discovery, memory-fit estimates, model-family presets, and granular model settings. A user who has already selected and tuned a model in GenieChatX should be able to carry that useful configuration into a coding-agent session without reconstructing the server command and provider configuration by hand.

The intended app-to-agent experience is to capture the selected model and applicable settings, close GenieChatX through a coordinated handoff, make sure the model is serving under the launcher's control, and launch the chosen CLI agent. On agent exit, the wrapper cleans up its server and session configuration before closing.

## Wrapper Concept

The tool should offer an `ollama launch <agent>`-like experience for all four requested agents:

```text
genie claude <model>
genie codex <model>
genie copilot <model>
genie agy <model>
```

`genie-launch` accepts the same command shape as `genie`. The final options and how a short command obtains the model and settings remain design choices.

### Operational References: Ollama and Unsloth

Ollama illustrates a short command that delegates setup to the launcher:

```powershell
ollama launch claude
```

- [Ollama: Claude Code](https://docs.ollama.com/integrations/claude-code)
- [Ollama: Codex](https://docs.ollama.com/integrations/codex)
- [Ollama: Copilot CLI](https://docs.ollama.com/integrations/copilot-cli)

Unsloth illustrates an app-generated command containing the selected model and explicit settings. The supplied Windows example is:

```powershell
$env:UNSLOTH_STUDIO_URL="http://localhost:8888"; unsloth start claude --model unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --reasoning-effort medium
```

Its documented workflow also distinguishes an existing server from a temporary server that stops when the agent exits. See [Unsloth Start](https://unsloth.ai/docs/integrations/unsloth-start).

These are possible designs to learn from, not dependencies to adopt. genie-launch could offer both a short command and an explicit generated command. Unsloth's environment variable and option names belong to Unsloth; they do not define the genie-launch interface. There is no equivalent `ollama launch agy` example in the references above, but `agy` remains one of the four requested integrations.

### Possible Approaches

| Approach | Concept | Main question |
|---|---|---|
| Standalone wrapper | `genie` resolves the model and settings, manages serving, configures the agent, and handles cleanup. It can operate without a running GenieChatX app. | How does it obtain the desired configuration with little user input? |
| GenieChatX app helper | A small helper makes the selected model, effective settings, and coordinated app shutdown available to the launcher. | What is the minimum helper needed for a reliable handoff? |
| Command generated within the app | An agent button copies a short command, as in the Ollama example, or an explicit model/settings command, as in Unsloth. The user runs it in their project terminal. | Should the command carry settings directly or refer to launch information prepared by the app? |

These approaches can be combined. An app-generated command can invoke the wrapper, and an app helper can supply configuration and coordinate shutdown. A helper could instead live beside the wrapper and read reusable information without changing GenieChatX. The document does not select one arrangement or exclude an in-app helper.

### Command Shapes | Similar To

```powershell
genie-launch <agent> <model> [options]
genie <agent> <model> [options]

# Short app-assisted form: model/settings supplied by the chosen integration
genie claude

# Explicit forms: model/settings carried in the command
genie codex C:\models\model.gguf --ctx-size 32768
genie copilot hf:<owner>/<repo>:<quant> --port 9931
genie agy C:\models\model.gguf --proxy-port 4000
```

These are alternative command examples, not a finalized parser or option specification. Context `32768`, server port `9931`, and proxy port `4000` are illustrative values, not inherited GenieChatX defaults. How to obtain missing Hugging Face models is still open; this concept does not impose a cached-model-only restriction.

## Handoff and Shared Server Lifecycle

The normal app-assisted flow should be:

1. Select the coding agent and capture the chosen model and applicable granular settings before GenieChatX closes.
2. Coordinate a graceful GenieChatX shutdown without silently losing active chat work, pending saves, or downloads.
3. Start or restart the required `llama serve` process and confirm the intended model is ready.
4. Apply the chosen agent's session configuration and launch it in the user's project terminal.
5. When the agent exits, clean up the wrapper's server, any proxy, and temporary configuration before the wrapper closes.

**Automatic handoff remains the intended capability.** Manual Quit is a possible fallback, not a replacement target or a selected first-version design. Whether handoff is requested through an app button, a generated command, or a command option remains open; no `--handoff` interface is fixed here.

GenieChatX does not need to be started merely to use the standalone-wrapper approach. When it is running, its model server may stop as part of app shutdown; the wrapper must make sure serving is running again before launching the agent. A server started by the wrapper then has a clear owner for exit cleanup.

### Existing Capability and the Handoff Gap

The current GenieChatX shutdown endpoint acknowledges the request before completing runtime cleanup, stops download jobs, and relies on the frontend's Quit action to attempt window closure. That is useful existing behavior, but it does not by itself establish that active work is saved, the window has closed, or the model server has finished stopping.

The design therefore needs a way to coordinate those events. A small app helper is one possible solution. This gap is a reason to investigate the helper, not to remove automatic handoff from the concept. Editing this document does not authorize changes to the core application.

### Ownership and Cleanup

The wrapper should remain present for the coding-agent session. Agent process exit, including `/exit` where supported, ends the session; the wrapper should not need to interpret the agent's typed commands. An agent handling Ctrl+C without exiting is still an active session.

The wrapper cleans up the server and proxy processes it created and its temporary agent configuration. A compatible server that was already running may be reused, but remains owned by its original owner and should be left running. Coordinating GenieChatX to stop its own server is different from the wrapper terminating an unrelated server.

Startup failures, agent launch failures, and interruptions also need cleanup and a clear error result. Normal agent exit should preserve its exit result. Exact process tracking, timeouts, cancellation handling, and exit-code rules belong in the later implementation plan. Cleanup must not delete models, conversations, user settings, or agent session history; abrupt process termination or power loss can prevent cleanup.

## Scope

- Requested agents: `claude`, `codex`, `copilot`, and `agy`; all four remain in scope.
- Platform: Windows; model server: llama.cpp `llama serve`.
- Models: local GGUF files and Hugging Face model references/cache.
- Local inference and any translating proxy use loopback; no cloud inference fallback is intended.
- Reuse GenieChatX's hardware, model, and granular-settings capabilities where applicable.
- App helper, standalone wrapper, and app-generated command are design options, not separate products.
- Current edits are limited to this document. Do not modify `GenieChatX.cmd`, `backend`, or `frontend`, or implement the wrapper/helper during this work.

Local inference does not imply that the agent's own web tools or other network features are disabled.

### Model Settings and User Data

The conceptual benefit is to use existing model configuration rather than make the user enter everything twice. Useful settings include context size, GPU offload, Flash Attention, KV-cache types, sampling, output limits, and thinking controls.

Some settings configure the server; others are applied to individual requests by the client. Reusing a model server alone does not reproduce all of GenieChatX's chat settings. The agent-specific connection must account for that difference and make unsupported settings clear. GenieChatX's chat system prompt should not automatically replace the coding agent's instructions.

How settings are passed, how explicit command options interact with selected app settings, and whether launch information is held in arguments or a temporary file remain design questions. No mandatory manual profile-import step or new permanent settings store is selected here.

The wrapper should reuse existing models and read existing GenieChatX configuration without rewriting conversations, model registrations, or normal settings. Temporary launch information and provider configuration need a session lifetime. Any new persistent files or changes inside the user's GenieChatX folders should be identified when an approach is chosen, not assumed in this concept. GenieChatX's GenieX/NPU support does not automatically establish equivalent support through `llama serve`.

## Server Options and Verification

Use `llama serve`, with options checked against the installed build:

```powershell
llama serve --help
```

An illustrative local-model server command is:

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

A Hugging Face reference can use `-hf "<owner>/<repository>:<quantization>"` instead of the local `-m` reference. Hardware and model settings should shape the actual command; this example does not prescribe universal defaults.

Readiness involves the model server's health and advertised models, for example `/health` and `/v1/models`. The requested model, effective context, protocol, streaming, and tool use must suit the chosen agent. An advertised alias alone does not prove all of those capabilities.

## Provider Dispatch

Each agent needs its own connection details. These are technical reference approaches for the four requested integrations, to be checked against the installed releases and selected model.

| Agent | Proposed route | Agent-specific configuration |
|---|---|---|
| `claude` | Anthropic Messages at `/v1/messages` | Claude session environment or temporary settings file |
| `codex` | OpenAI Responses at `/v1/responses` | Per-invocation model-provider configuration |
| `copilot` | OpenAI-compatible provider, such as `/v1/chat/completions` | Copilot external-provider configuration for the session |
| `agy` | Gemini-format API through a local translating proxy where needed | Session endpoint settings and proxy/model mapping |

The tool should prepare these connections while preserving the user's usual agent provider configuration. The details below describe the hooks, not a completed implementation or proof of end-to-end compatibility.

## Claude Code

Connect Claude Code to llama.cpp's Anthropic Messages endpoint through session settings such as:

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

An illustrative launch using a temporary session settings file is:

```powershell
claude --settings "C:\path\to\session\claude.settings.json" --model local
```

`ANTHROPIC_BASE_URL` is the server root; Claude adds `/v1/messages`. The intended connection is direct through the Anthropic-compatible endpoint, without a translation proxy. The wrapper would supply the session settings and remove its temporary configuration afterward.

## Codex CLI

Connect Codex through a named llama.cpp provider using Responses:

```toml
[model_providers.llamacpp]
name = "llama.cpp"
base_url = "http://127.0.0.1:9931/v1"
wire_api = "responses"
requires_openai_auth = false
supports_websockets = false
```

The same configuration can be supplied for one invocation rather than made the user's default:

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

The actual context setting must match the server's usable context. The concept is a session-specific provider and model selection, not a permanent rewrite of the user's Codex configuration.

## Copilot CLI

Connect Copilot through the external-provider mechanism supported by its installed release, using the server URL and model alias:

```text
Base URL: http://127.0.0.1:9931/v1
Model ID: local
```

A possible hook is a temporary provider file selected through `COPILOT_PROVIDERS_CONFIG`, where supported. The provider schema and whether the selected release uses Chat Completions or Responses need verification; the concept retains this integration rather than assuming one universal schema.

The provider should connect to the wrapper's model server. A managed local-model mode that loads a separate model copy is a different lifecycle, not automatically equivalent to reusing the wrapper's server. The tool would supply temporary provider settings for the session and clean them up afterward.

## `agy`

The proposed integration uses Gemini-format requests. Where the installed CLI accepts a custom Gemini endpoint and llama.cpp does not expose the required API directly, a local translating proxy can connect the two:

```text
agy Gemini API
  -> http://127.0.0.1:<proxy-port>
  -> http://127.0.0.1:9931/v1/chat/completions
```

The proxy concept includes system instructions, message parts, tool definitions/results, streaming, and mapping the requested model to the served alias. It preserves `agy`'s workspace and session behavior rather than substituting a generic chat client.

Session settings such as `GEMINI_API_KEY` and `GOOGLE_GEMINI_BASE_URL` are candidate connection hooks to verify against the installed `agy` CLI. The proxy remains local, has no cloud inference fallback, and is cleaned up when owned by the wrapper. The exact endpoint support and translation requirements remain part of validating this fourth integration.

## Design Questions Still Open

- Which combination of app helper, standalone wrapper, and generated command best carries the selected model/settings with minimal user overhead?
- What small coordination mechanism would let GenieChatX finish active work, close, and release serving resources before the wrapper starts its server?
- How should commands, temporary launch information, model acquisition, and any persistent files fit the existing repository and user folders?
- Which version-specific agent hooks and model features need adaptation for all four integrations, especially the `agy` translation route?

These questions should inform the later implementation plan. They do not remove agents, automatic handoff, configuration reuse, or app-generated commands from the conceptual scope.

## Reference Documentation

Source pages for checking the technical connection details; versions and compatibility still need validation.

- llama.cpp: [server API and command-line options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
- Llama App: [using llama.cpp as a coding-agent backend](https://llama.app/docs/agents)
- Ollama: [Claude Code launch](https://docs.ollama.com/integrations/claude-code), [Codex launch](https://docs.ollama.com/integrations/codex), and [Copilot CLI launch](https://docs.ollama.com/integrations/copilot-cli)
- Unsloth: [coding agents and Unsloth Start](https://unsloth.ai/docs/integrations/unsloth-start)
- Claude Code: [LLM gateway protocol and `ANTHROPIC_BASE_URL`](https://code.claude.com/docs/en/llm-gateway-protocol)
- Codex CLI: [one-off configuration overrides](https://learn.chatgpt.com/docs/config-file/config-advanced) and [custom model-provider settings](https://learn.chatgpt.com/docs/config-file/config-reference)
- GitHub Copilot CLI: [configuration directory and `providers.json`](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference)
- Antigravity: [CLI authentication and endpoint setup](https://antigravity.google/docs/cli/install)
