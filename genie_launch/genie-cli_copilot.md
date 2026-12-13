# Copilot CLI with a local llama.cpp server

## Concept

Copilot CLI can use a local model through its BYOK providers configuration. In genie-launch, Copilot connects to the genie gateway on loopback, which accepts OpenAI Chat Completions and forwards to the model server's `/v1/chat/completions` (`llama serve` on x64, `geniex serve` on ARM64). The CLI keeps its own workspace tools and session behavior; llama.cpp handles local inference.

## Configure and run

The launcher starts a GGUF model on loopback, then writes a session-only provider file and points `COPILOT_PROVIDERS_CONFIG` at it. `~/.copilot/providers.json` is not edited.

```powershell
llama serve -m "C:\models\coder.gguf" --host 127.0.0.1 --port <free-port> -c 32768 -ngl <gpu-layers> -t <threads> --alias <model id>
```

Session provider file (`copilot.providers.json` in the session's temporary folder):

```json
{
  "providers": [
    {
      "name": "genie",
      "type": "openai",
      "baseUrl": "http://127.0.0.1:<gateway-port>/v1",
      "bearerToken": "<session key>"
    }
  ],
  "models": [
    {
      "id": "genie-local",
      "provider": "genie",
      "maxPromptTokens": 24576,
      "maxOutputTokens": 8192,
      "capabilities": {
        "supports": {
          "toolCalls": true
        }
      }
    }
  ]
}
```

Copilot CLI is started with:

```powershell
$env:COPILOT_PROVIDERS_CONFIG = "<session folder>\copilot.providers.json"
$env:COPILOT_OFFLINE = "true"
copilot --model genie/genie-local
```

Inherited `COPILOT_PROVIDER_*` and `COPILOT_MODEL` variables are removed from the agent's environment.

The limits are examples. `maxOutputTokens` is a quarter of the context (at most 32,000) and `maxPromptTokens` is the rest of the context. The gateway requires the session key, sent as `bearerToken`. The model's chat template must support tool calls; not every model template supports it. If needed, use a compatible template.

`COPILOT_OFFLINE=true` prevents Copilot CLI from contacting GitHub servers. It does not disable network access by tools the coding agent runs.

## References

- [GitHub Copilot CLI: add LLM models](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-llm-models)
- [Copilot CLI configuration directory (`providers.json`)](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference)
- [llama.cpp server API and options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
