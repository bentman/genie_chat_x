# Copilot CLI with a local llama.cpp server

## Concept

Copilot CLI can use a local model through its BYOK `providers.json` file. llama.cpp's `llama serve` provides an OpenAI-compatible Chat Completions endpoint, so no translation proxy is needed. The CLI keeps its own workspace tools and session behavior; llama.cpp handles local inference.

## Configure and run

Start a tool-capable GGUF model on loopback, then add a provider and model to `~/.copilot/providers.json` (merge these entries with existing settings):

```powershell
llama serve -m "C:\models\coder.gguf" --alias local --host 127.0.0.1 --port 9931 --ctx-size 16384 --jinja
```

Add the provider and model to `%USERPROFILE%\.copilot\providers.json` (merge with existing settings):

```json
{
  "providers": [
    {
      "name": "llama-local",
      "type": "openai",
      "baseUrl": "http://127.0.0.1:9931/v1"
    }
  ],
  "models": [
    {
      "id": "local",
      "provider": "llama-local",
      "maxPromptTokens": 8192,
      "maxOutputTokens": 2048,
      "capabilities": {
        "supports": {
          "toolCalls": true
        }
      }
    }
  ]
}
```

Restart Copilot CLI, then select the configured model:

```powershell
copilot --model llama-local/local
```

The limits are examples; set them within the model's actual context capacity. An unauthenticated loopback server needs no API key. The model's chat template must support tool calls; `--jinja` enables llama.cpp's tool-calling path, but not every model template supports it. If needed, use a compatible template.

`COPILOT_OFFLINE=true` prevents Copilot CLI from contacting GitHub servers. It does not disable network access by tools the coding agent runs.

## References

- [GitHub Copilot CLI: add LLM models](https://docs.github.com/en/copilot/how-tos/copilot-cli/customize-copilot/add-llm-models)
- [Copilot CLI configuration directory (`providers.json`)](https://docs.github.com/en/copilot/reference/copilot-cli-reference/cli-config-dir-reference)
- [llama.cpp server API and options](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)
