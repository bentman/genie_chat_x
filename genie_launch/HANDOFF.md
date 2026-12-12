# genie launcher: handoff

As of 2026-12-12. Read with `AGENTS.md`, which holds the repo rules.

## State

- `genie <agent>` runs Claude Code, Codex CLI, Copilot CLI, or Antigravity CLI (`agy`) on a local GenieChatX model.
- Base commit: `c87d544` on `main`. The launcher is uncommitted on top of it.
- Unit tests: 87 run, 2 skipped (other hardware), 0 failures.
- Live use: Snapdragon X (ARM64, 15.6 GB RAM) with GenieX. Not yet run on x64/NVIDIA.

## Design

```
agent -> gateway (127.0.0.1, per-session key) -> geniex serve (ARM64) or llama serve (x64) /v1/chat/completions
```

- One gateway serves all agents. Only the wire format and the launch recipe differ per agent.

| Agent | API format |
|---|---|
| claude | Anthropic Messages |
| codex | OpenAI Responses |
| copilot | OpenAI Chat Completions |
| agy | Gemini generateContent |

- Agent configuration applies to the session only. Saved agent settings are not edited.
- Each session owns a private model server on its own port. A Windows job object ends it with the launcher.
- A running GenieChatX is closed first to free memory. Chats are saved. Unsent or unfinished work keeps it open.
- Standard-library Python and vanilla JS. No added dependencies.

## Files

| Path | Role |
|---|---|
| `genie.cmd`, `genie-launch.cmd`, `backend/genie.py` | Entry points |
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

Existing files with additions: `README.md`, `backend/app/server.py`, `backend/app/api/model_jobs.py`, `frontend/app.js`, `frontend/index.html`, `frontend/styles.css`.

## Decisions in force

- Existing GenieChatX behavior stays unchanged. The launcher sits beside it.
- All four agents share one implementation.
- Guidance is allowed. Imposed limits are not: no forced stops, no removed tools.
- Small models and the NPU are for development. The target is a GPU with larger models.
- Replies come only from the local model. Copilot runs offline. Codex account connectors and web search are off.

## Behavior

**Context**
- Starts at the model's reported maximum and steps down to the largest comfortable fit in free memory.
- Memory means GPU memory on NVIDIA and system memory elsewhere.
- Tight or partly offloaded fits are accepted only up to 32,768 tokens.
- A model with no reported maximum starts at 65,536, or the saved profile size if larger.
- `--context` overrides the choice, up to the model's maximum.

**Scaled by context size**
- Reply size: a quarter of the context, at most 32,000 tokens.
- Below 100,000 tokens: Claude's per-file read size is reduced and Codex plugins are off.
- Tool descriptions are shortened only when tools exceed 35% of the context.

**Hints**
- PowerShell equivalents, for agents that run commands but have no Bash tool.
- A note on a tool result that repeats an identical earlier call.

## Live results on Snapdragon X

Model: `LiquidAI/LFM3-1.7B-GGUF:Q4_0`. Task: summarize the JARVISv1 repo from its README and eight `.ps1` files.

| Agent | Result |
|---|---|
| claude | Correct overall, 7m 45s |
| codex | Correct overall, 3m 12s |
| copilot | Completes interactively on the local model |
| agy | Completes interactively after two context compactions; answer rests mostly on the README |

- All four results are at 65,536 tokens of context, with earlier context, reply-size and hint behavior.
- agy compacts at about 80% of the context. This task needs about 53,000 tokens there.
- Direct model check at 98,304 tokens: correct answer to a 73,830-token prompt in 138 s.

## Open items

1. **x64/NVIDIA:** context choice is tested with simulated memory only. `llama serve` has not been run through the launcher.
2. **Agents at the current context sizes:** none run yet. agy is the priority.
3. **Copilot Enter key:** Enter does not submit; `Ctrl+Enter` does. Cause unknown. Next check: run plain `copilot`, type `/help`, press Enter.
4. **Codex model metadata warning:** still shown.
5. **Not exercised for real:** `--install`, `--uninstall`, Ctrl+C during a reply.
6. **Launcher name in docs:** `AGENTS.md` and `README.md` say `Launch GenieChatX.cmd`; the file is `GenieChatX.cmd`.
7. **Prompt reuse:** GenieX reports 0 cached tokens, so each turn appears to reprocess the full prompt.

## First steps on the NVIDIA PC

1. Run `GenieChatX.cmd` once. It creates `backend\.venv`.
2. Install a GGUF model from the app's **Models** tab.
3. Run the tests from `backend\`:

   ```powershell
   .venv\Scripts\python.exe -B -m unittest discover -s tests
   ```

4. From the repo root, list models and agents:

   ```powershell
   .\genie.cmd --list
   ```

5. From a small project folder, start each agent by the full path to `genie.cmd`. The startup message shows the chosen context.

Expected context for a typical 8B model (5 GB file), from simulated memory:

| Free GPU memory | Context |
|---|---|
| 8 GB | 32,768, partly in system memory |
| 12 GB | 49,152 |
| 24 GB | 131,072 |

## Diagnostics

- `GENIE_LAUNCH_LOG=<file>` turns on the gateway log: request outcomes only, no prompts or replies.
- `codex` and `copilot` typed without `genie` use their cloud models.
