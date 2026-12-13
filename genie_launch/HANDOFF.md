# genie launcher: handoff

As of 2026-12-13. Read with `AGENTS.md` (repo rules) and [genie-launch.md](genie-launch.md) (how the launcher works).

## Open items

1. **Agents at the current context sizes:** none run yet, on either PC. agy is the priority.
2. **Copilot Enter key:** Enter does not submit; `Ctrl+Enter` does. Cause unknown. Next check: run plain `copilot`, type `/help`, press Enter.
3. **Codex model metadata warning:** still shown.
4. **Not exercised for real:** `--install`, `--uninstall`, Ctrl+C during a reply.
5. **Launcher name:** `GenieChatX.cmd` line 24 still says `Launch GenieChatX.cmd`.
6. **Prompt reuse:** GenieX reports 0 cached tokens, so each turn appears to reprocess the full prompt.

## Next step on the NVIDIA PC

From a small project folder, start each agent by the full path to `genie.cmd`. The startup message shows the chosen context.
