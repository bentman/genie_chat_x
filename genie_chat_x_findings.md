# genie_chat_x - current review findings

Current-state review: 2026-12-09  
Sources: code inspection and Windows peer reports.

## Still open

| # | Finding | Location |
|---|---|---|
| 1 | Web Search sends the sanitized query to the selected external provider. Common credentials, contact details, IPs, and Windows paths are filtered first, but pattern-based filtering cannot identify every private detail. If the optional Wikipedia setting is enabled, it also receives the sanitized query. Web Search remains opt-in. | `backend/app/api/chat.py`, `backend/app/api/search.py` |

## Resolved

| # | Item | Resolution |
|---|---|---|
| 1 | Damaged conversation JSON could be overwritten. | `ConversationStore` now rejects damaged/unreadable JSON and preserves it in a timestamped `.damaged.bak` file. |
| 2 | Switching conversations could save an in-progress reply to the wrong chat. | Streaming persistence captures the originating conversation ID and message array. |
| 3 | Conversation deletion had no confirmation or undo. | Deletion requires confirmation and provides an in-app Undo action. |
| 4 | Streams ending without `done` looked complete. | The frontend now marks clean EOF without `done` as incomplete and visibly labels it. |
| 5 | Agentic search could accumulate context across repeated rounds. | The default is now limited to three tool rounds, with existing per-request and search-result budgets enforced. |
| 6 | Malformed model search arguments could fall back to the user's original prompt. | Malformed or missing tool queries now produce a search tool error and do not execute a search. |
| 7 | Tavily credentials could be sent to arbitrary custom endpoints. | API keys are withheld from non-loopback custom endpoints; loopback proxies remain supported. |
| 8 | Tavily credentials were stored as plain JSON. | New and migrated saved keys are protected with Windows DPAPI, or a platform-safe protected representation outside Windows. |
| 9 | The ARM64 hardware test called a nonexistent `manager.is_running()` method. | The test now uses `manager.health_check()` to determine whether the local GenieX server is available. |
| 10 | Runtime shutdown and chat/search boundaries silently swallowed selected failures. | Runtime shutdown now reports per-adapter failures, llama.cpp pipe errors are narrowed, and direct/tool search catches use explicit search/network types. |
| 11 | Outbound search queries were not filtered, and the default provider could fall back across multiple public providers. | All `run_search` entry points now scrub common sensitive patterns; fresh installs default to DuckDuckGo-only with Wikipedia disabled, and provide separate DDGS auto-meta, Google, SearXNG, and Tavily choices. |
| 12 | Large frontend and backend files mixed several independent responsibilities. | Chat streaming, message rendering, model UI, and search settings now use native browser modules. Conversation context, model catalog/jobs, environment discovery, and llama.cpp cache/store logic are split into focused backend modules while preserving existing entry points and avoiding a build step. |
| 13 | Broad exception handlers and silent fallbacks hid environment-probe, model-pull, and cache-cleanup failures. | Optional subprocess-probe and virtual-environment config-read failures are logged; unexpected pull-worker failures are logged and leave jobs failed; cache cleanup reports unlink failures and avoids deleting potentially shared blobs when snapshot-link resolution is uncertain. |

## Validation

- 55 backend tests pass.
- 1 hardware test is skipped because its required ARM64/GenieX environment is unavailable on this host.
- Frontend modules pass syntax checks and import checks; server tests verify each imported module is served.
- `git diff --check` passes.
