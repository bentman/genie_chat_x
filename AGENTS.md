# AGENTS.md

Private, local AI chat for Windows 11 (Snapdragon X ARM64 and x64). Used everyday search and research, with no cloud account or subscription.

## Commands
- Run app: `GenieChatX.cmd` (creates `backend\.venv` and installs deps on first launch)
- Offline tests (from `backend\`): `.venv\Scripts\python.exe -B -m unittest discover -s tests`
- To include host hardware tests, run `$env:GENIE_TEST_HARDWARE = '1'` in PowerShell before discovery.
- Frontend syntax check (PowerShell): `Get-ChildItem frontend/*.js | ForEach-Object { node --check $_.FullName }`
- Do not use bare `python`; use the app's venv.

## Layout
- `backend/app/`: stdlib `http.server` backend. `api/` (chat, models, search, files, geniex), `runtimes/` (GenieX and llama.cpp adapters, profiles), `server.py`, `environment.py`
- `frontend/`: vanilla JS/HTML/CSS, no build step, runs via `msedge --app`
- Config and conversations are stored per machine in the Windows user profile; nothing syncs.
- Default end-user launcher is `GenieChatX.cmd`
- Auxiliary cli-agent wrapper `genie.cmd`

## Runtimes (by hardware)
- ARM64 / Snapdragon X (NPU): default to `geniex serve`. Native `llama-server.exe` also supports Adreno OpenCL or CPU.
- x64 / NVIDIA (GPU): llama.cpp supports CUDA or CPU.
- Both runtimes share Hugging Face model support. Qualcomm AI Hub models are problematic; avoid relying on them.
- Hardware tests skip on non-matching machines by design. A skip is not a failure.

## Constraints
- Windows-only. Linux can run the unit tests; some will fail or skip there.
- Keep dependencies minimal: stdlib backend, `pypdf` and `ddgs` now, pinned in `backend/requirements.txt`. Do not add a dependency or a frontend build step without asking.
- Server binds `127.0.0.1` only; keep the Host/Origin/token checks.
- Audience is non-technical: plain-language UI text, safe defaults, no data lost silently.
- Web search sends queries off the device. Treat anything that changes what is sent externally as privacy-relevant.

## Working rules
- Make the smallest change that does the job; do not refactor large files without proposal/approval.
- Prefer update to existing tests for each behaviour change over creating new; run the tests before finishing.
- Use `IsolatedTestCase` and the shared fakes in `backend/tests/support.py` for offline tests. Never touch user conversations or settings.
- `git`: Stay on `main` for work. Do not commit, push, or edit `.gitignore` unless asked.
