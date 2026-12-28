## Genie-Launch for CLI agents (Work-in-Progress)
@echo off
setlocal
if not exist "%~dp0backend\.venv\Scripts\python.exe" (
    echo GenieChatX has not been set up yet. Please run GenieChatX.cmd once, then try again.
    exit /b 1
)
"%~dp0backend\.venv\Scripts\python.exe" -X utf8 "%~dp0backend\genie.py" %*
exit /b %errorlevel%
