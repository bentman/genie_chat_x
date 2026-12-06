@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist "backend\.venv\Scripts\python.exe" (
    echo Missing backend\.venv\Scripts\python.exe
    pause
    exit /b 1
)

"backend\.venv\Scripts\python.exe" "backend\run.py"

if errorlevel 1 (
    echo.
    echo genie_chat_x exited with an error.
    pause
)
