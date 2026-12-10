@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if exist "backend\.venv\Scripts\python.exe" goto :run_app

if exist "backend\.venv" (
    echo Existing backend\.venv appears incomplete or incompatible ^(missing Scripts\python.exe^).
    echo genie_chat_x will not delete or rebuild it automatically.
    call :find_host_python
    if defined HOST_PY (
        echo.
        "%HOST_PY%" "backend\run.py" --check
    )
    echo.
    pause
    exit /b 1
)

call :find_host_python
if not defined HOST_PY (
    echo Missing backend\.venv and no compatible host Python 3.10+ interpreter was found.
    echo Please install native Windows Python 3.12 or 3.13, then re-run Launch GenieChatX.cmd.
    echo.
    pause
    exit /b 1
)

echo backend\.venv was not found. Checking environment...
"%HOST_PY%" "backend\run.py" --check
echo.

set "REC_PY="
for /f "usebackq delims=" %%P in (`""%HOST_PY%" "backend\run.py" --print-recommended-python" 2^>nul`) do (
    if not defined REC_PY set "REC_PY=%%P"
)

if not defined REC_PY (
    echo No compatible native-architecture Python 3.10+ interpreter was found to create backend\.venv.
    echo Please install native Windows Python 3.12 or 3.13 matching your machine architecture.
    echo.
    pause
    exit /b 1
)

echo Creating backend\.venv using "%REC_PY%"...
"%REC_PY%" -m venv "backend\.venv"
if errorlevel 1 (
    echo Failed to create backend\.venv.
    pause
    exit /b 1
)

echo Installing dependencies from backend\requirements.txt...
"backend\.venv\Scripts\python.exe" -m pip install -r "backend\requirements.txt"
if errorlevel 1 (
    echo Failed to install dependencies into backend\.venv.
    pause
    exit /b 1
)

:run_app
"backend\.venv\Scripts\python.exe" "backend\run.py"
if errorlevel 1 (
    echo.
    echo genie_chat_x exited with an error.
    call :find_host_python
    if defined HOST_PY (
        echo.
        "%HOST_PY%" "backend\run.py" --check
    )
    echo.
    pause
    exit /b 1
)
exit /b 0

:find_host_python
set "HOST_PY="
for /f "usebackq delims=" %%I in (`py -3 -c "import sys; print(sys.executable)" 2^>nul`) do (
    if exist "%%I" if not defined HOST_PY set "HOST_PY=%%I"
)
if defined HOST_PY goto :eof

for %%V in (313 312 311 310) do (
    if not defined HOST_PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set "HOST_PY=%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
    if not defined HOST_PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%V-arm64\python.exe" set "HOST_PY=%LOCALAPPDATA%\Programs\Python\Python%%V-arm64\python.exe"
    if not defined HOST_PY if exist "%ProgramFiles%\Python%%V\python.exe" set "HOST_PY=%ProgramFiles%\Python%%V\python.exe"
)
if defined HOST_PY goto :eof

for /f "usebackq delims=" %%I in (`where python 2^>nul`) do (
    if not defined HOST_PY (
        echo %%I | findstr /i "WindowsApps" >nul
        if errorlevel 1 (
            if exist "%%I" set "HOST_PY=%%I"
        )
    )
)
goto :eof
