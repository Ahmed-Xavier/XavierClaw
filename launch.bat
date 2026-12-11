@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title XavierClaw - MuJoCo and Foxglove
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "XAVIERCLAW_VIEWER=foxglove"
set "XAVIERCLAW_LIVE_CAMERAS=0"
set "XAVIERCLAW_RECORD=1"

echo.
echo  XavierClaw startup
echo  Folder: %CD%
echo.

if exist ".venv\Scripts\python.exe" goto :check_packages
echo [1/3] Creating the Python environment...

set "PYTHON_CMD="
where.exe py >nul 2>&1
if errorlevel 1 goto :use_python
py -3.11 --version >nul 2>&1
if errorlevel 1 goto :use_python
set "PYTHON_CMD=py -3.11"
goto :create_environment

:use_python
where.exe python >nul 2>&1
if errorlevel 1 goto :python_missing
python -c "import sys; raise SystemExit(0 if sys.version_info >= (3,11) else 1)"
if errorlevel 1 goto :python_version
set "PYTHON_CMD=python"

:create_environment
%PYTHON_CMD% -m venv .venv
if errorlevel 1 goto :setup_failed

:check_packages
echo [2/3] Checking Python packages...
".venv\Scripts\python.exe" -c "import flask,requests,mujoco,numpy,PIL,cv2,pupil_apriltags,foxglove,mcp.server.fastmcp" >nul 2>&1
if not errorlevel 1 goto :prepare_runtime

echo Installing required packages. This may take several minutes...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto :setup_failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :setup_failed

:prepare_runtime
if not exist "XavierClaw\.env" copy "XavierClaw\.env.example" "XavierClaw\.env" >nul
if not exist "logs" mkdir "logs"
if not exist "data" mkdir "data"

echo [3/3] Starting XavierClaw, MuJoCo, and Foxglove...
echo Foxglove connection: ws://localhost:8766
echo.
".venv\Scripts\python.exe" launcher.py
set "EXIT_CODE=%ERRORLEVEL%"
echo.
if "%EXIT_CODE%"=="0" (
    echo XavierClaw closed normally.
) else (
    echo XavierClaw stopped with error code %EXIT_CODE%.
    echo Review logs\server.log for server startup details.
)
echo.
pause
exit /b %EXIT_CODE%

:python_missing
echo ERROR: Python 3.11 or newer was not found.
echo Install Python, then run this launcher again.
goto :failed

:python_version
echo ERROR: Python 3.11 or newer is required.
goto :failed

:setup_failed
echo ERROR: Python setup or package installation failed.
echo Check the error above and confirm internet access is available.
goto :failed

:failed
echo.
pause
exit /b 1