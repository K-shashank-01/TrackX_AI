@echo off
setlocal
cd /d "%~dp0"
title TrackX AI
set "TOOLS=%LOCALAPPDATA%\TrackX-AI"
set "PATH=%TOOLS%\node-v24.16.0-win-x64;%PATH%"
set "PYTHON=%TOOLS%\venv311\Scripts\python.exe"
if not exist "%PYTHON%" (
    echo Missing TrackX Python at "%PYTHON%". See README.md.
    pause
    exit /b 1
)
"%PYTHON%" -m tools.launch_trackx %*
if errorlevel 1 (
    pause
    exit /b 1
)
exit /b 0
