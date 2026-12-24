@echo off
setlocal
title TrackX Live Camera Launcher
cd /d "%~dp0"

echo ============================================
echo          TRACKX LIVE CAMERA SYSTEM
echo ============================================

set "TOOLS=%LOCALAPPDATA%\TrackX-AI"

for /f "delims=" %%D in ('powershell -NoProfile -Command "[Environment]::GetFolderPath('Desktop')"') do set "DESKTOP=%%D"

set "LIVE=%DESKTOP%\TrackX-Live"
set "PYTHON=%TOOLS%\venv311\Scripts\python.exe"
set "MEDIA=%LIVE%\mediamtx.exe"

set "TRACKX_LAN_IP=172.20.10.4"
set "TRACKX_CERT=%LIVE%\tls\server.pem"
set "TRACKX_KEY=%LIVE%\tls\server-key.pem"
set "BOXMOT_REID_ORT_BUCKETS=1,2,4"

echo.
echo [1/7] Checking required files...

for %%F in ("%PYTHON%" "%MEDIA%" "%TRACKX_CERT%" "%TRACKX_KEY%" "streaming\run_mediamtx.py" "Start-TrackX.cmd") do (
    if not exist "%%~F" (
        echo ERROR: Missing file: %%~F
        goto failed
    )
)

echo All required files found.

echo.
echo [2/7] Checking network...

powershell -NoProfile -Command "if (-not (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object IPAddress -eq $env:TRACKX_LAN_IP)) {exit 1}"

if errorlevel 1 (
    echo ERROR: Server IP address has changed.
    echo Expected IP: %TRACKX_LAN_IP%
    ipconfig
    goto failed
)

echo Network check passed.

echo.
echo [3/7] Checking occupied ports...

powershell -NoProfile -Command "if ((Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object LocalPort -in 8000,8443,8554,8889,5173) -or (Get-NetUDPEndpoint -LocalPort 8189 -ErrorAction SilentlyContinue)) {exit 1}"

if errorlevel 1 (
    echo ERROR: A required port is already in use.
    echo Close previous TrackX server windows.
    goto failed
)

echo.
echo [4/7] Generating session passwords...

set "TRACKX_PUBLISH_PASSWORD="
set "TRACKX_READ_PASSWORD="

for /f "delims=" %%A in ('powershell -NoProfile -Command "[guid]::NewGuid().ToString('N')+[guid]::NewGuid().ToString('N')"') do set "TRACKX_PUBLISH_PASSWORD=%%A"

for /f "delims=" %%A in ('powershell -NoProfile -Command "[guid]::NewGuid().ToString('N')+[guid]::NewGuid().ToString('N')"') do set "TRACKX_READ_PASSWORD=%%A"

if not defined TRACKX_PUBLISH_PASSWORD goto failed
if not defined TRACKX_READ_PASSWORD goto failed

echo Passwords generated.

echo.
echo [5/7] Starting MediaMTX...

start "TrackX MediaMTX" cmd /k ""%PYTHON%" streaming\run_mediamtx.py "%MEDIA%""

timeout /t 5 /nobreak >nul

echo.
echo [6/7] Starting AI backend...

start "TrackX AI Backend" cmd /k ""%PYTHON%" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"

set "TRACKX_PUBLISH_PASSWORD="
set "TRACKX_READ_PASSWORD="

echo Waiting for backend...

powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){try{$r=Invoke-RestMethod 'http://127.0.0.1:8000/api/playback' -TimeoutSec 2; if($r.PSObject.Properties.Name -contains 'run_id'){exit 0}}catch{}; Start-Sleep 1};exit 1"

if errorlevel 1 (
    echo ERROR: Backend startup failed.
    echo Check the AI Backend window.
    goto failed
)

echo.
echo [7/7] Starting dashboard...

call Start-TrackX.cmd

timeout /t 5 /nobreak >nul

start "" "http://127.0.0.1:5173"

echo.
echo ============================================
echo       TRACKX DASHBOARD REQUESTED
echo ============================================
echo 1. Open Live cameras.
echo 2. Generate individual QR codes.
echo 3. Connect your phones.
echo 4. Start live tracking.
echo ============================================

pause
exit /b 0

:failed
echo.
echo ============================================
echo          TRACKX STARTUP FAILED
echo ============================================
echo Check the error message above.
pause
exit /b 1