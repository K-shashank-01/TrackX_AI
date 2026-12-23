@echo off
setlocal
cd /d "%~dp0"
set "TOOLS=%LOCALAPPDATA%\TrackX-AI"
set "BOXMOT_REID_ORT_BUCKETS=1,2,4"
set "PATH=%TOOLS%\node-v24.16.0-win-x64;%PATH%"
call :checkPort 8000 /api/playback run_id
if errorlevel 2 exit /b 1
if errorlevel 1 start "TrackX backend" "%TOOLS%\venv311\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
cd frontend
call :checkPort 5173 / "TrackVision AI"
if errorlevel 2 exit /b 1
if errorlevel 1 start "TrackX frontend" node node_modules\vite\bin\vite.js --host 127.0.0.1 --port 5173 --strictPort
echo Open http://127.0.0.1:5173 once both servers are ready.
exit /b 0

:checkPort
powershell.exe -NoProfile -Command "if (-not (Get-NetTCPConnection -State Listen -LocalPort %1 -ErrorAction SilentlyContinue)) { exit 1 }; try { $page = Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 'http://127.0.0.1:%1%2'; if ($page.Content.Contains('%~3')) { Write-Host 'Reusing TrackX on port %1.'; exit 0 } } catch {}; Write-Warning 'Port %1 is occupied but TrackX could not be verified. Leaving it untouched.'; exit 2"
exit /b %errorlevel%
