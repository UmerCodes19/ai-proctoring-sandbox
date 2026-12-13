@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating isolated Python virtual environment .venv...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv. Ensure Python 3.10+ is installed and on PATH.
        pause
        exit /b 1
    )
    echo [2/3] Installing AI verification dependencies - first run only...
    .venv\Scripts\python.exe -m pip install --upgrade pip
    .venv\Scripts\python.exe -m pip install -r ai_verification_service\requirements.txt
    if errorlevel 1 (
        echo [ERROR] Dependency installation failed.
        pause
        exit /b 1
    )
)

echo [3/3] Stopping any existing AI Verification Service on port 8095...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8095 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1

echo Starting AI Proctoring ^& Face Verification Sandbox...
echo Server will be available at http://127.0.0.1:8095/
echo Press Ctrl+C in this window to stop the server.
echo.

start "" /b powershell -NoProfile -Command "for ($i=0; $i -lt 60; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8095/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8095/'; break } } catch {}; Start-Sleep -Seconds 1 }"

".venv\Scripts\python.exe" -m uvicorn ai_verification_service.app:app --host 127.0.0.1 --port 8095
if errorlevel 1 (
    echo.
    echo [ERROR] AI Verification Service exited with an error.
)
pause
