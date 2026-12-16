@echo off
title Exoplanet Hunter - PC Worker
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Python not found! Please install Python 3.10+ and check "Add Python to PATH".
        pause
        exit /b 1
    )
    venv\Scripts\python.exe -m pip install --upgrade pip
    venv\Scripts\pip.exe install -r requirements.txt
)

if not exist ".env" (
    echo First-time setup: enter your cluster credentials below.
    set /p DB_PASS="Paste Supabase DB Password: "
    set /p W_NAME="Enter a unique name for this PC (e.g. aryaman-rtx4060): "
    (
        echo SUPABASE_DB_PASS=%DB_PASS%
        echo WORKER_NAME=%W_NAME%
    ) > .env
)

:loop
venv\Scripts\python.exe -u pc_worker.py
echo Worker stopped or disconnected. Restarting in 10 seconds...
timeout /t 10 /nobreak >nul
goto loop