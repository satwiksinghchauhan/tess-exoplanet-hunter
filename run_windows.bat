@echo off
setlocal enabledelayedexpansion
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
    set /p DB_URI="Paste Supabase DB URI: "
    set /p W_NAME="Enter a unique name for this PC: "
    (
        echo DB_URI=!DB_URI!
        echo WORKER_NAME=!W_NAME!
    ) > .env
)

:loop
venv\Scripts\python.exe -u pc_worker.py
echo Worker stopped or disconnected. Restarting in 10 seconds...
timeout /t 10 /nobreak >nul
goto loop