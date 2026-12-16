#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -f "venv/bin/python3" ]; then
    python3 -m venv venv
    ./venv/bin/python3 -m pip install --upgrade pip
    ./venv/bin/pip install -r requirements.txt
fi

if [ ! -f ".env" ]; then
    echo "First-time setup: enter your cluster credentials below."
    read -r -p "Paste Supabase DB Password: " DB_PASS
    read -r -p "Enter a unique name for this PC (e.g. aarav-linux): " W_NAME
    printf "SUPABASE_DB_PASS=%s\nWORKER_NAME=%s\n" "$DB_PASS" "$W_NAME" > .env
fi

while true; do
    ./venv/bin/python3 -u pc_worker.py || true
    echo "Worker stopped or disconnected. Restarting in 10 seconds..."
    sleep 10
done