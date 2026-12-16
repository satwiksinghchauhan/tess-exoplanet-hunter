#!/data/data/com.termux/files/usr/bin/bash
set -e
cd "$(dirname "$0")"

if ! python -c "import numpy, scipy" 2>/dev/null; then
    pkg update -y
    pkg install -y tur-repo
    pkg update -y && pkg upgrade -y
    pkg install -y python python-numpy python-scipy libjpeg-turbo clang postgresql
fi

if [ ! -d "$HOME/venv" ]; then
    python -m venv --system-site-packages "$HOME/venv"
fi
source "$HOME/venv/bin/activate"

if ! python -c "import astropy.io.fits, astropy.timeseries" 2>/dev/null; then
    pip install --upgrade pip setuptools wheel packaging PyYAML extension-helpers setuptools-scm cython
    pip install --no-build-isolation "astropy==8.0.3"
fi
pip install -r requirements_mobile.txt

if [ ! -f ".env" ]; then
    echo "First-time setup: enter your cluster credentials below."
    read -r -p "Paste Supabase DB Password: " DB_PASS
    read -r -p "Enter a unique name for this phone (e.g. hanshal-15r): " W_NAME
    printf "SUPABASE_DB_PASS=%s\nWORKER_NAME=%s\n" "$DB_PASS" "$W_NAME" > .env
fi

termux-wake-lock || true
while true; do
    python -u mobile_worker.py || true
    echo "Worker stopped or disconnected. Restarting in 15 seconds..."
    sleep 15
done