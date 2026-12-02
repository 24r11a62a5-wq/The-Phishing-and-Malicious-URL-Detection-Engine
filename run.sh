#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
python3 main.py
echo
echo "To open the web interface run:  python3 main.py web"
