#!/bin/sh
set -eu
if ! command -v tesseract >/dev/null || ! dpkg-query -W -f='${db:Status-Status}' python3-venv 2>/dev/null | grep -qx installed; then
    sudo apt-get update
    sudo apt-get install -y python3-venv tesseract-ocr
fi
if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi
.venv/bin/python -m pip install -r requirements-wsl.txt
