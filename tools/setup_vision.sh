#!/bin/sh
set -eu
if ! command -v tesseract >/dev/null || ! dpkg-query -W -f='${db:Status-Status}' python3-venv 2>/dev/null | grep -qx installed; then
    sudo apt-get update
    sudo apt-get install -y python3-venv tesseract-ocr
fi
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    rm -rf .venv
    python3 -m venv .venv
fi
.venv/bin/python -m pip --disable-pip-version-check install -r requirements-wsl.txt
