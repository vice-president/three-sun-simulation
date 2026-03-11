#!/usr/bin/env bash
set -euo pipefail

if ! command -v python3.12 >/dev/null 2>&1; then
  echo "python3.12 not found. Install Python 3.12 and retry." >&2
  exit 1
fi

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools
pip install -r requirements.txt

echo "Environment ready. Activate with: source .venv/bin/activate"
