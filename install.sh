#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin="${PYTHON:-python3.10}"
"$python_bin" -c 'import sys,sysconfig,pathlib
if sys.platform!="linux" or sys.version_info[:2]!=(3,10):
    raise SystemExit("Use Linux with Python 3.10")
if not (pathlib.Path(sysconfig.get_path("include"))/"Python.h").exists():
    raise SystemExit("Install Python 3.10 development headers before running Triton")'
command -v gcc >/dev/null || { echo "Install GCC first" >&2; exit 1; }
"$python_bin" -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.11.0+cu128'
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python check.py
echo 'Activate with source .venv/bin/activate'
