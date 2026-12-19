#!/usr/bin/env bash
# Install in this checkout only. Never start training or launch the game.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" PYTHONUTF8=1
py=.venv/bin/python
echo "[1/4] Preparing CPython 3.10 for Linux x86-64"
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "Expected Linux x86-64." >&2; exit 1; }
command -v "${CXX:-g++}" >/dev/null || { echo "Install g++ with OpenMP first." >&2; exit 1; }
if [[ ! -x "$py" ]]; then
    if command -v uv >/dev/null; then
        uv venv --python 3.10 .venv
    else
        "${PYTHON:-python3.10}" -m venv .venv
    fi
fi
"$py" -c 'import sys,sysconfig,pathlib
if sys.version_info[:2] != (3, 10) or not (pathlib.Path(sysconfig.get_path("include")) / "Python.h").exists():
    sys.exit("Use CPython 3.10 with development headers in .venv.")'
echo "[2/4] Installing pinned dependencies (CPU)"
if command -v uv >/dev/null; then
    install=(uv pip install --python "$py")
else
    install=("$py" -m pip install)
fi
"${install[@]}" --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements-linux.txt)"
"${install[@]}" -r requirements-linux.txt
echo "[3/4] Building the simulator"
PYTHON="$py" bash scripts/build_linux.sh
echo "[4/4] Verifying panels and downloading the featured policy"
"$py" scripts/verify_results.py
"$py" scripts/download.py --kind policy
echo "Ready. Try .venv/bin/python scripts/play.py --json"
