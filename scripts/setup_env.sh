#!/usr/bin/env bash
# One-shot environment setup for lite3-arena-lab (Windows / MSYS bash).
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-C:/Users/25504/AppData/Local/Programs/Python/Python312/python.exe}"

if [ ! -x .venv/Scripts/python.exe ]; then
  echo "[setup] creating venv ..."
  "$PY" -m venv .venv
fi

echo "[setup] upgrading pip ..."
.venv/Scripts/python.exe -m pip install --quiet --upgrade pip

echo "[setup] installing runtime + dev deps ..."
.venv/Scripts/python.exe -m pip install --quiet \
  numpy pyyaml matplotlib pillow pytest mujoco

echo "[setup] verifying ..."
.venv/Scripts/python.exe - <<'PY'
import sys
import numpy, yaml, matplotlib, PIL, pytest
print("python", sys.version.split()[0])
print("numpy", numpy.__version__)
print("yaml", yaml.__version__)
print("matplotlib", matplotlib.__version__)
print("pillow", PIL.__version__)
print("pytest", pytest.__version__)
try:
    import mujoco
    print("mujoco", mujoco.__version__)
except Exception as exc:  # optional dependency
    print("mujoco MISSING:", exc)
PY

echo "[setup] done"
