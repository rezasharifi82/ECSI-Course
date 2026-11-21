#!/usr/bin/env bash
# Environment setup for ECSI HW1. Run this yourself; the coding agent must not
# install packages. It works offline if a directory of wheels is supplied:
#
#   ./setup_env.sh /path/to/wheels
#
# Without an argument it uses ./wheels, and if that is empty it falls back to
# the configured package index (network required).
set -euo pipefail

cd "$(dirname "$0")"
WHEEL_DIR="${1:-wheels}"

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
fi

# The venv was created without pip. ensurepip is available in the system
# Python, so bootstrap pip inside the venv without touching system packages.
. ./.venv/bin/activate
python -m ensurepip --upgrade

if find "$WHEEL_DIR" -maxdepth 1 -name '*.whl' -print -quit 2>/dev/null | grep -q .; then
    echo "Installing from local wheels in $WHEEL_DIR"
    python -m pip install --no-index --find-links "$WHEEL_DIR" -r requirements.txt
else
    echo "No wheels found in $WHEEL_DIR; using the configured package index."
    python -m pip install -r requirements.txt
fi

python -m ipykernel install --user --name ecsi-hw1 --display-name "ecsi-hw1"

python - <<'PY'
import numpy
import scipy
import pandas
import pyarrow
import matplotlib
import joblib
import jinja2
import IPython
import pytest
import nbformat
import nbconvert
import tqdm

print("imports ok")
PY

python -m pip freeze > requirements.lock.txt
echo "Environment ready. Activate with: source .venv/bin/activate"
