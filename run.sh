#!/usr/bin/env bash
set -u

if [ -d /root/task ]; then BASE_DIR=/root/task; else BASE_DIR="$(cd "$(dirname "$0")" && pwd)"; fi
cd "$BASE_DIR"

if ! python3 -c "import numpy, qdrant_client" >/dev/null 2>&1; then
  python3 -m pip install -q -e . >/dev/null 2>&1 \
    || python3 -m pip install -q --break-system-packages -e . >/dev/null 2>&1
fi
python3 -c "import pytest" >/dev/null 2>&1 || python3 -m pip install -q pytest >/dev/null 2>&1

export PYTHONPATH="$BASE_DIR${PYTHONPATH:+:$PYTHONPATH}"

python3 -c "import clinic_search" || {
  echo "import smoke check failed"
  exit 1
}

python3 -m pytest -q
rc=$?

echo
python3 eval.py | tail -n 2

exit "$rc"
