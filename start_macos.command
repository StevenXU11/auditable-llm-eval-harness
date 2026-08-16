#!/bin/bash
set -u

PROJECT_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_ROOT" || exit 1

PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.10 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; raise SystemExit(0 if (3, 10) <= sys.version_info < (3, 13) else 1)' >/dev/null 2>&1; then
    PYTHON_BIN="$candidate"
    break
  fi
done

if [ -z "$PYTHON_BIN" ]; then
  echo "[ERROR] Python 3.10, 3.11, or 3.12 was not found."
  echo "Install a supported universal2 or native Python build, then run this file again."
  read -r -p "Press Return to close..." _
  exit 1
fi

"$PYTHON_BIN" scripts/start_dashboard.py "$@"
STATUS=$?
if [ "$STATUS" -ne 0 ]; then
  echo
  echo "[ERROR] Dashboard startup failed. Keep this window's error output for troubleshooting."
  read -r -p "Press Return to close..." _
fi
exit "$STATUS"
