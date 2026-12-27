#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "${1:-}" == "--viewer" && "$(uname -s)" == "Darwin" ]]; then
  exec .venv/bin/mjpython -m challenges.balance "$@"
fi
exec .venv/bin/python -m challenges.balance "$@"
