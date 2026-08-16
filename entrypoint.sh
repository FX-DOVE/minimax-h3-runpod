#!/usr/bin/env bash
set -Eeuo pipefail

APP_HOME="${APP_HOME:-/app}"
HANDLER_FILE="${HANDLER_FILE:-${APP_HOME}/handler.py}"

echo "[entrypoint] Starting RunPod Serverless handler directly..."
exec python -u "${HANDLER_FILE}"
