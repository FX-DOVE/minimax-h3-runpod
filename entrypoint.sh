#!/usr/bin/env bash
set -Eeuo pipefail

APP_HOME="${APP_HOME:-/app}"
MODEL_DIR="${MODEL_DIR:-/runpod-volume/models/MiniMax-H3/FL2VA}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8091}"
VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-7200}"
HANDLER_FILE="${HANDLER_FILE:-${APP_HOME}/handler.py}"
VLLM_LOG_FILE="${VLLM_LOG_FILE:-/tmp/vllm.log}"
VLLM_PID=""
HANDLER_PID=""

log() { printf '%s %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }

die() { log "ERROR: $*"; exit 1; }

cleanup() {
    local status=$?
    trap - EXIT INT TERM
    if [[ -n "${HANDLER_PID}" ]] && kill -0 "${HANDLER_PID}" 2>/dev/null; then
        kill -TERM "${HANDLER_PID}" 2>/dev/null || true
        wait "${HANDLER_PID}" 2>/dev/null || true
    fi
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        kill -TERM "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
    exit "${status}"
}
trap cleanup EXIT INT TERM

case "${PREPARE_MODEL:-auto}" in
    auto)
        if ! "${APP_HOME}/scripts/prepare_models.sh" --validate-only "${MODEL_DIR}" >/dev/null 2>&1; then
            [[ -n "${HF_TOKEN:-}" ]] || die "model is missing or incomplete and HF_TOKEN is not set"
            "${APP_HOME}/scripts/prepare_models.sh"
        else
            "${APP_HOME}/scripts/prepare_models.sh" --validate-only "${MODEL_DIR}"
        fi
        ;;
    always) "${APP_HOME}/scripts/prepare_models.sh" ;;
    never) "${APP_HOME}/scripts/prepare_models.sh" --validate-only "${MODEL_DIR}" ;;
    *) die "PREPARE_MODEL must be auto, always, or never" ;;
esac

[[ -f "${HANDLER_FILE}" ]] || die "Runpod handler not found: ${HANDLER_FILE}"

vllm_args=(
    serve "${MODEL_DIR}"
    --omni
    --host "${VLLM_HOST}"
    --port "${VLLM_PORT}"
    --trust-remote-code
    --task-type fl2va
    --num-gpus 1
    --tensor-parallel-size 1
    --text-encoder-tp-size 1
    --usp 1
    --ring 1
    --vae-patch-parallel-size 1
    --vae-parallel-mode tile
    --vae-use-tiling
    --enable-cpu-offload
    --diffusion-attention-backend "${DIFFUSION_ATTENTION_BACKEND:-FLASH_ATTN}"
)

# Shell-split intentionally: permits advanced vLLM flags without rebuilding.
if [[ -n "${VLLM_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "${VLLM_EXTRA_ARGS}"
    vllm_args+=("${extra_args[@]}")
fi

log "starting vLLM-Omni for FL2VA on ${VLLM_HOST}:${VLLM_PORT}"
vllm "${vllm_args[@]}" > >(tee -a "${VLLM_LOG_FILE}") 2>&1 &
VLLM_PID=$!

health_url="http://${VLLM_HOST}:${VLLM_PORT}/health"
deadline=$((SECONDS + VLLM_STARTUP_TIMEOUT))
until curl --fail --silent --show-error --max-time 5 "${health_url}" >/dev/null 2>&1; do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
        wait "${VLLM_PID}" || true
        die "vLLM exited before becoming ready; see ${VLLM_LOG_FILE}"
    fi
    (( SECONDS < deadline )) || die "vLLM readiness timed out after ${VLLM_STARTUP_TIMEOUT}s"
    sleep 5
done

log "vLLM is ready; starting Runpod handler"
python -u "${HANDLER_FILE}" &
HANDLER_PID=$!

# Terminate the service if either half of the worker exits.
while kill -0 "${VLLM_PID}" 2>/dev/null && kill -0 "${HANDLER_PID}" 2>/dev/null; do
    sleep 2
done

if ! kill -0 "${HANDLER_PID}" 2>/dev/null; then
    wait "${HANDLER_PID}"
else
    wait "${VLLM_PID}"
fi
