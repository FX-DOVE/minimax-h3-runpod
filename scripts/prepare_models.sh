#!/usr/bin/env bash
set -Eeuo pipefail

MODEL_ID="${MODEL_ID:-MiniMaxAI/MiniMax-H3}"
MODEL_ROOT="${MODEL_ROOT:-/runpod-volume/models/MiniMax-H3}"
VALIDATE_ONLY=0

log() { printf '%s %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

validate_model() {
    local path=$1
    [[ -d "${path}" ]] || return 1
    [[ -s "${path}/model_index.json" ]] || return 1
    [[ -s "${path}/transformer/config.json" ]] || return 1
    [[ -s "${path}/text_encoder/config.json" ]] || return 1
    [[ -s "${path}/audio_vae/model.safetensors" ]] || return 1
    [[ -s "${path}/video_vae/source/model.safetensors" ]] || return 1

    # Verify every shard named by safetensors index exists and is nonempty.
    python - "${path}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
for sub in ["transformer", "text_encoder"]:
    idx = root / sub / "model.safetensors.index.json"
    single = root / sub / "model.safetensors"
    if idx.is_file():
        data = json.loads(idx.read_text(encoding="utf-8"))
        names = set(data.get("weight_map", {}).values())
        if not names:
            raise SystemExit(f"empty weight_map: {idx}")
        for name in names:
            shard = idx.parent / name
            if not shard.is_file() or shard.stat().st_size == 0:
                raise SystemExit(f"missing or empty shard: {shard}")
    elif single.is_file() and single.stat().st_size > 0:
        continue
    else:
        raise SystemExit(f"missing weights for {sub} in {root}")
PY
}

if [[ "${1:-}" == "--validate-only" ]]; then
    VALIDATE_ONLY=1
    shift
fi

TARGET="${1:-${MODEL_DIR:-${MODEL_ROOT}/FL2VA}}"

TASK_NAME=$(basename "${TARGET}")
if [[ "${TASK_NAME}" != "T2VA" && "${TASK_NAME}" != "FL2VA" ]]; then
    if [[ "${TARGET}" =~ T2VA ]]; then
        TASK_NAME="T2VA"
    else
        TASK_NAME="FL2VA"
    fi
fi

MODEL_DIR="${MODEL_ROOT}/${TASK_NAME}"
LOCK_DIR="${MODEL_ROOT}/.prepare_${TASK_NAME}.lock"

if validate_model "${MODEL_DIR}"; then
    log "validated ${TASK_NAME} model at ${MODEL_DIR}"
    exit 0
fi

if [[ "${VALIDATE_ONLY}" -eq 1 ]]; then
    die "model validation failed for ${TASK_NAME} at ${MODEL_DIR}"
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN="${HF_TOKEN}"
fi
export HF_HUB_ENABLE_HF_TRANSFER=1

if ! command -v huggingface-cli >/dev/null 2>&1; then
    python3 -m pip install --no-cache-dir --break-system-packages "huggingface_hub[cli]" "hf_transfer" || true
fi

HF_CMD="huggingface-cli"

mkdir -p "${MODEL_ROOT}"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
    log "another model preparation for ${TASK_NAME} is active; waiting for it"
    deadline=$((SECONDS + ${MODEL_PREPARE_LOCK_TIMEOUT:-14400}))
    while [[ -d "${LOCK_DIR}" ]]; do
        (( SECONDS < deadline )) || die "timed out waiting for ${TASK_NAME} model preparation lock"
        sleep 10
    done
    validate_model "${MODEL_DIR}" || die "${TASK_NAME} model preparation by the other process did not produce a valid model"
    exit 0
fi

stage="${MODEL_ROOT}/.${TASK_NAME}.partial.$$"
cleanup() { rm -rf "${stage}" "${LOCK_DIR}"; }
trap cleanup EXIT INT TERM
rm -rf "${stage}"
mkdir -p "${stage}"

log "downloading ${TASK_NAME} weights using high-speed hf_transfer from ${MODEL_ID}..."
if [[ -n "${HF_TOKEN:-}" ]]; then
    "${HF_CMD}" download "${MODEL_ID}" --include "${TASK_NAME}/**" --local-dir "${stage}" --max-workers 16 --token "${HF_TOKEN}"
else
    "${HF_CMD}" download "${MODEL_ID}" --include "${TASK_NAME}/**" --local-dir "${stage}" --max-workers 16
fi

candidate="${stage}/${TASK_NAME}"
validate_model "${candidate}" || die "download completed but ${TASK_NAME} validation failed"

if [[ -e "${MODEL_DIR}" ]]; then
    log "removing incomplete model before atomic install"
    rm -rf "${MODEL_DIR}"
fi
mkdir -p "$(dirname "${MODEL_DIR}")"
mv "${candidate}" "${MODEL_DIR}"
log "atomically installed validated ${TASK_NAME} model at ${MODEL_DIR}"
