#!/usr/bin/env bash
set -euo pipefail

# Serve Qwen4-35B-A3B GGUF on the Radeon AI PRO R9700 via llama-server (ROCm 10.2).
#
# Usage:
#   ./scripts/start.sh          # foreground (Ctrl-C stops and frees VRAM)
#   ./scripts/start.sh -d       # detached background container
#   ./scripts/start.sh --stop   # stop detached container

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # Load .env defaults without clobbering variables explicitly passed in the environment.
    while IFS='=' read -r k v; do
        [[ -z "${k}" || "${k}" =~ ^[[:space:]]*# ]] && continue
        k="${k//[[:space:]]/}"
        if [[ -z "${!k+x}" ]]; then
            export "${k}=${v}"
        fi
    done < "${PROJECT_DIR}/.env"
fi

IMAGE="${IMAGE:-llamacpp-rocm-r9700:local}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-llamacpp}"
QUANT="${QUANT:-UD-Q4_K_XL}"
ENGRAM_PREC="${ENGRAM_PREC:-}"
ENABLE_VISION="${ENABLE_VISION:-0}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-BF16.gguf}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}"
HOST_BIND="${HOST_BIND:-0.0.0.0}"
HOST_PORT="${HOST_PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-65536}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-q8_0}"
SLOTS="${SLOTS:-1}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-2}"
LOAD_MODE="${LOAD_MODE:-mmap}"
LAZY_MODE="${LAZY_MODE:-on}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [[ "${1:-}" == "--stop" ]]; then
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
    echo "==> Stopped ${CONTAINER_NAME}"
    exit 0
fi

DETACH=0
if [[ "${1:-}" == "-d" || "${1:-}" == "--detach" ]]; then
    DETACH=1
    shift
fi

MODEL_DIR="${PROJECT_DIR}/cache/models/Qwen4-35B-A3B-GGUF"
SHARD1="${MODEL_DIR}/${QUANT}/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
if [[ ! -f "${SHARD1}" ]]; then
    echo "ERROR: model not found at ${SHARD1}. Run ./scripts/download_model.sh first."
    exit 1
fi

LLAMA_ARGS=(
    -m "/models/${QUANT}/Qwen4-35B-A3B-${QUANT}-00001-of-00002.gguf"
    --alias "${MODEL_ALIAS}"
    --host 0.0.0.0
    --port 8000
    -ngl 999
    -fa on
    -ctk "${KV_CACHE_TYPE}"
    -ctv "${KV_CACHE_TYPE}"
    -c "${CTX_SIZE}"
    -np "${SLOTS}"
    --jinja
    --load-mode "${LOAD_MODE}"
    --lazy-mode "${LAZY_MODE}"
    -ot "per_layer_token_embd=CPU"
    --temp 1.0
    --top-p 0.95
    --top-k 20
    --min-p 0.0
    --metrics
)

if [[ -n "${ENGRAM_PREC}" ]]; then
    PLE_HOST="${MODEL_DIR}/engram/Qwen4-35B-A3B-engram-${ENGRAM_PREC}.gguf_file"
    if [[ ! -f "${PLE_HOST}" ]]; then
        echo "ERROR: engram file not found at ${PLE_HOST}. Run ./scripts/download_model.sh first."
        exit 1
    fi
    LLAMA_ARGS+=(--ple "/models/engram/Qwen4-35B-A3B-engram-${ENGRAM_PREC}.gguf_file")
fi

if [[ "${ENABLE_VISION}" == "1" ]]; then
    if [[ ! -f "${MODEL_DIR}/${MMPROJ_FILE}" ]]; then
        echo "ERROR: vision projector not found at ${MODEL_DIR}/${MMPROJ_FILE}. Run ./scripts/download_model.sh first."
        exit 1
    fi
    LLAMA_ARGS+=(--mmproj "/models/${MMPROJ_FILE}")
fi

if (( SPEC_DRAFT_N_MAX > 0 )); then
    LLAMA_ARGS+=(--spec-type draft-mtp --spec-draft-n-max "${SPEC_DRAFT_N_MAX}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    LLAMA_ARGS+=(${EXTRA_ARGS})
fi

# Resolve host render GID (Docker matches --group-add against image /etc/group,
# so numeric GIDs are required for /dev/kfd and /dev/dri access).
RENDER_GID=$(getent group render | cut -d: -f3 || true)
RENDER_GID="${RENDER_GID:-991}"

# GPU guard: refuse to start while another process holds the card (>512 MiB VRAM).
USED=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used/ {u += $NF} END {print u+0}')
if (( USED > 512 * 1024 * 1024 )) && [[ "${FORCE:-0}" != "1" ]]; then
    echo "ERROR: something is using the GPU ($(numfmt --to=iec "${USED}")B). Stop it, or pass FORCE=1."
    exit 1
fi

DOCKER_MODE=(-it --rm)
if (( DETACH == 1 )); then
    docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true
    DOCKER_MODE=(-d --rm)
fi

echo "==> ${IMAGE} | ${QUANT} | ctx=${CTX_SIZE} | kv=${KV_CACHE_TYPE} | mtp=${SPEC_DRAFT_N_MAX} | engram=${ENGRAM_PREC:-bundled} | port=${HOST_PORT}"
exec docker run "${DOCKER_MODE[@]}" \
    --name "${CONTAINER_NAME}" \
    --device /dev/kfd --device /dev/dri \
    --group-add 44 --group-add "${RENDER_GID}" \
    -p "${HOST_BIND}:${HOST_PORT}:8000" \
    -v "${MODEL_DIR}:/models:ro" \
    "${IMAGE}" "${LLAMA_ARGS[@]}" "${@}"
