#!/usr/bin/env bash
set -euo pipefail

# Serve Meta Muse-Glimmer-1.5-30B (QAD INT4 GGUF) + DFlash-2 via llama-server (ROCm 10.2).
#
# Usage:
#   ./scripts/start.sh          # foreground (Ctrl-C stops and frees VRAM)
#   ./scripts/start.sh -d       # detached background container
#   ./scripts/start.sh --stop   # stop detached container

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    while IFS='=' read -r k v; do
        [[ -z "${k}" || "${k}" =~ ^[[:space:]]*# ]] && continue
        k="${k//[[:space:]]/}"
        if [[ -z "${!k+x}" ]]; then
            export "${k}=${v}"
        fi
    done < "${PROJECT_DIR}/.env"
fi

IMAGE="${IMAGE:-llamacpp-rocm-r9700:local}"
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-1.5-llamacpp}"
MODEL_FILE="${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
DRAFT_FILE="${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
ENABLE_VISION="${ENABLE_VISION:-1}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-4096}"
MODEL_ALIAS="${MODEL_ALIAS:-Muse-Glimmer-1.5-30B}"
HOST_BIND="${HOST_BIND:-0.0.0.0}"
HOST_PORT="${HOST_PORT:-8000}"
CTX_SIZE="${CTX_SIZE:-524288}"
KV_CACHE_TYPE="${KV_CACHE_TYPE:-f16}"
SLOTS="${SLOTS:-1}"
SPEC_TYPE="${SPEC_TYPE:-draft-dflash}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-15}"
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

MODEL_DIR="${PROJECT_DIR}/cache/models/Muse-Glimmer-1.5-30B-GGUF"
if [[ ! -f "${MODEL_DIR}/${MODEL_FILE}" ]]; then
    echo "ERROR: model not found at ${MODEL_DIR}/${MODEL_FILE}. Run ./scripts/download_model.sh first."
    exit 1
fi

LLAMA_ARGS=(
    -m "/models/${MODEL_FILE}"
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
    --metrics
)

if [[ "${SPEC_TYPE}" != "none" && -n "${SPEC_TYPE}" && "${SPEC_DRAFT_N_MAX}" -gt 0 ]]; then
    if [[ ! -f "${MODEL_DIR}/${DRAFT_FILE}" ]]; then
        echo "ERROR: drafter not found at ${MODEL_DIR}/${DRAFT_FILE}. Run ./scripts/download_model.sh first."
        exit 1
    fi
    LLAMA_ARGS+=(
        --model-draft "/models/${DRAFT_FILE}"
        --spec-type "${SPEC_TYPE}"
        --spec-draft-n-max "${SPEC_DRAFT_N_MAX}"
        -ngld 999
    )
fi

if [[ "${ENABLE_VISION}" == "1" ]]; then
    if [[ ! -f "${MODEL_DIR}/${MMPROJ_FILE}" ]]; then
        echo "ERROR: vision projector not found at ${MODEL_DIR}/${MMPROJ_FILE}. Run ./scripts/download_model.sh first."
        exit 1
    fi
    LLAMA_ARGS+=(--mmproj "/models/${MMPROJ_FILE}" --image-max-tokens "${IMAGE_MAX_TOKENS}")
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    LLAMA_ARGS+=(${EXTRA_ARGS})
fi

RENDER_GID=$(getent group render | cut -d: -f3 || true)
RENDER_GID="${RENDER_GID:-991}"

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

echo "==> ${IMAGE} | ${MODEL_FILE} | ctx=${CTX_SIZE} | kv=${KV_CACHE_TYPE} | spec=${SPEC_TYPE}(n=${SPEC_DRAFT_N_MAX}) | vision=${ENABLE_VISION} | port=${HOST_PORT}"
exec docker run "${DOCKER_MODE[@]}" \
    --name "${CONTAINER_NAME}" \
    --device /dev/kfd --device /dev/dri \
    --group-add 44 --group-add "${RENDER_GID}" \
    -p "${HOST_BIND}:${HOST_PORT}:8000" \
    -v "${MODEL_DIR}:/models:ro" \
    "${IMAGE}" "${LLAMA_ARGS[@]}" "${@}"
