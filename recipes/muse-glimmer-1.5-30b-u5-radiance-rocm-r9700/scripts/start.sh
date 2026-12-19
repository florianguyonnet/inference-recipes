#!/usr/bin/env bash
set -euo pipefail

# Serve Muse-Glimmer-1.5-30B (u5 + DFlash2) via Radiance on the Radeon AI PRO R9700.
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

IMAGE="${IMAGE:-stilldeadcode/radiance}"
CONTAINER_NAME="${CONTAINER_NAME:-muse-glimmer-1.5-radiance}"
RAD_FILE="${RAD_FILE:-muse15-u5.rad}"
TEMPLATE_FILE="${TEMPLATE_FILE:-muse15.jinja}"
MODEL_ALIAS="${MODEL_ALIAS:-Muse-Glimmer-1.5-30B}"
HOST_BIND="${HOST_BIND:-0.0.0.0}"
HOST_PORT="${HOST_PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-i8}"
EMBEDDING_PLACEMENT="${EMBEDDING_PLACEMENT:-vram}"
MM_MAX_PATCHES="${MM_MAX_PATCHES:-0}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-15}"
DRAFT_WINDOW="${DRAFT_WINDOW:-fixed}"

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

MODEL_DIR="${PROJECT_DIR}/cache/models"
if [[ ! -f "${MODEL_DIR}/${RAD_FILE}" ]]; then
    echo "ERROR: container file not found at ${MODEL_DIR}/${RAD_FILE}. Run ./scripts/download_model.sh first."
    exit 1
fi

CONFIG_DIR="${PROJECT_DIR}/cache/config"
TUNE_DIR="${PROJECT_DIR}/cache/tune"
mkdir -p "${CONFIG_DIR}" "${TUNE_DIR}"
cat > "${CONFIG_DIR}/radiance.yaml" <<EOF
server:
  host: "0.0.0.0"
  port: 8000
models:
  ${MODEL_ALIAS}:
    model: /models/${RAD_FILE}
    override-chat-template: /models/${TEMPLATE_FILE}
    tp: 1
    mm-max-patches: ${MM_MAX_PATCHES}
    embedding-placement: ${EMBEDDING_PLACEMENT}
    kv-cache-dtype: ${KV_CACHE_DTYPE}
    max-model-len: ${MAX_MODEL_LEN}
    max-num-seqs: ${MAX_NUM_SEQS}
    max-num-batched-tokens: ${MAX_NUM_BATCHED_TOKENS}
    num-speculative-tokens: ${NUM_SPECULATIVE_TOKENS}
    draft-window: ${DRAFT_WINDOW}
    reasoning-effort: high
    reasoning-effort-map:
      none: low
      minimal: low
      max: xhigh
EOF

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

echo "==> ${IMAGE} | ${RAD_FILE} | max_len=${MAX_MODEL_LEN} | kv=${KV_CACHE_DTYPE} | dflash2_spec=${NUM_SPECULATIVE_TOKENS} | mm_patches=${MM_MAX_PATCHES} | port=${HOST_PORT}"
exec docker run "${DOCKER_MODE[@]}" \
    --name "${CONTAINER_NAME}" \
    --device /dev/kfd --device /dev/dri \
    --group-add 44 --group-add "${RENDER_GID}" \
    --ulimit memlock=-1 \
    --security-opt seccomp=unconfined \
    -p "${HOST_BIND}:${HOST_PORT}:8000" \
    -v "${MODEL_DIR}:/models:ro" \
    -v "${CONFIG_DIR}:/config:ro" \
    -v "${TUNE_DIR}:/opt/radiance/share/radiance/tune:ro" \
    "${IMAGE}" --config /config/radiance.yaml "${@}"
