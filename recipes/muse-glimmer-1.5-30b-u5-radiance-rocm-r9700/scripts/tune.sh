#!/usr/bin/env bash
set -euo pipefail

# Auto-tune Radiance libr4d kernels for muse15-u5.rad shapes on the local R9700.
# Writes the .tune cache into cache/tune/ (automatically mounted by start.sh).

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
RAD_FILE="${RAD_FILE:-muse15-u5.rad}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-524288}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
KV_CACHE_DTYPE="${KV_CACHE_DTYPE:-i8}"
NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-15}"

MODEL_DIR="${PROJECT_DIR}/cache/models"
TUNE_DIR="${PROJECT_DIR}/cache/tune"
mkdir -p "${TUNE_DIR}"

RENDER_GID=$(getent group render | cut -d: -f3 || true)
RENDER_GID="${RENDER_GID:-991}"

USED=$(rocm-smi --showmeminfo vram 2>/dev/null | awk '/VRAM Total Used/ {u += $NF} END {print u+0}')
if (( USED > 512 * 1024 * 1024 )) && [[ "${FORCE:-0}" != "1" ]]; then
    echo "ERROR: GPU is busy ($(numfmt --to=iec "${USED}")B). Stop running servers first."
    exit 1
fi

echo "==> Running rad-tune for ${RAD_FILE} -> ${TUNE_DIR}"
exec docker run --rm \
    --device /dev/kfd --device /dev/dri \
    --group-add 44 --group-add "${RENDER_GID}" \
    --ulimit memlock=-1 \
    --security-opt seccomp=unconfined \
    -v "${MODEL_DIR}:/models:ro" \
    -v "${TUNE_DIR}:/opt/radiance/share/radiance/tune" \
    --entrypoint rad-tune "${IMAGE}" \
    -m "/models/${RAD_FILE}" \
    --tp 1 \
    --kv-cache-dtype "${KV_CACHE_DTYPE}" \
    --max-ctx "${MAX_MODEL_LEN}" \
    --max-seqs "${MAX_NUM_SEQS}" \
    --max-tok "${MAX_NUM_BATCHED_TOKENS}" \
    --num-speculative-tokens "${NUM_SPECULATIVE_TOKENS}" \
    "${@}"
