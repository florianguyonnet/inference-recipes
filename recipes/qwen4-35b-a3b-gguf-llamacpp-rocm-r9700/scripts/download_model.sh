#!/usr/bin/env bash
set -euo pipefail

# Download Qwen4-35B-A3B GGUF weights (+ optional engram override and mmproj)
# into cache/models/ via a throwaway container, so the host needs no Python deps.
#
# Usage:
#   ./scripts/download_model.sh              # uses .env
#   ./scripts/download_model.sh UD-IQ4_XS    # override quant

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-llamacpp-rocm-r9700:local}"
HF_REPO_ID="${HF_REPO_ID:-unsloth/Qwen4-35B-A3B-GGUF}"
QUANT="${1:-${QUANT:-UD-Q4_K_XL}}"
ENGRAM_PREC="${ENGRAM_PREC:-}"
ENABLE_VISION="${ENABLE_VISION:-0}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-BF16.gguf}"
DEST="${PROJECT_DIR}/cache/models/Qwen4-35B-A3B-GGUF"

mkdir -p "${DEST}"

ALLOW_JSON="[\"${QUANT}/*\"]"
IGNORE_JSON="[]"

if [[ -n "${ENGRAM_PREC}" ]]; then
    ALLOW_JSON="[\"${QUANT}/*\", \"engram/Qwen4-35B-A3B-engram-${ENGRAM_PREC}.gguf_file\"]"
    IGNORE_JSON="[\"${QUANT}/*-00002-of-00002.gguf\"]"
fi

if [[ "${ENABLE_VISION}" == "1" ]]; then
    ALLOW_JSON="${ALLOW_JSON%]}, \"${MMPROJ_FILE}\"]"
fi

echo "==> Downloading ${HF_REPO_ID} | quant=${QUANT} | engram=${ENGRAM_PREC:-bundled} | vision=${ENABLE_VISION}"
echo "    dest: ${DEST}"

DOCKER_ENV=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    DOCKER_ENV+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

docker run --rm \
    "${DOCKER_ENV[@]}" \
    -v "${DEST}:/models" \
    --entrypoint python3 "${IMAGE}" -c "
import os
from huggingface_hub import snapshot_download

allow = ${ALLOW_JSON}
ignore = ${IGNORE_JSON}
snapshot_download(
    repo_id='${HF_REPO_ID}',
    local_dir='/models',
    allow_patterns=allow,
    ignore_patterns=ignore or None,
    token=os.environ.get('HF_TOKEN') or None,
)
"

echo "==> Downloaded files:"
ls -lh "${DEST}/${QUANT}"
if [[ -n "${ENGRAM_PREC}" ]]; then
    ls -lh "${DEST}/engram"
fi
if [[ "${ENABLE_VISION}" == "1" ]]; then
    ls -lh "${DEST}/${MMPROJ_FILE}"
fi
