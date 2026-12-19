#!/usr/bin/env bash
set -euo pipefail

# Download official Meta Muse-Glimmer-1.5-30B QAD INT4 GGUF + DFlash-2 drafter
# (+ optional vision mmproj) into cache/models/ via a throwaway container.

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
HF_REPO_ID="${HF_REPO_ID:-meta-models/Muse-Glimmer-1.5-30B-GGUF}"
MODEL_FILE="${MODEL_FILE:-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
DRAFT_FILE="${DRAFT_FILE:-dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf}"
MMPROJ_FILE="${MMPROJ_FILE:-mmproj-Muse-Glimmer-1.5-30B-INT4.gguf}"
ENABLE_VISION="${ENABLE_VISION:-1}"
DEST="${PROJECT_DIR}/cache/models/Muse-Glimmer-1.5-30B-GGUF"

mkdir -p "${DEST}"

ALLOW_JSON="[\"${MODEL_FILE}\", \"${DRAFT_FILE}\"]"
if [[ "${ENABLE_VISION}" == "1" ]]; then
    ALLOW_JSON="[\"${MODEL_FILE}\", \"${DRAFT_FILE}\", \"${MMPROJ_FILE}\"]"
fi

echo "==> Downloading ${HF_REPO_ID} (vision=${ENABLE_VISION})"
echo "    dest: ${DEST}"

DOCKER_ENV=(-e "HF_XET_HIGH_PERFORMANCE=1")
if [[ -n "${HF_TOKEN:-}" ]]; then
    DOCKER_ENV+=(-e "HF_TOKEN=${HF_TOKEN}")
fi

docker run --rm \
    "${DOCKER_ENV[@]}" \
    -v "${DEST}:/models" \
    --entrypoint python3 "${IMAGE}" -c "
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id='${HF_REPO_ID}',
    local_dir='/models',
    allow_patterns=${ALLOW_JSON},
    token=os.environ.get('HF_TOKEN') or None,
)
"

echo "==> Downloaded files:"
ls -lh "${DEST}"
