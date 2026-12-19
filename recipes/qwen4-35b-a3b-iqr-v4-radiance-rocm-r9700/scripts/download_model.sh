#!/usr/bin/env bash
set -euo pipefail

# Download a Qwen4-35B-A3B .rad container from Hugging Face into cache/models/
# with resume support (-C -) using the curl bundled in stilldeadcode/radiance.
#
# Usage:
#   ./scripts/download_model.sh                                    # uses .env
#   ./scripts/download_model.sh qwen4-35b-a3b-iq5r-v4-df2-1215.rad # override file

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
HF_REPO_ID="${HF_REPO_ID:-StillDeadcode/qwen4-35b-a3b-iqr-v4}"
RAD_FILE="${1:-${RAD_FILE:-qwen4-35b-a3b-iq4r-v4-df2-1215.rad}}"
DEST="${PROJECT_DIR}/cache/models"
URL="https://huggingface.co/${HF_REPO_ID}/resolve/main/${RAD_FILE}"

mkdir -p "${DEST}"

echo "==> Downloading ${HF_REPO_ID}/${RAD_FILE}"
echo "    dest: ${DEST}/${RAD_FILE}"

CURL_ARGS=(-fSL -C - --progress-bar -o "/models/${RAD_FILE}")
if [[ -n "${HF_TOKEN:-}" ]]; then
    CURL_ARGS+=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

docker run --rm \
    -v "${DEST}:/models" \
    --entrypoint curl "${IMAGE}" "${CURL_ARGS[@]}" "${URL}"

echo "==> Done:"
ls -lh "${DEST}/${RAD_FILE}"
