#!/usr/bin/env bash
set -euo pipefail

# Download muse15-u5.rad + muse15.jinja from Hugging Face into cache/models/
# with resume support (-C -) using the curl bundled in stilldeadcode/radiance.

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
HF_REPO_ID="${HF_REPO_ID:-Tangenius/Muse-Glimmer-1.5-30B-U5-DFlash2-Radiance}"
RAD_FILE="${1:-${RAD_FILE:-muse15-u5.rad}}"
TEMPLATE_FILE="${TEMPLATE_FILE:-muse15.jinja}"
DEST="${PROJECT_DIR}/cache/models"

mkdir -p "${DEST}"

CURL_AUTH=()
if [[ -n "${HF_TOKEN:-}" ]]; then
    CURL_AUTH+=(-H "Authorization: Bearer ${HF_TOKEN}")
fi

echo "==> Downloading ${HF_REPO_ID}/${TEMPLATE_FILE}"
docker run --rm \
    -v "${DEST}:/models" \
    --entrypoint curl "${IMAGE}" \
    -fSL "${CURL_AUTH[@]}" -o "/models/${TEMPLATE_FILE}" \
    "https://huggingface.co/${HF_REPO_ID}/resolve/main/${TEMPLATE_FILE}"

echo "==> Downloading ${HF_REPO_ID}/${RAD_FILE} (~25.7 GiB)"
docker run --rm \
    -v "${DEST}:/models" \
    --entrypoint curl "${IMAGE}" \
    -fSL -C - --progress-bar "${CURL_AUTH[@]}" -o "/models/${RAD_FILE}" \
    "https://huggingface.co/${HF_REPO_ID}/resolve/main/${RAD_FILE}"

echo "==> Done:"
ls -lh "${DEST}/${TEMPLATE_FILE}" "${DEST}/${RAD_FILE}"
