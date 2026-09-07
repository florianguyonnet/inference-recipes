#!/usr/bin/env bash
set -euo pipefail

# Pull one quant branch into cache/models/<folder>. TabbyAPI's own downloader is
# used so the layout is the flat directory ExLlamaV3 expects, not the HF hub
# cache: the n-gram table is read with plain file handles at inference time.
#
# Usage: ./scripts/download_model.sh [revision] [folder]
#   ./scripts/download_model.sh                          # from .env / profile
#   ./scripts/download_model.sh 4.05bpw_h6_ng6 Qwen3.8-Flash-Next-4.05bpw

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-tabby-exl3:local}"
REPO="${HF_REPO_ID:-turboderp/Qwen3.8-Flash-Next-exl3}"
REV="${1:-${REVISION:-3.05bpw_h5_ng5}}"
FOLDER="${2:-${MODEL_FOLDER:-Qwen3.8-Flash-Next-${REV%%_*}}}"
MODELS_DIR="${MODELS_DIR:-${PROJECT_DIR}/cache/models}"
mkdir -p "${MODELS_DIR}"

# 63-108 GB per branch. Refuse early rather than half-way through.
NEED_GB="${NEED_GB:-120}"
FREE_GB="$(/usr/bin/df -BG --output=avail "${MODELS_DIR}" | tail -1 | tr -dc '0-9')"
if (( FREE_GB < NEED_GB )); then
    echo "ERROR: ${FREE_GB} GB free under ${MODELS_DIR}, want ${NEED_GB} GB for ${REV}."
    echo "       Delete another quant under cache/models/ or set NEED_GB lower."
    exit 1
fi

echo "==> Downloading ${REPO}@${REV} -> ${MODELS_DIR}/${FOLDER}"
docker run --rm \
    -v "${MODELS_DIR}:/app/models" \
    "${IMAGE}" main.py download "${REPO}" \
        --revision "${REV}" --folder-name "${FOLDER}" \
        ${HF_TOKEN:+--token "${HF_TOKEN}"}

/usr/bin/du -sh "${MODELS_DIR}/${FOLDER}"
