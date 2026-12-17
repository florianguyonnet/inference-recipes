#!/usr/bin/env bash
set -euo pipefail

# Pre-download the official checkpoint into HF_HOME through the built image.
# (Optional: start.sh calls this automatically if no cached snapshot exists.)
# Usage: ./scripts/download_model.sh [repo_id]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-vllm-nemochonk:local}"
HOST_HF="${HF_HOME:-${PROJECT_DIR}/cache/huggingface}"
REPO_ID="${1:-${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}}"
mkdir -p "${HOST_HF}"

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: image ${IMAGE} not found. Run ./scripts/build.sh first."
    exit 1
fi

echo "==> Downloading ${REPO_ID} into ${HOST_HF}..."
docker run --rm \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e HF_XET_HIGH_PERFORMANCE=1 \
    -v "${HOST_HF}:/root/.cache/huggingface" \
    --entrypoint python3 \
    "${IMAGE}" \
    -c "from huggingface_hub import snapshot_download; print(snapshot_download('${REPO_ID}'))"

echo "==> Model ready under ${HOST_HF}/hub/"
