#!/usr/bin/env bash
set -euo pipefail

# Build the vLLM image: commit-pinned vLLM base + Mistral NemoChonk fork +
# SM120 (PR #7) and dual-5090 FP8/MTP patches.
# Usage: ./scripts/build.sh [--pull]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-vllm-nemochonk:local}"
echo "==> Building ${IMAGE} from ${PROJECT_DIR}/Dockerfile"
docker build "$@" -t "${IMAGE}" -f "${PROJECT_DIR}/Dockerfile" "${PROJECT_DIR}"
echo "==> Built ${IMAGE}"
