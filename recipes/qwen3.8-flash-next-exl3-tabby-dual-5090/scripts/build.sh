#!/usr/bin/env bash
set -euo pipefail

# Build the TabbyAPI + ExLlamaV3 image. ~10 min on a cold cache (torch cu130).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-tabby-exl3:local}"
echo "==> Building ${IMAGE}"
docker build ${TABBY_REF:+--build-arg TABBY_REF="${TABBY_REF}"} \
    -t "${IMAGE}" "${PROJECT_DIR}"
echo "==> Built ${IMAGE}"
