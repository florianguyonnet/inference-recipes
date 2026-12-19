#!/usr/bin/env bash
set -euo pipefail

# Build the llama.cpp ROCm 10.2 (gfx1201) Docker image.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-llamacpp-rocm-r9700:local}"

if [[ ! -f "${PROJECT_DIR}/amdgpu.gpg" ]]; then
    echo "ERROR: ${PROJECT_DIR}/amdgpu.gpg missing. Copy it from /etc/apt/keyrings/amdgpu.gpg."
    exit 1
fi

echo "==> Building ${IMAGE}"
docker build -t "${IMAGE}" "${PROJECT_DIR}" "${@}"
echo "==> Built ${IMAGE}"
