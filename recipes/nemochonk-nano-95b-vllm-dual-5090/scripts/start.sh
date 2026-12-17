#!/usr/bin/env bash
set -euo pipefail

# Start the vLLM server (Docker) for Mistral 5 Nano (NemoChonk-95B-A7B-Preview).
#
# Usage: ./scripts/start.sh [profile.env]   (default: profiles/nano-256k-mtp1.env)
# Config layers: .env -> profile (profile wins).
# Build the image first: ./scripts/build.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

PROFILE="${1:-profiles/nano-256k-mtp1.env}"
if [[ -f "${PROFILE}" ]]; then
    :
elif [[ -f "${PROJECT_DIR}/${PROFILE}" ]]; then
    PROFILE="${PROJECT_DIR}/${PROFILE}"
else
    echo "ERROR: profile not found: ${1:-<default>}"
    exit 1
fi
echo "==> Loading profile ${PROFILE}"
# shellcheck source=/dev/null
set -a; source "${PROFILE}"; set +a

IMAGE="${IMAGE:-vllm-nemochonk:local}"
NAME="${CONTAINER_NAME:-vllm-nemochonk}"
HOST_HF="${HF_HOME:-${PROJECT_DIR}/cache/huggingface}"
PORT="${VLLM_PORT:-8000}"
REPO_ID="${HF_REPO_ID:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
SERVED_NAME="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B-A7B-Preview}"
mkdir -p "${HOST_HF}"

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: image ${IMAGE} not found. Run ./scripts/build.sh first."
    exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "${NAME}"; then
    if docker ps --format '{{.Names}}' | grep -qx "${NAME}"; then
        echo "Container ${NAME} is already running."
        exit 0
    fi
    echo "==> Removing stopped container ${NAME}"
    docker rm "${NAME}" >/dev/null
fi

# Guard against launching while another server holds the GPUs (FORCE=1 overrides).
if [[ "${FORCE:-0}" != "1" ]]; then
    BUSY="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | head -4)"
    if [[ -n "${BUSY}" ]]; then
        echo "ERROR: the GPUs are already in use:"
        echo "${BUSY}" | sed 's/^/       /'
        echo "       stop that server first (or FORCE=1 to try anyway)."
        exit 1
    fi
fi

# Mistral's fp8_scales.py inspects local consolidated*.safetensors files directly,
# so resolve the cached snapshot path (downloading it first if absent).
if [[ -n "${MODEL_DIR:-}" ]]; then
    MODEL_PATH="${MODEL_DIR}"
else
    CACHE_SLUG="models--${REPO_ID//\//--}"
    SNAP_HOST="$(ls -1dt "${HOST_HF}/hub/${CACHE_SLUG}/snapshots/"* 2>/dev/null | head -n 1 || true)"
    if [[ -z "${SNAP_HOST}" ]]; then
        "${SCRIPT_DIR}/download_model.sh" "${REPO_ID}"
        SNAP_HOST="$(ls -1dt "${HOST_HF}/hub/${CACHE_SLUG}/snapshots/"* 2>/dev/null | head -n 1 || true)"
    fi
    if [[ -z "${SNAP_HOST}" ]]; then
        echo "ERROR: cached snapshot not found under ${HOST_HF}/hub/${CACHE_SLUG}/snapshots/"
        exit 1
    fi
    MODEL_PATH="/root/.cache/huggingface/hub/${CACHE_SLUG}/snapshots/$(basename "${SNAP_HOST}")"
fi

ARGS=(
    serve "${MODEL_PATH}"
    --served-model-name "${SERVED_NAME}"
    --host "${VLLM_HOST:-0.0.0.0}"
    --port "${PORT}"
    --tokenizer-mode mistral
    --config-format mistral
    --load-format mistral
    --tensor-parallel-size "${TENSOR_PARALLEL_SIZE:-2}"
    --max-model-len "${MAX_MODEL_LEN:-262144}"
    --max-num-seqs "${MAX_NUM_SEQS:-8}"
    --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-1024}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.965}"
    --no-enable-extensible-kv-cache
    --enable-prefix-caching
    --reasoning-parser mistral
    --tool-call-parser mistral
    --enable-auto-tool-choice
)

if [[ -n "${COMPILATION_CONFIG:-}" ]]; then
    ARGS+=(--compilation-config "${COMPILATION_CONFIG}")
fi

if [[ "${LANGUAGE_MODEL_ONLY:-1}" == "1" ]]; then
    ARGS+=(--language-model-only)
fi

MTP="${MTP_TOKENS:-1}"
if [[ "${MTP}" != "0" ]]; then
    ARGS+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}")
fi

if [[ -n "${EXTRA_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    ARGS+=(${EXTRA_FLAGS})
fi

echo "==> Starting ${NAME} (${IMAGE}) TP=${TENSOR_PARALLEL_SIZE:-2} ctx=${MAX_MODEL_LEN:-262144} MTP=${MTP} on :${PORT}"
docker run -d \
    --name "${NAME}" \
    --network host \
    --ipc host \
    --restart "${RESTART_POLICY:-no}" \
    --health-cmd "python3 -c \"import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health', timeout=5)\"" \
    --health-interval 30s \
    --health-timeout 10s \
    --health-start-period 10m \
    --health-retries 3 \
    --gpus "${GPUS:-all}" \
    -e HF_HOME=/root/.cache/huggingface \
    -e HF_XET_HIGH_PERFORMANCE=1 \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
    -e NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" \
    -e VLLM_SKIP_P2P_CHECK="${VLLM_SKIP_P2P_CHECK:-1}" \
    -e VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL="${VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL:-0}" \
    -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    -e TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
    -e NEMO_ONLINE_FP8_TRUNK="${NEMO_ONLINE_FP8_TRUNK:-1}" \
    -e NEMO_ONLINE_FP8_HEAD="${NEMO_ONLINE_FP8_HEAD:-1}" \
    -e MAX_JOBS="${MAX_JOBS:-4}" \
    -v "${HOST_HF}:/root/.cache/huggingface" \
    "${IMAGE}" \
    "${ARGS[@]}" \
    >/dev/null

# Warm up Triton sparse-MQA kernels (>2048 tokens) and batched decode paths so
# JIT compilation does not land as a latency spike on the first real request.
warmup() {
    local filler payload i
    filler="$(printf 'The quick brown fox jumps over the lazy dog. %.0s' $(seq 1 350))"
    payload="$(printf '{"model":"%s","messages":[{"role":"user","content":"%s Reply with OK."}],"max_tokens":16,"temperature":1.0,"top_p":1.0,"min_p":0.005,"reasoning_effort":"low"}' \
        "${SERVED_NAME}" "${filler}")"
    echo "==> Warming up (4 batched requests, >2k context for sparse-MQA JIT)..."
    for i in 1 2 3 4; do
        curl -fsS --max-time 180 "http://localhost:${PORT}/v1/chat/completions" \
            -H 'Content-Type: application/json' -d "${payload}" >/dev/null 2>&1 &
    done
    wait
}

echo "==> Container started. Waiting for http://localhost:${PORT}/health ..."
echo "    (follow with: docker logs -f ${NAME})"
for i in $(seq 1 240); do
    ST="$(docker inspect --format '{{.State.Status}} {{.RestartCount}}' "${NAME}" 2>/dev/null || echo "missing 0")"
    STATUS="${ST%% *}"
    RESTARTS="${ST##* }"
    if [[ "${STATUS}" != "running" || "${RESTARTS}" -gt 0 ]]; then
        echo "ERROR: container failed during startup (${ST}). Last log lines:"
        docker logs --tail 50 "${NAME}" 2>&1
        exit 1
    fi
    if curl -fsS --max-time 5 "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        echo "==> Server is UP on :${PORT} (model: ${SERVED_NAME})"
        warmup
        exit 0
    fi
    sleep 5
done
echo "ERROR: server did not become healthy within 20 min"
docker logs --tail 50 "${NAME}" 2>&1
exit 1
