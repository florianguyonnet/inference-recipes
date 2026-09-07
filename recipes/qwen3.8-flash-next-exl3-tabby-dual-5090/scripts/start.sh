#!/usr/bin/env bash
set -euo pipefail

# Start TabbyAPI + ExLlamaV3 serving one EXL3 quant of Qwen3.8-Flash-Next.
#
# Usage: ./scripts/start.sh [profile.env]   (default: profiles/3.05bpw-400k.env)
# Config layers: .env -> profile (the profile wins). Build first: ./scripts/build.sh
#
# Every knob goes on the command line: TabbyAPI derives one CLI flag per config
# field, so there is no config.yml to keep in sync with the profiles.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

PROFILE="${1:-profiles/3.05bpw-400k.env}"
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

IMAGE="${IMAGE:-tabby-exl3:local}"
NAME="${CONTAINER_NAME:-tabby-exl3}"
PORT="${TABBY_PORT:-8100}"
MODELS_DIR="${MODELS_DIR:-${PROJECT_DIR}/cache/models}"
FOLDER="${MODEL_FOLDER:-Qwen3.8-Flash-Next-3.05bpw}"

if ! docker image inspect "${IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: image ${IMAGE} not found. Run ./scripts/build.sh first."
    exit 1
fi
if [[ ! -d "${MODELS_DIR}/${FOLDER}" ]]; then
    echo "ERROR: ${MODELS_DIR}/${FOLDER} not found. Run ./scripts/download_model.sh first."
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

# This box also runs a serving vLLM. Refuse to fight it for the cards.
if [[ "${FORCE:-0}" != "1" ]]; then
    BUSY="$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | head -4)"
    if [[ -n "${BUSY}" ]]; then
        echo "ERROR: the GPUs are already in use:"
        echo "${BUSY}" | sed 's/^/       /'
        echo "       stop that server first (or FORCE=1 to try anyway)."
        exit 1
    fi
fi

ARGS=(
    main.py
    --host "${TABBY_HOST:-0.0.0.0}"
    --port "${PORT}"
    --disable-auth "${DISABLE_AUTH:-true}"
    --model-dir /app/models
    --model-name "${FOLDER}"
    --max-seq-len "${MAX_SEQ_LEN:-409600}"
    --cache-size "${CACHE_SIZE:-${MAX_SEQ_LEN:-409600}}"
    --cache-mode "${CACHE_MODE:-8,8}"
    --chunk-size "${CHUNK_SIZE:-2048}"
    --max-batch-size "${MAX_BATCH_SIZE:-4}"
    --vision "${VISION:-true}"
    --vision-offload "${VISION_OFFLOAD:-false}"
    # The checkpoint emits <think> blocks and <tool_call><function=…> calls;
    # without these two the server hands both back as plain content.
    --reasoning "${REASONING:-true}"
    --tool-format "${TOOL_FORMAT:-qwen3_coder}"
    --ngram-ram "${NGRAM_RAM:-false}"
    --draft-mode "${DRAFT_MODE:-mtp}"
)
# Only pass the split knobs when set: they are mutually exclusive, and passing
# an empty value still overrides the default.
[[ -n "${GPU_SPLIT:-}" ]]              && ARGS+=(--gpu-split ${GPU_SPLIT})              || :
[[ -n "${AUTOSPLIT_RESERVE:-}" ]]      && ARGS+=(--autosplit-reserve ${AUTOSPLIT_RESERVE}) || :
[[ -n "${CPU_MOE_SPLIT_EXPERTS:-}" ]]  && ARGS+=(--cpu-moe-split-experts "${CPU_MOE_SPLIT_EXPERTS}")   || :
[[ -n "${CPU_MOE_OFFLOAD_LAYERS:-}" ]] && ARGS+=(--cpu-moe-offload-layers "${CPU_MOE_OFFLOAD_LAYERS}") || :
[[ -n "${CPU_MOE_THREADS:-}" ]]        && ARGS+=(--cpu-moe-threads "${CPU_MOE_THREADS}")               || :
[[ -n "${DRAFT_NUM_TOKENS:-}" ]]       && ARGS+=(--draft-num-tokens "${DRAFT_NUM_TOKENS}")             || :
if [[ -n "${EXTRA_FLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    ARGS+=(${EXTRA_FLAGS})
fi

echo "==> Starting ${NAME}: ${FOLDER}, ${MAX_SEQ_LEN:-409600} ctx, cache ${CACHE_MODE:-8,8}, draft ${DRAFT_MODE:-mtp} on :${PORT}"
docker run -d \
    --name "${NAME}" \
    --network host \
    --ipc host \
    --restart "${RESTART_POLICY:-no}" \
    --health-cmd "python3 -c \"import urllib.request; urllib.request.urlopen('http://localhost:${PORT}/health', timeout=5)\"" \
    --health-interval 30s \
    --health-timeout 10s \
    --health-start-period 20m \
    --health-retries 3 \
    --gpus "${GPUS:-all}" \
    -e CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}" \
    -e HF_TOKEN="${HF_TOKEN:-}" \
    -e EXL3_MOE_CPU_THREADS="${CPU_MOE_THREADS:-}" \
    -e PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    -e TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.0}" \
    -v "${MODELS_DIR}:/app/models" \
    -v "${PROJECT_DIR}/cache/triton:/root/.triton" \
    "${IMAGE}" "${ARGS[@]}" \
    >/dev/null

echo "==> Waiting for http://localhost:${PORT}/health ..."
echo "    (follow with: docker logs -f ${NAME})"
# Cold load reads 36-68 GB of weights off the disk; 20 min is not generous.
for _ in $(seq 1 240); do
    if ! docker ps --format '{{.Names}}' | grep -qx "${NAME}"; then
        echo "ERROR: container died during startup. Last log lines:"
        docker logs --tail 40 "${NAME}" 2>&1
        exit 1
    fi
    if curl -fsS --max-time 5 "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        echo "==> Server is UP on :${PORT} (model: ${FOLDER})"
        # One request before traffic: the gated-delta-net Triton kernels JIT on
        # first use, and the n-gram table has no page cache behind it yet.
        curl -fsS --max-time 300 "http://localhost:${PORT}/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d "{\"model\":\"${FOLDER}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say OK.\"}],\"max_tokens\":16}" \
            >/dev/null 2>&1 || true
        exit 0
    fi
    sleep 5
done
echo "ERROR: server did not become healthy within 20 min"
docker logs --tail 40 "${NAME}" 2>&1
exit 1
