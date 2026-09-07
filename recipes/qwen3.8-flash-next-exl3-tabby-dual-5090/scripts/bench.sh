#!/usr/bin/env bash
set -euo pipefail

# Speed suite against the running server, same client and scenarios as the vLLM
# and SGLang recipes so the numbers are comparable.
#
# TabbyAPI exposes no Prometheus endpoint, so MTP acceptance is not read from a
# counter here: it is printed per request in the server log
# (docker logs tabby-exl3 | grep -i accept).
#
# Usage: ./scripts/bench.sh [label]     Results: results/<label>/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TOOLS_DIR="$(cd "${PROJECT_DIR}/../../tools" && pwd)"
ENV_PORT="${TABBY_PORT:-}"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-tabby-exl3:local}"
PORT="${ENV_PORT:-${TABBY_PORT:-8100}}"
URL="http://localhost:${PORT}"
MODEL="${MODEL_FOLDER:-Qwen3.8-Flash-Next-3.05bpw}"
LABEL="${1:-exl3}"
OUT="${PROJECT_DIR}/results/${LABEL}"
mkdir -p "${OUT}"

if ! curl -fsS --max-time 5 "${URL}/health" >/dev/null 2>&1; then
    echo "ERROR: no healthy server on ${URL}. Run scripts/start.sh first."
    exit 1
fi

# bench <name> <input-len> <output-len> <n-requests> <concurrency>
bench() {
    local name="$1" ilen="$2" olen="$3" n="$4" c="$5"
    echo "==> [${LABEL}] ${name}"
    docker run --rm --network host -v "${TOOLS_DIR}:/tools:ro" \
        --entrypoint python3 "${IMAGE}" /tools/benchmark_agent.py \
        --url "${URL}" --model "${MODEL}" --input-lens "${ilen}" \
        --output-len "${olen}" --num-requests "${n}" --concurrency "${c}" \
        | tee "${OUT}/${name}.txt"
}

bench prefill-32k-cold 32000 64 1 1
bench solo-2k 2048 256 3 1
bench solo-8k 8192 256 3 1
for c in 2 4 8; do
    bench "par${c}-8k" 8192 256 "${c}" "${c}"
done

echo "==> Done. Results in ${OUT}/"
