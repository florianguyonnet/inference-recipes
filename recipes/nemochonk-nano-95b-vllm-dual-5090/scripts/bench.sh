#!/usr/bin/env bash
set -euo pipefail

# Speed suite against the running server using the shared tools/benchmark_agent.py
# client and vLLM's spec-decode counters for MTP acceptance length.
#
# Usage: ./scripts/bench.sh [label]
# Results: results/<label>/

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
TOOLS_DIR="$(cd "${PROJECT_DIR}/../../tools" && pwd)"
ENV_PORT="${VLLM_PORT:-}"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

IMAGE="${IMAGE:-vllm-nemochonk:local}"
PORT="${ENV_PORT:-${VLLM_PORT:-8000}}"
URL="http://localhost:${PORT}"
MODEL="${SERVED_MODEL_NAME:-NemoChonk-Nano-95B-A7B-Preview}"
LABEL="${1:-nano-256k-mtp1}"
OUT="${PROJECT_DIR}/results/${LABEL}"
mkdir -p "${OUT}"

if ! curl -fsS --max-time 5 "${URL}/health" >/dev/null 2>&1; then
    echo "ERROR: no healthy server on ${URL}. Run ./scripts/start.sh first."
    exit 1
fi

counters() {
    curl -fsS --max-time 10 "${URL}/metrics" 2>/dev/null | awk '
        /^vllm:spec_decode_num_accepted_tokens_total/ {a += $2}
        /^vllm:spec_decode_num_drafts_total/          {d += $2}
        END {printf "%d %d\n", a, d}'
}

bench() {
    local name="$1" ilen="$2" olen="$3" n="$4" c="$5" before after
    echo "==> [${LABEL}] ${name}"
    before="$(counters)"
    docker run --rm --network host -v "${TOOLS_DIR}:/tools:ro" \
        --entrypoint python3 "${IMAGE}" /tools/benchmark_agent.py \
        --url "${URL}" --model "${MODEL}" --input-lens "${ilen}" \
        --output-len "${olen}" --num-requests "${n}" --concurrency "${c}" \
        | tee "${OUT}/${name}.txt"
    after="$(counters)"
    python3 - "${before}" "${after}" <<'PY' | tee -a "${OUT}/${name}.txt"
import sys
a0, d0 = map(int, sys.argv[1].split())
a1, d1 = map(int, sys.argv[2].split())
if d1 > d0:
    print(f"  acceptance length: {(a1 - a0) / (d1 - d0) + 1:.2f} tokens/verify "
          f"({d1 - d0} drafts)")
else:
    print("  acceptance length: n/a (no drafter)")
PY
}

bench prefill-32k-cold 32000 64 1 1
bench solo-2k 2048 256 3 1
bench solo-8k 8192 256 3 1
for c in 2 4 8 16; do
    bench "par${c}-8k" 8192 256 "${c}" "${c}"
done

echo "==> Done. Results in ${OUT}/"
