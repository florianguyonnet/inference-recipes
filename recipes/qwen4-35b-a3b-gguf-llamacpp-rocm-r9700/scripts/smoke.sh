#!/usr/bin/env bash
set -euo pipefail

# Wait for llama-server /health, run a warmup + timed decode smoke check,
# and print VRAM usage.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    # shellcheck source=/dev/null
    set -a; source "${PROJECT_DIR}/.env"; set +a
fi

HOST_PORT="${HOST_PORT:-8000}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}"
URL="http://127.0.0.1:${HOST_PORT}"

echo "==> Waiting for ${URL}/health ..."
for i in $(seq 1 120); do
    if curl -fsS "${URL}/health" 2>/dev/null | grep -q '"ok"'; then
        echo "==> Server ready (${i}s)"
        break
    fi
    if (( i == 120 )); then
        echo "ERROR: server did not become ready within 120s"
        exit 1
    fi
    sleep 1
done

run_req() {
    local label="$1"
    local prompt="$2"
    local max_tokens="$3"
    python3 - "${URL}" "${MODEL_ALIAS}" "${label}" "${prompt}" "${max_tokens}" <<'PY'
import json, sys, time, urllib.request

url, model, label, prompt, max_tokens = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
payload = {
    "model": model,
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "temperature": 0.0,
}
req = urllib.request.Request(
    f"{url}/v1/chat/completions",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=300) as resp:
    data = json.loads(resp.read().decode())
dt = time.perf_counter() - t0
usage = data.get("usage", {})
timings = data.get("timings", {})
msg = data["choices"][0]["message"]
content = (msg.get("content") or "").strip().replace("\n", " ")
reasoning = (msg.get("reasoning_content") or "").strip().replace("\n", " ")
preview = content[:140] if content else f"[thinking] {reasoning[:130]}"
pp_tps = timings.get("prompt_per_second")
tg_tps = timings.get("predicted_per_second")
draft_n = timings.get("draft_n")
draft_acc = timings.get("draft_n_accepted")
print(f"[{label}] wall={dt:.2f}s | prompt_tok={usage.get('prompt_tokens')} | comp_tok={usage.get('completion_tokens')}")
if pp_tps is not None and tg_tps is not None:
    extra = f" | mtp_acc={draft_acc}/{draft_n} ({100*draft_acc/draft_n:.1f}%)" if draft_n else ""
    print(f"    prefill={pp_tps:.1f} tok/s | decode={tg_tps:.1f} tok/s{extra}")
print(f"    reply: {preview}")
PY
}

run_req "warmup" "Reply with a single word: ready." 64
run_req "timed" "Write a concise Python implementation of merge sort with type annotations and explain its time and space complexity." 384

echo "==> VRAM usage:"
rocm-smi --showmeminfo vram 2>/dev/null | grep -E "VRAM Total" || true
