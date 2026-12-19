#!/usr/bin/env bash
set -euo pipefail

# Wait for llama-server /health and run the shared warmup + code-512 + prefill-4.8k + tool-call smoke check.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [[ -f "${PROJECT_DIR}/.env" ]]; then
    while IFS='=' read -r k v; do
        [[ -z "${k}" || "${k}" =~ ^[[:space:]]*# ]] && continue
        k="${k//[[:space:]]/}"
        if [[ -z "${!k+x}" ]]; then
            export "${k}=${v}"
        fi
    done < "${PROJECT_DIR}/.env"
fi

HOST_PORT="${HOST_PORT:-8000}"
MODEL_ALIAS="${MODEL_ALIAS:-Muse-Glimmer-1.5-30B}"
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

python3 - "${URL}" "${MODEL_ALIAS}" <<'PY'
import json, sys, time, urllib.request

URL, MODEL = sys.argv[1], sys.argv[2]

def call(label, messages, max_tokens=256, tools=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.loads(r.read().decode())
    dt = time.perf_counter() - t0
    t = d.get("timings", {})
    u = d.get("usage", {})
    msg = d["choices"][0]["message"]
    acc = ""
    if t.get("draft_n"):
        acc = f" | dflash={t.get('draft_n_accepted')}/{t.get('draft_n')} ({100*t['draft_n_accepted']/t['draft_n']:.1f}%)"
    print(f"[{label}] prompt={u.get('prompt_tokens')} tok | gen={u.get('completion_tokens')} tok | prefill={t.get('prompt_per_second',0):.1f} t/s | decode={t.get('predicted_per_second',0):.1f} t/s{acc} | wall={dt:.2f}s")
    if tools:
        print(f"    tool_calls={msg.get('tool_calls')}")
    else:
        c = (msg.get("content") or "").strip().replace("\n", " ")
        rtxt = (msg.get("reasoning_content") or "").strip().replace("\n", " ")
        print(f"    out: {(c or '[thinking] '+rtxt)[:130]}")

call("warmup", [{"role": "user", "content": "Reply with a single word: ready."}], max_tokens=64)
call("code-512", [{"role": "user", "content": "Write a complete, clean Python LRU cache class using a doubly linked list and dict with get/put in O(1), no comments."}], max_tokens=512)

filler = " ".join([f"Section {i}: The quick brown fox analyzes distributed systems latency, throughput, and memory hierarchy across GPUs and NVMe storage." for i in range(180)])
call("prefill-4.8k", [{"role": "user", "content": f"Read the text below and answer with just the highest section number mentioned.\n\n{filler}"}], max_tokens=128)

tools = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }
}]
call("tool-call", [{"role": "user", "content": "What is the weather in Paris right now?"}], max_tokens=256, tools=tools)
PY

echo "==> VRAM usage:"
rocm-smi --showmeminfo vram 2>/dev/null | grep -E "VRAM Total" || true
echo "==> Host RAM:"
free -h
