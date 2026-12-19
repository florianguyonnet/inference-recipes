#!/usr/bin/env bash
set -euo pipefail

# Wait for Radiance API readiness, run the same code + 4.8k prefill + tool-call
# protocol used on llama.cpp, and print VRAM / RAM usage.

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
MODEL_ALIAS="${MODEL_ALIAS:-Qwen4-35B-A3B}"
URL="http://127.0.0.1:${HOST_PORT}"

echo "==> Waiting for ${URL}/v1/models ..."
for i in $(seq 1 120); do
    if curl -fsS "${URL}/v1/models" 2>/dev/null | grep -q "${MODEL_ALIAS}"; then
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

def stream_call(label, messages, max_tokens=256, tools=None):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{URL}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    content_parts = []
    reasoning_parts = []
    tool_calls = []
    usage = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            c = delta.get("content")
            r = delta.get("reasoning_content") or delta.get("reasoning")
            tc = delta.get("tool_calls")
            if (c or r or tc) and t_first is None:
                t_first = time.perf_counter()
            if c:
                content_parts.append(c)
            if r:
                reasoning_parts.append(r)
            if tc:
                tool_calls.extend(tc)
    t_end = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_t = (t_end - t_first) if (t_first and t_end > t_first) else max(t_end - t0, 1e-6)
    ptok = usage.get("prompt_tokens", 0)
    ctok = usage.get("completion_tokens", 0)
    pp_tps = ptok / ttft if ttft > 0 else 0.0
    tg_tps = max(ctok - 1, 1) / gen_t if ctok > 0 else 0.0
    print(f"[{label}] prompt={ptok} tok | gen={ctok} tok | TTFT={ttft:.2f}s (~{pp_tps:.0f} pp t/s) | decode={tg_tps:.1f} t/s | wall={t_end-t0:.2f}s")
    if tools:
        print(f"    tool_calls={tool_calls}")
    else:
        out = "".join(content_parts).strip().replace("\n", " ")
        reas = "".join(reasoning_parts).strip().replace("\n", " ")
        print(f"    out: {(out or '[thinking] '+reas)[:130]}")

stream_call("warmup", [{"role": "user", "content": "Reply with a single word: ready."}], max_tokens=64)
stream_call("code-512", [{"role": "user", "content": "Write a complete, clean Python LRU cache class using a doubly linked list and dict with get/put in O(1), no comments."}], max_tokens=512)

filler = " ".join([f"Section {i}: The quick brown fox analyzes distributed systems latency, throughput, and memory hierarchy across GPUs and NVMe storage." for i in range(180)])
stream_call("prefill-4.8k", [{"role": "user", "content": f"Read the text below and answer with just the highest section number mentioned.\n\n{filler}"}], max_tokens=128)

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
stream_call("tool-call", [{"role": "user", "content": "What is the weather in Paris right now?"}], max_tokens=256, tools=tools)
PY

echo "==> VRAM usage:"
rocm-smi --showmeminfo vram 2>/dev/null | grep -E "VRAM Total" || true
echo "==> Host RAM:"
free -h
