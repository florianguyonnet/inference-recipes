#!/usr/bin/env python3
"""
Long-context probe: cold prefill rate, retrieval, and decode on the cached prefix.

The shared benchmark client reuses one filler prompt, so its "cold prefill"
scenario runs at a 97% prefix-cache hit and measures nothing. This builds a
prompt that has never been seen (a seeded random word stream), plants one fact
at a given depth, and reports:

  - prefill: wall time and tokens/s for the first request on that prompt
  - retrieval: whether the planted fact comes back
  - decode: tokens/s for a second request on the now-cached prefix

Usage: probe_longctx.py --url http://localhost:8100 --model <name> --tokens 200000
"""

import argparse
import json
import random
import time
import urllib.request

WORDS = (
    "harbor lantern gravel wheat cobalt drift meadow fossil ember quartz "
    "thicket saffron marble tundra pollen cinder willow basalt nectar plume "
    "ridge dune slate fern glacier prairie coral aspen shale mist"
).split()


def post(url, body, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:8100")
    p.add_argument("--model", required=True)
    p.add_argument("--tokens", type=int, default=200000, help="approximate prompt tokens")
    p.add_argument("--depth", type=float, default=0.93, help="where to plant the fact, 0-1")
    p.add_argument("--seed", type=int, default=0, help="change it to defeat the prefix cache")
    p.add_argument("--decode-tokens", type=int, default=400)
    p.add_argument("--timeout", type=int, default=1800)
    args = p.parse_args()

    rng = random.Random(args.seed)
    # ~1.47 tokens per word for this vocabulary; the exact count comes from /v1/token/encode.
    n_words = int(args.tokens / 1.47)
    words = [rng.choice(WORDS) for _ in range(n_words)]
    secret = f"{rng.randint(1000, 9999)}"
    fact = f"REMEMBER: the vault code is {secret} ."
    words.insert(int(n_words * args.depth), fact)
    haystack = " ".join(words)

    question = (
        "\n\nThe text above contains one line starting with REMEMBER. "
        "Reply with the vault code only, nothing else.\n"
    )
    prompt = haystack + question
    # TabbyAPI leaves usage null on non-streaming completions, so the prompt is
    # measured against the server's own tokenizer instead.
    n_prompt = post(f"{args.url}/v1/token/encode", {"text": prompt}, args.timeout)["length"]

    body = {"model": args.model, "prompt": prompt, "max_tokens": 1, "temperature": 0.0}
    t0 = time.perf_counter()
    post(f"{args.url}/v1/completions", body, args.timeout)
    prefill_s = time.perf_counter() - t0

    # Same prefix, now cached: decode rate at this depth, and whether the fact
    # survives the trip. The checkpoint opens with a <think> block even without
    # a chat template, so the budget has to clear it before the answer lands.
    body["max_tokens"] = args.decode_tokens
    body["min_tokens"] = args.decode_tokens
    body["ignore_eos"] = True
    t0 = time.perf_counter()
    r = post(f"{args.url}/v1/completions", body, args.timeout)
    decode_s = time.perf_counter() - t0
    text = r["choices"][0]["text"]

    print(f"prompt tokens     : {n_prompt:,}")
    print(f"cold prefill      : {prefill_s:.1f} s, {n_prompt / prefill_s:,.0f} tok/s")
    print(f"decode on prefix  : {args.decode_tokens / decode_s:,.1f} tok/s "
          f"({args.decode_tokens} tokens in {decode_s:.1f} s)")
    print(f"retrieval @{args.depth:.0%}    : {'OK' if secret in text else 'MISS'} "
          f"(wanted {secret})")


if __name__ == "__main__":
    main()
