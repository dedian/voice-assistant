"""Clean raw-speed test: identical medium prompts, concise system, thinking
suppressed on BOTH (gemma enable_thinking=False, gpt-oss reasoning_effort=minimal).
Isolates generation speed + clean ttft, no thinking/verbosity confound.
"""
import json
import time

import requests

BASE = "http://localhost:8001/v1"
SYS = "Answer concisely in two to three sentences. No lists, no markdown."
PROMPTS = [
    "Explain briefly what photosynthesis is.",
    "Describe the water cycle in a few sentences.",
    "What are the main causes of climate change? Be brief.",
    "Explain how a spark-ignition car engine works in two sentences.",
    "What is the difference between a virus and a bacterium? Briefly.",
]


def measure(model, extra, prompt):
    payload = {"model": model, "stream": True,
               "stream_options": {"include_usage": True},
               "messages": [{"role": "system", "content": SYS},
                            {"role": "user", "content": prompt}]}
    if extra:
        payload.update(extra)
    t0 = time.time()
    ttft = None
    ntok = 0
    r = requests.post(f"{BASE}/chat/completions", json=payload, stream=True,
                      timeout=120)
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode()
        if line.startswith("data: "):
            line = line[6:]
        if line == "[DONE]":
            break
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        usage = obj.get("usage")
        if usage and usage.get("completion_tokens"):
            ntok = usage["completion_tokens"]
        c = (obj.get("choices") or [{}])[0].get("delta", {}).get("content")
        if c and ttft is None:
            ttft = time.time() - t0
    total = time.time() - t0
    return ttft, total, ntok


def main():
    configs = [
        ("gemma4-12b-gguf", {"chat_template_kwargs": {"enable_thinking": False}}, "gemma4-12b  think=OFF"),
        ("gpt-oss-20b-gguf", {"reasoning_effort": "minimal"}, "gpt-oss-20b  reason=min"),
    ]
    for model, _, _ in configs:
        measure(model, {}, "Reply with just: ok")
    print(f"{'config':26}{'ttft':>8}{'total':>8}{'tok/s':>8}{'tok/ans':>8}")
    for model, extra, label in configs:
        ttfts, totals, toks = [], [], []
        for p in PROMPTS:
            ttft, total, ntok = measure(model, extra, p)
            ttfts.append(ttft); totals.append(total); toks.append(ntok)
        tps = sum(toks) / sum(totals) if sum(totals) else 0
        n = len(PROMPTS)
        print(f"{label:26}{sum(ttfts)/n:>7.2f}s{sum(totals)/n:>7.2f}s"
              f"{tps:>8.1f}{sum(toks)/n:>8.0f}")


if __name__ == "__main__":
    main()
