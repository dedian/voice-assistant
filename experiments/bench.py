#!/usr/bin/env python3
"""Benchmark a system prompt against the local LLM.

Usage: python3 bench.py [prompt_file]   (default: system_prompt.txt)

Streams responses to measure time-to-first-token (TTFT) and total latency.
"""
# --- experiments bootstrap: repo root for core imports (tools/stt), data dirs ---
import sys as _sys, pathlib as _pl
_root = str(_pl.Path(__file__).resolve().parents[1])   # voice-assistant/
_here = _pl.Path(__file__).resolve().parent            # experiments/
if _root not in _sys.path:
    _sys.path.insert(0, _root)
DATA = _here / "data"
RESULTS = _here / "results"
PROMPT_VERSIONS = _here / "prompt_versions"
# --- end bootstrap ---

import json
import sys
import time
from datetime import date

import requests

BASE = "http://localhost:8001/v1"
MODEL = "gemma4-12b-gguf-noreasoning"


def build_system(base: str) -> str:
    """Append the current date so the model can answer date questions."""
    today = date.today().strftime("%A, %B %d, %Y")
    return f"{base}\n\nToday is {today}."

TEST_QUESTIONS = [
    "What's the capital of France?",
    "How do I boil an egg?",
    "What's 17 times 24?",
    "Tell me a joke.",
    "What language is Python named after?",
    "Is it better to run in the morning or evening?",
]


def ask_with_messages(messages):
    t0 = time.time()
    r = requests.post(
        f"{BASE}/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "stream": True,
            "max_tokens": 200,
            "temperature": 0.3,
        },
        stream=True,
        timeout=120,
    )
    r.raise_for_status()
    first = None
    parts = []
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode()
        if not line.startswith("data: "):
            continue
        data = line[6:]
        if data.strip() == "[DONE]":
            break
        delta = json.loads(data).get("choices", [{}])[0].get("delta", {})
        if delta.get("content"):
            if first is None:
                first = time.time()
            parts.append(delta["content"])
    total = time.time() - t0
    return "".join(parts), (first - t0 if first else total), total


def ask(system: str, user_msg: str):
    return ask_with_messages(
        [{"role": "system", "content": system}, {"role": "user", "content": user_msg}]
    )


def main():
    prompt_file = sys.argv[1] if len(sys.argv) > 1 else f"{_root}/system_prompt.txt"
    system = build_system(open(prompt_file).read().strip())
    print(f"System prompt ({prompt_file}, {len(system)} chars):\n---\n{system}\n---\n")

    print(f"{'question':<45} {'ttft(s)':>8} {'total(s)':>9}  response")
    print("-" * 100)
    ttfts, totals = [], []
    for q in TEST_QUESTIONS:
        try:
            resp, ttft, total = ask(system, q)
        except Exception as e:
            print(f"{q:<45} ERROR: {e}")
            continue
        ttfts.append(ttft)
        totals.append(total)
        resp_short = resp.replace("\n", " ")[:60]
        print(f"{q:<45} {ttft:>8.2f} {total:>9.2f}  {resp_short}")

    if ttfts:
        print("-" * 100)
        print(
            f"{'AVG':<45} {sum(ttfts)/len(ttfts):>8.2f} {sum(totals)/len(totals):>9.2f}"
        )


if __name__ == "__main__":
    main()
