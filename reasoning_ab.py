#!/usr/bin/env python3
"""A/B: reasoning vs no-reasoning gemma4-12b for the voice assistant.

The question: does reasoning improve answer quality enough to justify the
time-to-first-audible-token it adds in a spoken conversation?

Both variants get the SAME system prompt (v3.1, date-injected). For each
question we measure:
  - ttft_answer: seconds from request to the FIRST answer (content) token —
    this is how long the user waits before audio starts. The reasoning model
    emits its thinking as reasoning_content first; we don't count that.
  - total: seconds to [DONE]
  - think_chars: how much it thought (reasoning model only)
  - correct: objective check (expected substring present in the final answer)

Models are grouped (all of A, then all of B) so each is loaded once and
per-question latency is clean; the swap/load cost is reported separately.

Usage:  .venv/bin/python reasoning_ab.py
"""
import json
import time
from datetime import date

import requests

BASE = "http://localhost:8001/v1"
NOREASON = "gemma4-12b-gguf-noreasoning"
REASON = "gemma4-12b-gguf"

SYSTEM = open("system_prompt.txt").read().strip() + f"\n\nToday is {date.today().strftime('%A, %B %d, %Y')}."

# (category, question, [acceptable answer substrings], [wrong-answer substrings])
QUESTIONS = [
    ("easy", "What is the capital of Australia?", ["canberra"], ["sydney"]),
    ("easy", "How many days are in a leap year?", ["366"], []),
    ("math", "A train leaves station A at 60 mph. At the same time another leaves station B, 100 miles away, heading straight toward A at 40 mph. How long until they meet?",
            ["1 hour", "one hour", "60 minutes", "1.0 hour"], []),
    ("math", "I have 3 apples. I buy 2 more, give away 1, then double what I have left. How many apples do I have?",
            ["8"], []),
    ("logic", "All bloops are razzles. All razzles are lazzles. Are all bloops definitely lazzles?", ["yes"], ["no, "]),
    ("logic", "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?",
            ["1 sister", "one sister", "just one", " only one"], []),
]


def stream_once(model: str, question: str):
    """Returns (answer, think_chars, ttft_answer, total)."""
    t0 = time.time()
    ttft = None
    ans, think = [], 0
    r = requests.post(
        f"{BASE}/chat/completions",
        json={"model": model, "stream": True, "temperature": 0.3,
              "messages": [{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": question}]},
        stream=True, timeout=180,
    )
    r.raise_for_status()
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode()
        if not line.startswith("data: "):
            continue
        d = line[6:]
        if d.strip() == "[DONE]":
            break
        delta = json.loads(d).get("choices", [{}])[0].get("delta", {})
        rc = delta.get("reasoning_content")
        if rc:
            think += len(rc)
        c = delta.get("content")
        if c:
            if ttft is None:
                ttft = time.time() - t0
            ans.append(c)
    return "".join(ans), think, ttft, time.time() - t0


def correct(answer: str, good, bad) -> bool:
    a = answer.lower()
    if any(b in a for b in bad):
        return False
    return any(g in a for g in good)


def run_model(model: str) -> list[dict]:
    # warm/swap: one throwaway call so the model is resident before we time
    t0 = time.time()
    stream_once(model, "Reply with just: ok")
    swap = time.time() - t0
    print(f"\n=== {model}  (swap/load {swap:.1f}s) ===")
    out = []
    for cat, q, good, bad in QUESTIONS:
        ans, think, ttft, total = stream_once(model, q)
        ok = correct(ans, good, bad)
        row = {"model": model, "cat": cat, "q": q, "answer": ans.strip(),
               "think_chars": think, "ttft_answer": ttft, "total": total, "correct": ok}
        out.append(row)
        flag = "OK " if ok else "MISS"
        think_s = f" think={think}ch" if think else ""
        print(f"  [{flag}] {cat:5} ttft={ttft:5.2f}s total={total:5.2f}s{think_s}")
        print(f"          {ans.strip()[:100]}")
    return out


def main():
    a = run_model(NOREASON)
    b = run_model(REASON)
    rows = a + b
    with open("reasoning_ab_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    def agg(rs):
        n = len(rs)
        ttfts = [r["ttft_answer"] for r in rs if r["ttft_answer"] is not None]
        return (sum(r["correct"] for r in rs) / n * 100,
                sum(ttfts) / len(ttfts) if ttfts else 0,
                sum(r["total"] for r in rs) / n)

    print("\n" + "=" * 60)
    print(f"{'':22}{'correct%':>10}{'avg ttft':>12}{'avg total':>12}")
    for name, rs in ((NOREASON, a), (REASON, b)):
        c, t, tot = agg(rs)
        print(f"{name:22}{c:9.0f}%{t:11.2f}s{tot:11.2f}s")
    print("\nsaved reasoning_ab_results.json")


if __name__ == "__main__":
    main()
