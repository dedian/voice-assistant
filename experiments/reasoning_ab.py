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
import time
from datetime import date

import requests

BASE = "http://localhost:8001/v1"
NOREASON = "gemma4-12b-gguf-noreasoning"
REASON = "gemma4-12b-gguf"

SYSTEM = open(f"{_root}/system_prompt.txt").read().strip() + f"\n\nToday is {date.today().strftime('%A, %B %d, %Y')}."

# (category, question, [acceptable answer substrings], [wrong-answer substrings])
STANDARD_QUESTIONS = [
    ("easy", "What is the capital of Australia?", ["canberra"], ["sydney"]),
    ("easy", "How many days are in a leap year?", ["366"], []),
    ("math", "A train leaves station A at 60 mph. At the same time another leaves station B, 100 miles away, heading straight toward A at 40 mph. How long until they meet?",
            ["1 hour", "one hour", "60 minutes", "1.0 hour"], []),
    ("math", "I have 3 apples. I buy 2 more, give away 1, then double what I have left. How many apples do I have?",
            ["8"], []),
    ("logic", "All bloops are razzles. All razzles are lazzles. Are all bloops definitely lazzles?",
            ["yes", "yeah", "definitely lazzles", "they have to be"], ["they are not", "not all"]),
    ("logic", "Sally has 3 brothers. Each of her brothers has 2 sisters. How many sisters does Sally have?",
            ["1 sister", "one sister", "just one", " only one"], []),
]

# Genuinely hard: cognitive-reflection style. Fast one-shot answering tends to
# give the intuitive-but-wrong answer; working it through gets it right.
HARD_QUESTIONS = [
    ("rate", "It takes 5 machines 5 minutes to make 5 widgets. How long does it take 100 machines to make 100 widgets?",
            ["5 minutes", "5 min", "five minutes", "5 minute"], ["100 minutes", "100 min", "20 minutes"]),
    ("arith", "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost?",
            ["5 cents", "$0.05", "0.05", "five cents", "5c"], ["10 cents", "$0.10", "0.10", "10c"]),
    ("age", "When I was 8 years old, my sister was half my age. I am 40 now. How old is my sister?",
            ["36"], ["20"]),
    ("chain", "Start with 7 times 8. Add 15. Subtract 6. Divide by 5. Square the result. What number do you end up with?",
            ["169"], ["196", "144"]),
    ("deduce", "Anna, Ben, and Cara each own exactly one pet: a cat, a dog, and a bird. Anna does not own the cat. Ben owns the bird. Who owns the cat?",
            ["cara"], ["anna", "ben"]),  # bad judged on first sentence only (see correct())
    ("trick", "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
            ["9"], ["8"]),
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
    # "good" may appear anywhere; "bad" only disqualifies if it's in the
    # CONCLUSION (first sentence) — explanations legitimately reference the
    # other options ("Since Ben has the bird and Anna doesn't..." is fine).
    import re
    a = answer.strip().lower()
    first = re.split(r"(?<=[.!?])\s+", a, maxsplit=1)[0]
    if any(b in first for b in bad):
        return False
    return any(g in a for g in good)


def run_model(model: str, questions: list, label: str, warmed: dict) -> list[dict]:
    # warm/swap: one throwaway call so the model is resident before we time
    if not warmed.get(model):
        t0 = time.time()
        stream_once(model, "Reply with just: ok")
        print(f"\n=== {model}  (swap/load {time.time()-t0:.1f}s) ===")
        warmed[model] = True
    else:
        print(f"\n=== {model}  (already loaded) ===")
    out = []
    for cat, q, good, bad in questions:
        ans, think, ttft, total = stream_once(model, q)
        ok = correct(ans, good, bad)
        row = {"model": model, "set": label, "cat": cat, "q": q, "answer": ans.strip(),
               "think_chars": think, "ttft_answer": ttft, "total": total, "correct": ok}
        out.append(row)
        flag = "OK " if ok else "MISS"
        think_s = f" think={think}ch" if think else ""
        print(f"  [{flag}] {cat:5} ttft={ttft:5.2f}s total={total:5.2f}s{think_s}")
        print(f"          {ans.strip()[:100]}")
    return out


def main():
    warmed = {}
    rows = []
    for label, qs in (("standard", STANDARD_QUESTIONS), ("hard", HARD_QUESTIONS)):
        for model in (NOREASON, REASON):
            rows += run_model(model, qs, label, warmed)
    with open(RESULTS / "reasoning_ab_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    def agg(rs):
        n = len(rs)
        ttfts = [r["ttft_answer"] for r in rs if r["ttft_answer"] is not None]
        return (sum(r["correct"] for r in rs) / n * 100,
                sum(ttfts) / len(ttfts) if ttfts else 0,
                sum(r["total"] for r in rs) / n)

    print("\n" + "=" * 66)
    print(f"{'set':10}{'model':26}{'correct':>10}{'avg ttft':>12}{'avg total':>12}")
    for label in ("standard", "hard"):
        for name in (NOREASON, REASON):
            rs = [r for r in rows if r["set"] == label and r["model"] == name]
            if not rs:
                continue
            c, t, tot = agg(rs)
            short = name.replace("gemma4-12b-gguf", "gemma4-12b")
            print(f"{label:10}{short:26}{c:9.0f}%{t:11.2f}s{tot:11.2f}s")
    print("\nsaved reasoning_ab_results.json")


if __name__ == "__main__":
    main()
