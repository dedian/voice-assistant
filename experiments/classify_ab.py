#!/usr/bin/env python3
"""Routing-classifier accuracy harness (HISTORY — the classifier was removed
from chat.py in 2026-12; this harness keeps the retired prompt + logic for
reruns). Checks how well the HARD/EASY classifier routes a balanced set of
questions, and times the routing latency. Run: .venv/bin/python classify_ab.py
Results saved to classify_ab_results.json.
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

import requests

BASE = "http://localhost:8001/v1"
MODEL = "gemma4-12b-gguf"
# The retired HARD/EASY routing prompt (inlined here; the standalone
# classifier_prompt.txt file was removed 2026-12).
PROMPT = """\
You are a routing classifier for a voice assistant.

Step 1 — route the question:
- HARD if it needs multi-step reasoning: multiple arithmetic operations, compound or percent calculations, unit conversions, multi-part logic — any problem where a careless step gives a wrong number.
- EASY if it is a single direct fact or one trivial operation.
- When unsure, choose HARD.

Step 2 — format your reply:
- If EASY: reply with exactly one line: EASY
- If HARD: reply with exactly two lines. Line 1 is HARD. Line 2 is a short, natural thing you'd say as you start — 5 to 7 words, matched to the specific kind of problem: arithmetic ("Let me work through that math."), logic ("Let me think the steps through."), converting units ("Let me do that conversion."), or figuring out a number ("Let me figure that out."). Pick the one that fits the problem. No markdown, no quotes, no exclamation marks.
"""

# Questions that should route EASY (direct fact / trivial op).
EASY = [
    "What is 2 plus 2?",
    "What's the capital of France?",
    "How many minutes are in a day?",
    "What color is the sky on a clear day?",
    "What's 10 divided by 2?",
    "Who wrote Hamlet?",
    "What's the boiling point of water in Celsius?",
    "How many legs does a spider have?",
    "What's 7 times 3?",
    "Is the moon a planet?",
]
# Questions that should route HARD (multi-step / compound / conversion).
HARD = [
    "What is 15 times 4 plus 20, divided by 10?",
    "If I invest $50,000 at 7% annual return for 10 years, how much do I have?",
    "A 20% discount on a $45 item, then 8% tax — what's the final price?",
    "How many seconds are in a week?",
    "If a car goes 60 mph for 2.5 hours, how far does it travel?",
    "A pipe fills a pool in 3 hours, a drain empties it in 5 hours. How long to fill with both open?",
    "Convert 3 kilometers to miles.",
    "If 3 workers build 3 widgets in 3 minutes, how long for 100 workers to build 100 widgets?",
    "What's 17 times 23, plus 5 times 6?",
    "If a shirt is $80 and it's 25% off, then there's a 10% coupon, what do I pay?",
]


def classify(q):
    """Returns (route, phrase) — same logic as chat.py's classify()."""
    body = {"model": MODEL,
            "messages": [{"role": "system", "content": PROMPT},
                          {"role": "user", "content": q}],
            "stream": False, "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 40}
    r = requests.post(f"{BASE}/chat/completions", json=body, timeout=15)
    out = r.json()["choices"][0]["message"]["content"] or ""
    lines = [ln.strip() for ln in out.strip().splitlines() if ln.strip()]
    if not lines or "HARD" not in lines[0].upper():
        return "EASY", None
    phrase = lines[1] if len(lines) > 1 else None
    if phrase and len(phrase.split()) > 10:  # same guard as chat.py
        phrase = None
    return "HARD", phrase


def main():
    for _ in range(2):  # warm the model
        classify("warm up")
    rows = []
    for q, exp in [(q, "EASY") for q in EASY] + [(q, "HARD") for q in HARD]:
        t0 = time.time()
        pred, phrase = classify(q)
        dt = time.time() - t0
        rows.append({"q": q, "expected": exp, "pred": pred, "phrase": phrase,
                     "ok": pred == exp, "lat": round(dt, 3)})
    n_ok = sum(r["ok"] for r in rows)
    n = len(rows)
    easy_ok = sum(r["ok"] for r in rows if r["expected"] == "EASY")
    hard_ok = sum(r["ok"] for r in rows if r["expected"] == "HARD")
    lats = [r["lat"] for r in rows]

    print(f"Router accuracy: {n_ok}/{n} ({n_ok / n:.0%})\n")
    print(f"{'':<3}{'EXP':<6}{'PRED':<6}{'LAT':>7}  Q  (phrase for HARD)")
    for r in rows:
        mark = "  " if r["ok"] else "✗ "
        phrase = f"   → {r['phrase']}" if r["phrase"] else ""
        print(f"{mark}{r['expected']:<6}{r['pred']:<6}{r['lat']:>7.3f}  {r['q']}{phrase}")
    print(f"\nEASY routed right: {easy_ok}/{len(EASY)}   (false-HARD = over-think, the safe error)")
    print(f"HARD routed right: {hard_ok}/{len(HARD)}   (false-EASY = under-think, the costly error)")
    print(f"Latency: avg {sum(lats) / len(lats):.3f}s, max {max(lats):.3f}s")

    with open(RESULTS / "classify_ab_results.json", "w") as f:
        json.dump({"n_ok": n_ok, "n": n, "easy_ok": easy_ok, "hard_ok": hard_ok,
                   "rows": rows}, f, indent=2)
    print("\nSaved to classify_ab_results.json")


if __name__ == "__main__":
    main()
