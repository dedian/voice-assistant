#!/usr/bin/env python3
"""Verbosity A/B: does the tightened v5 prompt keep simple answers short while
still expanding on explicit detail-asks, compared to v4?

Two question sets:
  SIMPLE  — expect 1-2 sentences (short). Over-expansion here is the bug.
  DETAIL  — explicitly ask for more ("why", "explain", "tell me about").
            Expansion is expected; we check the model still does it.

Measures completion-token count per answer (exact, from API usage) and prints a
per-question side-by-side plus per-category averages. Run on the chattiest model
(qwen4) since it's the one that second-guessed the old soft trigger.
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

import argparse
import json
import sys
import urllib.request

BASE = "http://localhost:8001/v1"
MODEL = "qwen4-35b-a3b-gguf-noreasoning"
TEMP = 0.3  # overridden by --temp

SIMPLE = [
    "What is the capital of France?",
    "How many legs does a spider have?",
    "Who wrote Hamlet?",
    "What is the boiling point of water?",
    "How many days are in a week?",
    "What is the largest ocean?",
    "Is a tomato a fruit?",
    "How many sides does a hexagon have?",
]

DETAIL = [
    "Why is the sky blue?",
    "Explain how a car engine works, briefly.",
    "Why do we dream?",
    "Tell me a bit about the Roman Empire.",
    "Why is chocolate bad for dogs?",
    "Explain what gravity is.",
]


def ask(system: str, user: str) -> tuple[str, int]:
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "temperature": TEMP,
        "stream": False,
    }).encode()
    req = urllib.request.Request(f"{BASE}/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        obj = json.loads(r.read())
    return obj["choices"][0]["message"]["content"].strip(), obj["usage"]["completion_tokens"]


def run(prompt_file: str) -> dict:
    system = open(prompt_file).read().strip()
    out = {}
    for cat, qs in (("simple", SIMPLE), ("detail", DETAIL)):
        for q in qs:
            a, n = ask(system, q)
            out[(cat, q)] = (n, a)
            print(f"  [{cat:6}] {n:3} tok  {q}")
    return out


def summarize(results: dict):
    print()
    print(f"{'question':46}{'v4':>6}{'v5':>6}")
    print("-" * 60)
    for cat in ("simple", "detail"):
        for q in (SIMPLE if cat == "simple" else DETAIL):
            v4 = results["v4"][(cat, q)][0]
            v5 = results["v5"][(cat, q)][0]
            print(f"{q[:46]:46}{v4:>6}{v5:>6}")
    print("-" * 60)
    for cat in ("simple", "detail"):
        v4 = [results["v4"][(cat, q)][0] for q in (SIMPLE if cat == "simple" else DETAIL)]
        v5 = [results["v5"][(cat, q)][0] for q in (SIMPLE if cat == "simple" else DETAIL)]
        print(f"{cat:46} {sum(v4)//len(v4):>6}{sum(v5)//len(v5):>6}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v4", default=str(PROMPT_VERSIONS / "system_prompt_v4.txt"))
    ap.add_argument("--v5", default=str(PROMPT_VERSIONS / "system_prompt_v5.txt"))
    ap.add_argument("--temp", type=float, default=0.3)
    args = ap.parse_args()
    global TEMP
    TEMP = args.temp

    results = {}
    for tag, f in (("v4", args.v4), ("v5", args.v5)):
        print(f"\n=== {tag} ({f}) ===")
        results[tag] = run(f)
    summarize(results)


if __name__ == "__main__":
    main()
