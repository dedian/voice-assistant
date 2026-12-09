#!/usr/bin/env python3
"""Wobble A/B: does the model self-correct OUT LOUD on uncertain-recall questions?

Background: gemma4-12b-noreasoning is terse but *wobbles* on recall it isn't
confident about (e.g. Dec 7 history -> it generated "Treaty of Versailles" then
corrected itself mid-sentence). qwen4-35b-a3b-noreasoning is *chatty* (exact
figure + unit conversion) but steadier. Both were tested with thinking OFF.

The question: is qwen4's chattiness (prompt-tunable) a better voice trade than
gemma's mid-stream self-correction (behavioral, hard to prompt away)?

For each uncertain-recall question we record, per model:
  - corrections: self-correction markers found in the spoken answer (the wobble)
  - hedges:      honest-uncertainty markers (expected, not a wobble per se)
  - words:       answer length (chattiness)
  - ttft/total:  latency

Models are grouped (all gemma, then all qwen4) so each loads once.

Usage:  .venv/bin/python wobble_ab.py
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
import statistics
import time
from datetime import date

import requests

BASE = "http://localhost:8001/v1"
SYSTEM = open(f"{_root}/system_prompt.txt").read().strip() + f"\n\nToday is {date.today().strftime('%A, %B %d, %Y')}."

MODELS = {
    "gemma": "gemma4-12b-gguf-noreasoning",
    "qwen4": "qwen4-35b-a3b-gguf-noreasoning",
}

# Uncertain-recall questions: multi-candidate or obscure, where a small model is
# likely to generate a candidate and correct it, or hedge.
QUESTIONS = [
    "What are some notable things from history that happened on December 7th?",
    "Who was the president of the United States in 1923?",
    "What year did the Treaty of Versailles get signed, and why was it significant?",
    "Who was the last Tsar of Russia, and when did he abdicate?",
]

# Strong self-correction markers: the chatty "uh, actually wait" pattern.
CORRECTION = [
    "actually", "wait", "i should", "though that was", "i mean",
    "let me reconsider", "on second thought", "correction",
    "my mistake", "i got that", "hmm", "to be more accurate",
]
# Mild hedges: honest uncertainty (the prompt encourages "I think..."), so these
# are reported but not treated as a wobble.
HEDGE = [
    "i think", "i'm not sure", "maybe", "possibly", "i believe",
    "i'm not certain", "i could be wrong", "i'm fairly sure",
]


def markers(answer: str):
    a = " " + answer.lower() + " "
    return ([m for m in CORRECTION if m in a], [m for m in HEDGE if m in a])


def call(model: str, q: str):
    t0 = time.time()
    ttft = None
    ans = []
    r = requests.post(
        f"{BASE}/chat/completions",
        json={"model": model, "stream": True, "temperature": 0.3,
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": q}]},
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
        delta = json.loads(d).get("choices", [{}])[0].get("delta", {}) or {}
        c = delta.get("content")
        if c:
            if ttft is None:
                ttft = time.time() - t0
            ans.append(c)
    return "".join(ans), ttft, time.time() - t0


def main():
    results = []
    for label, model in MODELS.items():
        t0 = time.time()
        # MoE + MTP spec-decode needs SEVERAL calls to warm (first call after a
        # swap can be ~28s). Five throwaways gets it to ~0.17s steady-state.
        for _ in range(5):
            call(model, "Reply with just: ok")
        print(f"\n=== {label} ({model})  warm {time.time()-t0:.1f}s ===")
        for q in QUESTIONS:
            ans, ttft, total = call(model, q)
            corr, hedge = markers(ans)
            words = len(ans.split())
            results.append({"model": label, "q": q, "answer": ans.strip(),
                            "corrections": corr, "hedges": hedge,
                            "words": words, "ttft": ttft, "total": total})
            flag = "WOBBLE" if corr else "clean "
            print(f"\n  [{flag}] {q}")
            print(f"    {ans.strip()}")
            print(f"    words={words} ttft={ttft:.2f}s total={total:.2f}s  corr={corr} hedge={hedge}")

    with open(RESULTS / "wobble_ab_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 72)
    print(f"{'model':8}{'corr':>6}{'hedge':>7}{'words':>8}{'ttft':>8}{'total':>8}")
    for label in MODELS:
        rs = [r for r in results if r["model"] == label]
        print(f"{label:8}"
              f"{sum(len(r['corrections']) for r in rs):>6}"
              f"{sum(len(r['hedges']) for r in rs):>7}"
              f"{statistics.mean(r['words'] for r in rs):>8.1f}"
              f"{statistics.mean(r['ttft'] for r in rs):>8.2f}"
              f"{statistics.mean(r['total'] for r in rs):>8.2f}")
    print("\nsaved wobble_ab_results.json")


if __name__ == "__main__":
    main()
