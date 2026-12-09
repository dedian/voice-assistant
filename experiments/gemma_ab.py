#!/usr/bin/env python3
"""A/B: gemma4-12b vs gemma4-26b-a4b (MoE) — is the bigger MoE a better voice brain?

Both run with thinking OFF (enable_thinking: false) for an apples-to-apples
noreasoning comparison, matching how the voice assistant runs by default.

Per model we measure:
  1. Accuracy  — the 42-question factual set (reused from model_ab.py).
  2. Terseness — avg tokens/answer (voice: shorter is better).
  3. Speed     — ttft, total, tok/s.
  4. Wobble    — self-correction / hedge markers on uncertain-recall questions
                 (reused from wobble_ab.py).

Usage:  .venv/bin/python gemma_ab.py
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

from model_ab import KNOWLEDGE, KNOWLEDGE_HARD, correct
from wobble_ab import QUESTIONS as WOBBLE_QS, markers as wobble_markers

BASE = "http://localhost:8001/v1"

# Neutral short prompt for the factual set (matches model_ab.py).
SYSTEM_FACTS = ("Answer the question directly and concisely, in one or two "
                "sentences. No lists, no markdown, no preamble.")
# Real voice prompt for the wobble set (matches wobble_ab.py).
SYSTEM_WOBBLE = (open(f"{_root}/system_prompt.txt").read().strip()
                 + f"\n\nToday is {date.today().strftime('%A, %B %d, %Y')}.")

# Both from the same family, both with thinking off. The 12b's -gguf entry
# accepts enable_thinking:false (same GGUF as the -noreasoning entry).
MODELS = {
    "gemma4-12b": "gemma4-12b-gguf",
    "gemma4-26b-a4b": "gemma4-26b-a4b-gguf",
}

TIER = [("common", KNOWLEDGE), ("harder", KNOWLEDGE_HARD)]


def ask(model, system, q, temp=None, max_retries=5):
    """Returns (answer, ttft, total, completion_tokens). Retries on 5xx."""
    last_err = None
    for attempt in range(max_retries):
        t0 = time.time()
        ttft, ans, ntok = None, [], 0
        try:
            payload = {
                "model": model, "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": q}],
            }
            if temp is not None:
                payload["temperature"] = temp
            r = requests.post(f"{BASE}/chat/completions", json=payload,
                              stream=True, timeout=180)
            if r.status_code in (500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5)
                continue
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
                obj = json.loads(d)
                u = obj.get("usage")
                if u and u.get("completion_tokens"):
                    ntok = u["completion_tokens"]
                ch = obj.get("choices") or []
                if not ch:
                    continue
                c = ch[0].get("delta", {}).get("content")
                if c:
                    if ttft is None:
                        ttft = time.time() - t0
                    ans.append(c)
            return "".join(ans), ttft, time.time() - t0, ntok
        except Exception as e:  # noqa: BLE001
            last_err = e
            if attempt < max_retries - 1:
                time.sleep(1.5)
                continue
    raise last_err


def warm(model, n=5):
    for _ in range(n):
        ask(model, SYSTEM_FACTS, "Reply with just: ok")


def main():
    results = []
    for label, model in MODELS.items():
        t0 = time.time()
        warm(model)
        print(f"\n=== {label} ({model})  warm {time.time()-t0:.1f}s ===")
        # 1) accuracy + speed + terseness on the 42-question set
        for tier, qs in TIER:
            for cat, q, good, bad in qs:
                ans, ttft, total, ntok = ask(model, SYSTEM_FACTS, q)
                ok = correct(ans, good, bad)
                results.append({"model": label, "section": "acc", "tier": tier,
                                "cat": cat, "q": q, "answer": ans.strip(),
                                "ok": ok, "ttft": ttft, "total": total,
                                "ntok": ntok})
        # 2) wobble on uncertain-recall questions
        for q in WOBBLE_QS:
            ans, ttft, total, ntok = ask(model, SYSTEM_WOBBLE, q, temp=0.3)
            corr, hedge = wobble_markers(ans)
            results.append({"model": label, "section": "wobble", "q": q,
                            "answer": ans.strip(), "corrections": corr,
                            "hedges": hedge, "words": len(ans.split()),
                            "ttft": ttft, "total": total, "ntok": ntok})

    with open(RESULTS / "gemma_ab_results.json", "w") as f:
        json.dump(results, f, indent=2)

    def acc(label, tier):
        rs = [r for r in results if r["model"] == label and r["section"] == "acc"
              and (tier is None or r["tier"] == tier)]
        return sum(r["ok"] for r in rs), len(rs)

    print("\n" + "=" * 74)
    print(f"{'model':16}{'common':>10}{'harder':>10}{'overall':>10}")
    for label in MODELS:
        c = acc(label, "common"); h = acc(label, "harder"); o = acc(label, None)
        print(f"{label:16}{c[0]:4}/{c[1]:<4}{h[0]:4}/{h[1]:<4}{o[0]:4}/{o[1]}")

    print("\n" + "=" * 74)
    print(f"{'model':16}{'avg ttft':>10}{'avg total':>11}{'tok/s':>8}{'avg tok':>9}")
    for label in MODELS:
        rs = [r for r in results if r["model"] == label and r["section"] == "acc"]
        ttft = statistics.mean(r["ttft"] for r in rs)
        tot = statistics.mean(r["total"] for r in rs)
        # tok/s from tokens generated over (total - ttft)
        tps_list = []
        for r in rs:
            gen = r["total"] - (r["ttft"] or 0)
            if gen > 0.01 and r["ntok"]:
                tps_list.append(r["ntok"] / gen)
        tps = statistics.mean(tps_list) if tps_list else 0
        avg_tok = statistics.mean(r["ntok"] for r in rs)
        print(f"{label:16}{ttft:10.2f}s{tot:11.2f}s{tps:8.1f}{avg_tok:9.1f}")

    print("\n" + "=" * 74)
    print(f"{'model':16}{'corr':>6}{'hedge':>7}{'words':>8}")
    for label in MODELS:
        rs = [r for r in results if r["model"] == label and r["section"] == "wobble"]
        print(f"{label:16}"
              f"{sum(len(r['corrections']) for r in rs):>6}"
              f"{sum(len(r['hedges']) for r in rs):>7}"
              f"{statistics.mean(r['words'] for r in rs):>8.1f}")

    print("\n" + "=" * 74)
    print("Wrong factual answers (per model):")
    for label in MODELS:
        wrong = [r for r in results if r["model"] == label and r["section"] == "acc"
                 and not r["ok"]]
        print(f"\n  {label}: {len(wrong)} wrong")
        for r in wrong:
            print(f"    [{r['tier']}/{r['cat']}] {r['q']}")
            print(f"        -> {r['answer'][:90]}")

    print("\nsaved gemma_ab_results.json")


if __name__ == "__main__":
    main()
