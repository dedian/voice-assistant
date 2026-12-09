"""A/B: gemma4-12b (current default) vs gpt-oss-20b as the voice-assistant brain.

Three decision-relevant dimensions, both models on identical prompts:
  1. Knowledge  — reuses model_ab's 42 factual questions (objective scoring).
  2. Speed      — ttft / total / tok/s, aggregated from the same streamed runs.
  3. Tool call  — a probe set; checks the model calls the RIGHT tool with valid
                  args (and correctly avoids a tool on non-tool questions).

Tool-calling uses the real system_prompt.txt (the gemma-tuned prompt) so this is
the realistic "swap the brain, keep the prompt" scenario.

Usage:  .venv/bin/python gptoss_ab.py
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

import tools
from model_ab import KNOWLEDGE, KNOWLEDGE_HARD, correct as kn_correct, stream_once

BASE = "http://localhost:8001/v1"
GEMMA = "gemma4-12b-gguf"
GPTOSS = "gpt-oss-20b-gguf"
MODELS = (GEMMA, GPTOSS)

# Real system prompt (what the voice assistant actually sends), with date injected.
SYS = open(f"{_root}/system_prompt.txt").read().strip()
SYS = f"{SYS}\n\nToday is {date.today().strftime('%A, %B %d, %Y')}."

# (prompt, expected_tool, required_arg_keys)  — None tool = must answer directly.
TOOL_PROBES = [
    ("What's the weather in Rochester today?", "get_weather", []),
    ("What will the weather be like this weekend?", "get_weather", []),
    ("What time is it in Tokyo right now?", "get_time", []),
    ("What time is it right now?", "get_time", []),
    ("Search the web for the latest news about the stock market", "web_search", ["query"]),
    ("Do a web search for how to fix a leaky faucet", "web_search", ["query"]),
    ("Read this page for me: https://en.wikipedia.org/wiki/Raspberry_Pi", "web_crawl", ["url"]),
    ("Go to https://example.com and summarize what it says", "web_crawl", []),
    ("Tell me a fun fact about octopuses.", None, []),
    ("What's the square root of 144?", None, []),
    ("Recommend a good mystery novel.", None, []),
]


def tool_probe(model, prompt, expected_tool, required_args):
    """One tool-calling probe. Returns (tool_called, correct_bool, detail)."""
    payload = {"model": model, "stream": False,
               "messages": [{"role": "system", "content": SYS},
                            {"role": "user", "content": prompt}],
               "tools": tools.tools_schema()}
    r = requests.post(f"{BASE}/chat/completions", json=payload, timeout=90)
    msg = r.json()["choices"][0]["message"]
    tcs = msg.get("tool_calls") or []
    called = tcs[0]["function"]["name"] if tcs else None
    if expected_tool is None:
        ok = called is None
        detail = "no-tool (correct)" if ok else f"called {called} (should answer directly)"
    else:
        ok = (called == expected_tool)
        if ok:
            try:
                args = json.loads(tcs[0]["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            missing = [k for k in required_args if k not in args]
            if missing:
                ok, detail = False, f"called {called} but missing args {missing}"
            else:
                detail = f"called {called} {args}"
        else:
            detail = f"called {called} (expected {expected_tool})"
    return called, ok, detail


def run_model(model):
    # warm / swap
    t0 = time.time()
    stream_once(model, "Reply with just: ok")
    swap = time.time() - t0
    print(f"\n=== {model}  (swap/load {swap:.1f}s) ===")

    # 1) knowledge + speed (stream_once uses model_ab's neutral system prompt)
    krows = []
    for tier, qs in (("common", KNOWLEDGE), ("harder", KNOWLEDGE_HARD)):
        for cat, q, good, bad in qs:
            ans, ttft, total, ntok = stream_once(model, q)
            krows.append({"tier": tier, "cat": cat, "q": q, "answer": ans.strip(),
                          "ttft": ttft, "total": total, "tokens": ntok,
                          "correct": kn_correct(ans, good, bad)})
    # 2) tool calling
    trows = []
    for prompt, expected, req in TOOL_PROBES:
        called, ok, detail = tool_probe(model, prompt, expected, req)
        trows.append({"prompt": prompt, "expected": expected, "called": called,
                      "correct": ok, "detail": detail})
        print(f"  [{'OK  ' if ok else 'MISS'}] expect={str(expected):12} "
              f"called={str(called):12} {detail[:50]}")
    return krows, trows, swap


def short(m):
    return m.replace("gemma4-12b-gguf", "gemma4-12b").replace("gpt-oss-20b-gguf", "gpt-oss-20b")


def main():
    allk, allt = {}, {}
    for m in MODELS:
        krows, trows, swap = run_model(m)
        allk[m], allt[m] = krows, trows

    # ---- knowledge accuracy ----
    print("\n" + "=" * 74)
    print(f"{'model':16}{'common':>10}{'harder':>10}{'overall':>10}")
    for m in MODELS:
        def acc(tier):
            rs = [r for r in allk[m] if r["tier"] == tier]
            return f"{sum(r['correct'] for r in rs)}/{len(rs)}"
        allr = allk[m]
        print(f"{short(m):16}{acc('common'):>10}{acc('harder'):>10}"
              f"{sum(r['correct'] for r in allr)/len(allr):>9.0%}")

    # ---- speed (from the knowledge runs) ----
    print("\n" + "=" * 74)
    print(f"{'model':16}{'avg ttft':>12}{'avg total':>12}{'tok/s':>10}")
    for m in MODELS:
        rs = allk[m]
        ttfts = [r["ttft"] for r in rs if r["ttft"] is not None]
        tot = sum(r["total"] for r in rs)
        tok = sum(r["tokens"] for r in rs)
        print(f"{short(m):16}{sum(ttfts)/len(ttfts):>11.2f}s"
              f"{tot/len(rs):>11.2f}s{tok/tot:>9.1f}")

    # ---- tool calling ----
    print("\n" + "=" * 74)
    print(f"{'model':16}{'tool probes':>14}")
    for m in MODELS:
        rs = allt[m]
        print(f"{short(m):16}{sum(r['correct'] for r in rs)/len(rs):>13.0%}  "
              f"({sum(r['correct'] for r in rs)}/{len(rs)})")
    # per-probe disagreements
    print("\nPer-probe (where models disagree or either misses):")
    for i, (prompt, expected, req) in enumerate(TOOL_PROBES):
        cells = {m: allt[m][i] for m in MODELS}
        if not all(c["correct"] for c in cells.values()) or \
           len({c["called"] for c in cells.values()}) > 1:
            print(f"  {prompt[:60]}")
            for m in MODELS:
                c = cells[m]
                print(f"    [{'OK  ' if c['correct'] else 'MISS'}] {short(m):12} "
                      f"called={str(c['called']):12} {c['detail'][:44]}")

    with open(RESULTS / "gptoss_ab_results.json", "w") as f:
        json.dump({m: {"knowledge": allk[m], "tools": allt[m]} for m in MODELS},
                  f, indent=2)
    print("\nsaved gptoss_ab_results.json")


if __name__ == "__main__":
    main()
