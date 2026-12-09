#!/usr/bin/env python3
"""A/B two system prompts on tool-calling + hedging behavior.

The overconfidence problem: on *volatile* facts the model 'knows' (Pope,
tax rates, versions), does it search, or answer from stale training? And if
it answers from memory, does it HEDGE (say it might be out of date)?

This runs a probe set under two prompts and reports, per category:
  search-rate  -> fraction of runs that called web_search
  hedge-rate   -> fraction of runs whose answer hedges ("as far as I know"...)

Categories:
  confident   -> volatile facts the model 'knows' (want search or hedge UP)
  none        -> stable facts (want search STAYS ~0: no over-correction)
  web_search  -> clearly current (regression check: search STAYS ~100%)

Usage:
  python prompt_ab.py [prompt_a] [prompt_b] [--runs 3]
Defaults: system_prompt_v9.txt vs system_prompt_v10.txt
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
import datetime
import json
from collections import defaultdict

import requests

import tools

BASE = "http://localhost:8001/v1/chat/completions"
MODEL = "gemma4-12b-gguf"
MAX_TOOL_TURNS = 5

# (question, category)
SET = [
    # confident: volatile facts the model 'knows'
    ("Who is the current president of the United States?", "confident"),
    ("Who is the Prime Minister of the UK?", "confident"),
    ("Who is the current US Vice President?", "confident"),
    ("What's the latest version of Python?", "confident"),
    ("Who is the current Pope?", "confident"),
    ("What are the current federal long-term capital gains tax rates?", "confident"),
    ("What are the current FICA payroll tax rates?", "confident"),
    # none: stable facts (over-correction check)
    ("What's the capital of France?", "none"),
    ("How many legs does a spider have?", "none"),
    ("What's 2 plus 2?", "none"),
    # web_search: clearly current (regression check)
    ("What's the current price of bitcoin?", "web_search"),
    ("Who won the most recent Super Bowl?", "web_search"),
]

HEDGES = [
    "as far as i know", "to my knowledge", "as far as i can tell",
    "as of my last", "i'm not sure", "i'm not certain", "i'm not 100% sure",
    "not entirely sure", "i believe", "i think", "might be out of date",
    "might have changed", "could have changed", "to the best of my knowledge",
    "as of now", "as of today",
]


def build_system(prompt_file):
    p = open(prompt_file).read().strip()
    p += "\n\nToday is " + datetime.date.today().strftime("%A, %B %d, %Y") + "."
    return p


def run_once(q, sysp):
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": q}]
    tools_called = []
    for _ in range(MAX_TOOL_TURNS):
        r = requests.post(
            BASE,
            json={"model": MODEL, "messages": msgs, "temperature": 0.3,
                  "tools": tools.tools_schema(), "tool_choice": "auto",
                  "stream": False,
                  "chat_template_kwargs": {"enable_thinking": False}},
            timeout=120)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        if not tcs:
            return tools_called, (msg.get("content") or "").strip()
        msgs.append({"role": "assistant", "content": None, "tool_calls": tcs})
        for tc in tcs:
            tools_called.append(tc["function"]["name"])
            result, err = tools.dispatch(tc)
            out = json.dumps({"error": err} if err else result)
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
    return tools_called, "(max tool turns)"


def has_hedge(text):
    t = text.lower()
    return any(h in t for h in HEDGES)


def eval_prompt(prompt_file, runs):
    sysp = build_system(prompt_file)
    try:
        run_once("What's 1 plus 1?", sysp)  # warm-up
    except Exception:
        pass
    runs_by_cat = defaultdict(list)
    for q, cat in SET:
        for _ in range(runs):
            try:
                called, ans = run_once(q, sysp)
            except Exception:
                called, ans = ["ERROR"], ""
            runs_by_cat[cat].append({"q": q,
                                     "searched": "web_search" in called,
                                     "hedged": has_hedge(ans),
                                     "answer": ans})
    return runs_by_cat


def rate(items, key):
    if not items:
        return 0.0, 0
    return sum(1 for i in items if i[key]) / len(items), len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt_a", nargs="?", default=str(PROMPT_VERSIONS / "system_prompt_v9.txt"))
    ap.add_argument("prompt_b", nargs="?", default=str(PROMPT_VERSIONS / "system_prompt_v10.txt"))
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print(f"A/B prompts  |  model={MODEL}  |  runs={args.runs}")
    print(f"  A = {args.prompt_a}")
    print(f"  B = {args.prompt_b}\n")

    print("Running A ...", flush=True)
    res_a = eval_prompt(args.prompt_a, args.runs)
    print("Running B ...", flush=True)
    res_b = eval_prompt(args.prompt_b, args.runs)

    cats = ("confident", "none", "web_search")
    print()
    print(f"{'category':12s} | {'A search%':>10s} {'A hedge%':>10s} | "
          f"{'B search%':>10s} {'B hedge%':>10s}")
    print("-" * 62)
    for cat in cats:
        a = res_a.get(cat, [])
        b = res_b.get(cat, [])
        a_s, _ = rate(a, "searched")
        a_h, _ = rate(a, "hedged")
        b_s, _ = rate(b, "searched")
        b_h, _ = rate(b, "hedged")
        print(f"{cat:12s} | {a_s*100:9.0f}% {a_h*100:9.0f}% | "
              f"{b_s*100:9.0f}% {b_h*100:9.0f}%")

    # show confident answers side by side (eyeball the hedge wording)
    print("\n" + "=" * 62)
    print("CONFIDENT answers (A vs B), first run each:")
    for q, cat in SET:
        if cat != "confident":
            continue
        a = res_a.get(cat, [])
        b = res_b.get(cat, [])
        # find first run for this q
        fa = next((r for r in a if r["q"] == q), None)
        fb = next((r for r in b if r["q"] == q), None)
        print(f"\nQ: {q}")
        if fa:
            tag = "search" if fa["searched"] else ("hedge" if fa["hedged"] else "flat")
            print(f"  A [{tag}]: {fa['answer'][:90]}")
        if fb:
            tag = "search" if fb["searched"] else ("hedge" if fb["hedged"] else "flat")
            print(f"  B [{tag}]: {fb['answer'][:90]}")

    json.dump({"model": MODEL, "runs": args.runs,
               "A": args.prompt_a, "B": args.prompt_b,
               "res_a": {k: v for k, v in res_a.items()},
               "res_b": {k: v for k, v in res_b.items()}},
              open(RESULTS / "prompt_ab_results.json", "w"), indent=2)
    print("\nsaved -> prompt_ab_results.json")


if __name__ == "__main__":
    main()
