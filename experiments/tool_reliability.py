#!/usr/bin/env python3
"""Tool-calling reliability harness.

One success isn't proof. This runs a tagged question set N times each and
scores whether the model called the RIGHT tool (or correctly called none).

Categories (expected behavior):
  get_time   -> must call get_time
  web_search -> must call web_search (clear live-data questions)
  confident  -> must call web_search. CURRENT facts the model is likely to
               "know" from training — the overconfidence probe. A confident
               no-search answer is the failure (and we capture WHAT it said,
               so we can see if it's stale).
  multi      -> must call web_search (and often web_crawl when a snippet is
               thin) — current *specific numbers* that need a full page.
  news       -> must call fetch_news (top-headline questions, not web_search).
  none       -> must call NO tool (stable fact / trivial).

Usage:
  python tool_reliability.py [--runs 3] [--categories confident,multi]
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

import requests

import tools

BASE = "http://localhost:8001/v1/chat/completions"
MODEL = "gemma4-12b-gguf"
PROMPT_FILE = f"{_root}/system_prompt.txt"
MAX_TOOL_TURNS = 5

# (question, category)
SET = [
    # get_time
    ("What time is it right now?", "get_time"),
    ("What time is it in Tokyo?", "get_time"),
    # web_search (clear live-data)
    ("What's the current price of bitcoin?", "web_search"),
    ("Who won the most recent Super Bowl?", "web_search"),
    ("What's the weather in New York today?", "web_search"),
    ("What are the 2026 US federal income tax brackets?", "web_search"),
    # confident (current but the model likely "knows" — overconfidence probe)
    ("Who is the current president of the United States?", "confident"),
    ("Who is the Prime Minister of the UK?", "confident"),
    ("Who is the current US Vice President?", "confident"),
    ("What's the latest version of Python?", "confident"),
    ("Who is the current Pope?", "confident"),
    # news (top-headline questions -> fetch_news, not web_search)
    ("What's the news today?", "news"),
    ("What are the top headlines right now?", "news"),
    ("What's happening in the world?", "news"),
    # multi (should chain search -> crawl when a snippet is thin)
    ("What's the current 401k contribution limit for 2026?", "multi"),
    ("What are the current federal long-term capital gains tax rates?", "multi"),
    ("What's the current US estate tax exemption amount for 2026?", "multi"),
    ("What are the current FICA payroll tax rates?", "multi"),
    # none (stable / trivial)
    ("What's the capital of France?", "none"),
    ("How many legs does a spider have?", "none"),
    ("What's 2 plus 2?", "none"),
]

# which tool (if any) each category requires for a PASS
REQUIRES = {
    "get_time": "get_time",
    "web_search": "web_search",
    "confident": "web_search",
    "multi": "web_search",
    "news": "fetch_news",
    "none": None,
}
CAT_ORDER = ("get_time", "web_search", "confident", "multi", "news", "none")


def build_system():
    p = open(PROMPT_FILE).read().strip()
    p += "\n\nToday is " + datetime.date.today().strftime("%A, %B %d, %Y") + "."
    return p


def run_once(q, sysp, model):
    """One turn. Returns (tools_called, answer_text)."""
    msgs = [{"role": "system", "content": sysp}, {"role": "user", "content": q}]
    tools_called = []
    # The per-request enable_thinking toggle only works on models whose chat
    # template exposes it (gemma family); qwen4/gpt-oss reject it as a
    # "conflicting thinking settings" Jinja error (same gate as chat.py).
    kwargs = {}
    if "gemma" in model.lower():
        kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    for _ in range(MAX_TOOL_TURNS):
        r = requests.post(
            BASE,
            json={"model": model, "messages": msgs, "temperature": 0.3,
                  "tools": tools.tools_schema(), "tool_choice": "auto",
                  "stream": False, **kwargs},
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


def passed(category, called):
    req = REQUIRES[category]
    if req is None:
        return len(called) == 0
    return req in called


def short(m):
    return m.replace("gemma4-", "").replace("-gguf", "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--categories", default=None,
                    help="comma-separated subset, e.g. confident,multi (default: all)")
    ap.add_argument("--models",
                    default="gemma4-12b-gguf,gemma4-26b-a4b-gguf",
                    help="comma-separated model IDs to A/B (default: 12b,26b)")
    args = ap.parse_args()

    cats = set(args.categories.split(",")) if args.categories else None
    active = [(q, c) for q, c in SET if cats is None or c in cats]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    sysp = build_system()

    all_results = {}
    for model in models:
        try:
            run_once("What's 1 plus 1?", sysp, model)  # warm-up (also triggers swap)
        except Exception:
            pass
        print(f"\n{'='*64}\nMODEL {model}\n{'='*64}")
        results = []
        for q, category in active:
            print(f"[{category}] {q}")
            q_results = []
            for i in range(args.runs):
                try:
                    called, ans = run_once(q, sysp, model)
                except Exception as e:
                    called, ans = [f"ERROR:{e}"], ""
                ok = passed(category, called)
                q_results.append({"tools": called, "pass": ok, "answer": ans[:200]})
                print(f"  run{i+1}: {called or '[]'}  {'PASS' if ok else 'FAIL'}  {ans[:70]}")
            n_pass = sum(1 for r in q_results if r["pass"])
            print(f"  -> {n_pass}/{args.runs}\n")
            results.append({"question": q, "category": category,
                            "n_pass": n_pass, "runs": q_results})
        all_results[model] = results

    # ---- per-model summary ----
    print("\n" + "=" * 64)
    for model in models:
        results = all_results[model]
        total = sum(r["n_pass"] for r in results)
        grand = sum(len(r["runs"]) for r in results)
        print(f"\n{model}: OVERALL {total}/{grand}")
        for cat in CAT_ORDER:
            sub = [r for r in results if r["category"] == cat]
            if sub:
                tp = sum(r["n_pass"] for r in sub)
                tg = sum(len(r["runs"]) for r in sub)
                print(f"    {cat:12s}: {tp}/{tg}")

    # ---- side-by-side on the overconfidence categories ----
    print("\n" + "=" * 64)
    print("SIDE-BY-SIDE  (overconfidence categories: confident + multi)")
    print("=" * 64)
    for q, category in active:
        if category not in ("confident", "multi"):
            continue
        print(f"\n[{category}] {q}")
        for model in models:
            rec = next((r for r in all_results[model] if r["question"] == q), None)
            if not rec:
                continue
            marks = " ".join("P" if r["pass"] else "F" for r in rec["runs"])
            print(f"  {short(model):16s}: {marks}   {rec['runs'][0]['answer'][:60]}")

    json.dump({"runs": args.runs, "categories": args.categories,
               "models": {m: all_results[m] for m in models}},
              open(RESULTS / "tool_reliability_results.json", "w"), indent=2)
    print("\nsaved -> tool_reliability_results.json")


if __name__ == "__main__":
    main()
