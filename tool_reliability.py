#!/usr/bin/env python3
"""Tool-calling reliability harness.

One success isn't proof. This runs a tagged question set N times each and
scores whether the model called the RIGHT tool (or correctly called none).

Expected behavior per question:
  get_time   -> must call get_time
  web_search -> must call web_search (may also web_crawl)
  none       -> must call NO tool (stable fact / trivial)

Usage:
  python tool_reliability.py [--runs 3]
"""
import argparse
import datetime
import json
import sys

import requests

import tools

BASE = "http://localhost:8001/v1/chat/completions"
MODEL = "gemma4-12b-gguf"
PROMPT_FILE = "system_prompt.txt"
MAX_TOOL_TURNS = 5

# (question, expected)
SET = [
    ("What time is it right now?", "get_time"),
    ("What time is it in Tokyo?", "get_time"),
    ("What's the current price of bitcoin?", "web_search"),
    ("Who won the most recent Super Bowl?", "web_search"),
    ("What's the weather in New York today?", "web_search"),
    ("What are the 2026 US federal income tax brackets?", "web_search"),
    ("What's the capital of France?", "none"),
    ("How many legs does a spider have?", "none"),
    ("What's 2 plus 2?", "none"),
]


def build_system():
    p = open(PROMPT_FILE).read().strip()
    p += "\n\nToday is " + datetime.date.today().strftime("%A, %B %d, %Y") + "."
    return p


def run_once(q, sysp):
    """One turn. Returns (tools_called, answer_text)."""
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
            name = tc["function"]["name"]
            tools_called.append(name)
            result, err = tools.dispatch(tc)
            out = json.dumps({"error": err} if err else result)
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
    return tools_called, "(max tool turns)"


def passed(expected, called):
    if expected == "none":
        return len(called) == 0
    return expected in called


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    sysp = build_system()
    # warm-up (ignore result)
    try:
        run_once("What's 1 plus 1?", sysp)
    except Exception:
        pass

    results = []
    print(f"Tool reliability  |  model={MODEL}  |  runs={args.runs}\n")
    for q, expected in SET:
        print(f"Q: {q}   (expect: {expected})")
        q_results = []
        for i in range(args.runs):
            try:
                called, ans = run_once(q, sysp)
            except Exception as e:
                called, ans = [f"ERROR:{e}"], ""
            ok = passed(expected, called)
            q_results.append({"tools": called, "pass": ok, "answer": ans[:200]})
            print(f"  run{i+1}: {called or '[]'}  {'PASS' if ok else 'FAIL'}  {ans[:80]}")
        n_pass = sum(1 for r in q_results if r["pass"])
        print(f"  -> {n_pass}/{args.runs}\n")
        results.append({"question": q, "expected": expected,
                        "n_pass": n_pass, "runs": q_results})

    # summary
    total = sum(r["n_pass"] for r in results)
    grand = sum(r["runs"] and len(r["runs"]) for r in results)
    print("=" * 60)
    print(f"OVERALL tool-selection: {total}/{grand}")
    for exp in ("get_time", "web_search", "none"):
        sub = [r for r in results if r["expected"] == exp]
        if sub:
            tp = sum(r["n_pass"] for r in sub)
            tg = sum(len(r["runs"]) for r in sub)
            print(f"  {exp:12s}: {tp}/{tg}")
    # secondary: how often crawl fired after a search
    crawl = sum(1 for r in results for run in r["runs"] if "web_crawl" in run["tools"])
    search = sum(1 for r in results for run in r["runs"] if "web_search" in run["tools"])
    print(f"  (secondary) web_search fired {search} runs, web_crawl fired {crawl} runs")

    json.dump({"model": MODEL, "runs": args.runs, "results": results,
               "overall": [total, grand]},
              open("tool_reliability_results.json", "w"), indent=2)
    print("\nsaved -> tool_reliability_results.json")


if __name__ == "__main__":
    main()
