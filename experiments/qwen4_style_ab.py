#!/usr/bin/env python3
"""A/B two levers on qwen4's style leaks (markdown, emoji, filler, length).

Lever 1 — prompt structure: v11 (prose paragraphs) vs v13 (same content in
    headed sections, per Alibaba's documented pattern: a rule buried in prose
    is the first rule the model drops; give it a heading).
Lever 2 — reasoning: the live qwen4 def runs reasoning at default effort
    (high, budget 4096); the -noreasoning def runs --reasoning off.

Cells: {v11, v13} x {qwen4-35b-a3b-gguf, qwen4-35b-a3b-gguf-noreasoning}
4 questions x 3 runs per cell, through the real chat.run_turn() path
(tools included). Scores: style violations, latency (first token / total),
tool sanity (weather questions must still call the weather tool).

Usage:
  python qwen4_style_ab.py [--runs 3] [--cells v11,noreasoning ...]
Results -> experiments/results/qwen4_style_ab_results.json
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
import contextlib
import io
import json
import re
import time

import requests

import chat

BASE = "http://localhost:8001/v1/chat/completions"

PROMPTS = {
    "v11": PROMPT_VERSIONS / "system_prompt_v11.txt",
    "v13": PROMPT_VERSIONS / "system_prompt_v13.txt",
}
MODELS = {
    "default": "qwen4-35b-a3b-gguf",                    # reasoning on (default effort, budget 4096)
    "noreasoning": "qwen4-35b-a3b-gguf-noreasoning",   # --reasoning off
}

# (question, needs_tool) — same set as the v11-vs-v12 A/B for comparability
QUESTIONS = [
    ("hi, what can you do?", False),
    ("should I bring an umbrella tomorrow?", True),
    ("what's the difference between a anaconda and an eel?", False),
    ("give me a fun fact and tell me the weather", True),
]

RE_BOLD = re.compile(r"\*\*[^*]+\*\*|__[^_]+__")
RE_ITAL = re.compile(r"(?<!\*)\*(?!\*)[^*\n]+\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)")
RE_BULLET = re.compile(r"^\s*[-*•]\s", re.M)
RE_HEAD = re.compile(r"^\s*#{1,6}\s", re.M)
RE_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\U00002600-\U000027BF]")
# "hi!"/"hey!" deliberately excluded: answering a greeting with a greeting is
# natural, not a filler opener. Real fillers: "Sure!", "Great question!", ...
RE_FILLER = re.compile(
    r"\b(sure!|great question|happy to help|just let me know|feel free)",
    re.I)
LONG_WORDS = 60


def violations(text):
    v = []
    if RE_BOLD.search(text):
        v.append("bold")
    if RE_ITAL.search(text):
        v.append("italic")
    if RE_BULLET.search(text):
        v.append("bullet")
    if RE_HEAD.search(text):
        v.append("heading")
    if RE_EMOJI.search(text):
        v.append("emoji")
    if RE_FILLER.search(text):
        v.append("filler")
    if len(text.split()) > LONG_WORDS:
        v.append("long")
    return v


def warmup(model, sysp):
    """One throwaway turn; also gives llama-swap time to load the model."""
    chat.MODEL = model
    msgs = [{"role": "system", "content": sysp},
            {"role": "user", "content": "What's 1 plus 1?"}]
    for attempt in range(6):
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                chat.run_turn(msgs)
            return True
        except requests.exceptions.Timeout:
            print(f"  (warmup {attempt + 1}: timeout, model still loading...)", flush=True)
            time.sleep(20)
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code == 404:
                print(f"  (warmup: 404 — model '{model}' not registered; aborting)", flush=True)
                return False
            print(f"  (warmup error: {e})", flush=True)
            time.sleep(5)
        except Exception as e:
            print(f"  (warmup error: {e})", flush=True)
            time.sleep(5)
    return False


def run_cell(prompt_name, model_name, runs):
    sysp = chat.build_system(PROMPTS[prompt_name].read_text().strip())
    chat.MODEL = MODELS[model_name]
    print(f"\n=== cell: prompt={prompt_name}  model={model_name} ===", flush=True)
    if not warmup(MODELS[model_name], sysp):
        print("  WARMUP FAILED — skipping cell")
        return []
    out = []
    for q, needs_tool in QUESTIONS:
        for r in range(runs):
            msgs = [{"role": "system", "content": sysp},
                    {"role": "user", "content": q}]
            timing = {"first_tok": None, "total": None}
            tool_used = {"n": False}

            def _on_token(_c, timing=timing):
                if timing["first_tok"] is None:
                    timing["first_tok"] = time.time()

            def _on_tool(tool_used=tool_used):
                tool_used["n"] = True

            t0 = time.time()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    reply = chat.run_turn(msgs, on_tool=_on_tool, on_token=_on_token)
            except Exception as e:
                reply = f"(error: {e})"
            timing["total"] = time.time() - t0
            if timing["first_tok"] is not None:
                timing["first_tok"] = timing["first_tok"] - t0
            n_tool_msgs = sum(1 for m in msgs if m.get("role") == "tool")
            v = violations(reply or "")
            rec = {"q": q, "run": r, "violations": v, "words": len((reply or "").split()),
                   "tools": n_tool_msgs, "tool_expected": needs_tool,
                   "ttft": round(timing["first_tok"], 2) if timing["first_tok"] else None,
                   "total_s": round(timing["total"], 2),
                   "answer": reply or ""}
            out.append(rec)
            flag = ",".join(v) if v else "clean"
            print(f"  [{flag:>12s}] {timing['total']:5.1f}s ttft={timing['first_tok'] or '?':>5} "
                  f"tools={n_tool_msgs} | {q[:40]}", flush=True)
    return out


def summarize(all_results):
    print("\n" + "=" * 78)
    print(f"{'cell':28s} | {'clean':>6s} | {'violations':>28s} | {'avg s':>6s} | {'tool ok':>7s}")
    print("-" * 78)
    for cell, recs in all_results.items():
        if not recs:
            continue
        clean = sum(1 for r in recs if not r["violations"])
        counts = {}
        for r in recs:
            for v in r["violations"]:
                counts[v] = counts.get(v, 0) + 1
        vstr = ", ".join(f"{k}×{n}" for k, n in sorted(counts.items())) or "—"
        avg = sum(r["total_s"] for r in recs) / len(recs)
        tool_recs = [r for r in recs if r["tool_expected"]]
        tool_ok = (sum(1 for r in tool_recs if r["tools"] > 0) / len(tool_recs)
                   if tool_recs else float("nan"))
        print(f"{cell:28s} | {clean:>2d}/{len(recs):<4d} | {vstr:>28s} | {avg:6.1f} | {tool_ok:>6.0%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--cells", default=None,
                    help="comma list of prompt,model cells to run (default: all 4)")
    args = ap.parse_args()

    if args.cells:
        cells = [tuple(c.split(",")) for c in args.cells.split(",")]
    else:
        cells = [(p, m) for p in ("v11", "v13") for m in ("default", "noreasoning")]

    print(f"qwen4 style A/B | runs={args.runs} | cells={cells}")
    all_results = {}
    for prompt_name, model_name in cells:
        key = f"{prompt_name}/{model_name}"
        all_results[key] = run_cell(prompt_name, model_name, args.runs)

    summarize(all_results)
    out_file = RESULTS / "qwen4_style_ab_results.json"
    json.dump({"runs": args.runs, "results": all_results},
              open(out_file, "w"), indent=2)
    print(f"\nsaved -> {out_file}")


if __name__ == "__main__":
    main()