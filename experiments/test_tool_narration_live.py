#!/usr/bin/env python3
"""Live validation: does qwen4-35b-a3b-gguf narrate before tool calls?

Drives the REAL chat.run_turn (v14 system prompt + real tools) against the model
currently loaded in llama-swap. Answers the questions that decide whether the
canned TOOL_PHRASE ("Let me look that up.") can be removed:

  1. On a MULTI-tool request, does the model say a short line BEFORE calling the
     tools?  (v14 "#Working out loud#" behavior)  -> on_tool(spoke=True)
  2. On a SINGLE quick tool call, does it stay silent (per the prompt)?
     -> on_tool(spoke=False), canned phrase would fire here.
  3. Does the narration actually reach the TTS path (on_sentence), i.e. is it in
     `content` and NOT swallowed by reasoning_content?
  4. Control: a no-tool question should produce no tool calls and no narration.
  5. Replication: each case runs N times so a one-off isn't mistaken for a pattern.

A raw first-round probe (non-streaming) is run for selected cases to show exactly
where the narration lands: message.content vs message.reasoning_content.

Usage:  .venv/bin/python experiments/test_tool_narration_live.py
Writes: experiments/results/tool_narration_live_<model>.json
"""
import io
import json
import sys
import time
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chat  # noqa: E402
import tools  # noqa: E402

MODEL = "qwen4-35b-a3b-gguf"          # the definition currently loaded in llama-swap
BASE = "http://localhost:8001/v1"
PROMPT_FILE = Path(__file__).resolve().parent.parent / "system_prompt.txt"
REPEATS = 2                           # runs per case (replication)

# --- record which tools actually get dispatched -------------------------------
_tool_calls: list[tuple[str, str]] = []
_orig_dispatch = tools.dispatch


def _rec_dispatch(tc):
    fn = tc.get("function", {})
    _tool_calls.append((fn.get("name", "?"), fn.get("arguments", "")))
    return _orig_dispatch(tc)


tools.dispatch = _rec_dispatch


# --- one non-streaming round, to see content vs reasoning_content ------------
def raw_probe(user_msg: str) -> dict:
    """Single non-streaming call with tools. Returns first-round structure."""
    system = chat.build_system(PROMPT_FILE.read_text().strip())
    body = {"model": MODEL,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user_msg}],
            "temperature": 0.3}
    if tools.TOOLS:
        body["tools"] = tools.tools_schema()
    r = requests.post(f"{BASE}/chat/completions", json=body, timeout=120)
    r.raise_for_status()
    msg = r.json()["choices"][0].get("message", {})
    content = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "")
    tcs = msg.get("tool_calls") or []
    return {
        "content": content,
        "reasoning_len": len(reasoning),
        "tool_calls": [t.get("function", {}).get("name") for t in tcs],
    }


# --- drive the real run_turn, recording events in order ----------------------
def live_turn(user_msg: str, history: list | None = None) -> dict:
    """Run one turn. `history` is a prior messages list (for follow-up cases);
    a fresh [system] is used when None."""
    if history is None:
        system = chat.build_system(PROMPT_FILE.read_text().strip())
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user_msg}]
    else:
        messages = list(history) + [{"role": "user", "content": user_msg}]

    events: list[tuple] = []          # ("sent", text) / ("tool", spoke)
    _tool_calls.clear()
    buf = io.StringIO()

    def on_sentence(s):
        events.append(("sent", s))

    def on_tool(spoke=False):
        events.append(("tool", bool(spoke)))

    t0 = time.time()
    try:
        with redirect_stdout(buf):    # swallow run_turn's token echo
            reply = chat.run_turn(messages, on_sentence=on_sentence, on_tool=on_tool)
    except Exception as e:            # noqa: BLE001
        return {"error": str(e), "events": events, "tools": list(_tool_calls),
                "elapsed": time.time() - t0, "messages": messages}
    elapsed = time.time() - t0

    # run_turn does NOT append the final assistant reply to `messages` (the
    # caller does, like server.py). Append it here so a follow-up turn reusing
    # this history has the full context.
    if reply:
        messages.append({"role": "assistant", "content": reply})

    # narration = sentences that arrived before the first on_tool event
    first_tool_idx = next((i for i, (k, _) in enumerate(events) if k == "tool"), None)
    if first_tool_idx is None:
        narration, final = "", (reply or "")
    else:
        narration = " ".join(v for k, v in events[:first_tool_idx] if k == "sent").strip()
        final = (reply or "").strip()
    spoke = next((v for k, v in events if k == "tool"), None)
    return {
        "reply": reply,
        "narration": narration,
        "spoke": spoke,                       # True = narrated, bridge suppressed
        "canned_phrase_fired": spoke is False,  # on_tool(False) -> TOOL_PHRASE spoken
        "tools": list(_tool_calls),
        "events": events,
        "elapsed": elapsed,
        "stdout_tail": buf.getvalue()[-400:],
        "messages": messages,                 # updated history (for follow-ups)
    }


# expect: "narrate" | "silent" | "no_tools" | "observe"
CASES = [
    {
        "name": "A: multi-tool (search -> crawl)",
        "prompt": ("Search the web for the biggest science news story this week, "
                   "then open the top result and read it, and tell me what it says."),
        "expect": "narrate",
        "probe": True,
    },
    {
        "name": "A2: multi-tool, specific topic (search -> crawl)",
        "prompt": ("Search the web for the latest news about the James Webb "
                   "Space Telescope, then open the top result and read it, "
                   "and tell me what it says."),
        "expect": "narrate",
        "probe": True,
    },
    {
        "name": "B: single quick tool (weather)",
        "prompt": "What's the weather like in Rochester right now?",
        "expect": "silent",
    },
    {
        "name": "C: control, no tools",
        "prompt": "What's the capital of France?",
        "expect": "no_tools",
    },
    {
        "name": "D: two quick tools (parallel)",
        "prompt": "What's the weather in Rochester and what time is it?",
        "expect": "narrate",
        "probe": True,
    },
    {
        "name": "E: single search",
        "prompt": "What are the top headlines today?",
        "expect": "observe",          # boundary: is one search "quick"?
    },
    {
        "name": "F: follow-up turn (weather -> tomorrow)",
        "prompt": "What about tomorrow?",
        "expect": "observe",          # depends on turn-1 context; observe
        "followup_of": "B: single quick tool (weather)",
    },
]


def _check(case: dict, res: dict) -> tuple[bool, str]:
    """Return (pass, verdict_text) for one run against the case expectation."""
    exp = case["expect"]
    if "error" in res:
        return False, f"run_turn error: {res['error']}"
    if exp == "narrate":
        good = res["spoke"] is True and bool(res["narration"])
        return good, "narrated before tools" if good else "NO narration before tools"
    if exp == "silent":
        good = res["spoke"] is False
        return good, "silent (bridge fires)" if good else "unexpectedly narrated"
    if exp == "no_tools":
        good = not res["tools"] and res["spoke"] is None
        return good, "no tool calls" if good else f"unexpected tools {res['tools']}"
    # observe
    return True, ("observe: "
                  f"spoke={res['spoke']} tools={[n for n, _ in res['tools']]} "
                  f"narration={res['narration']!r}")


def main():
    chat.MODEL = MODEL
    print(f"Live tool-narration validation")
    print(f"  model : {MODEL} @ {BASE}")
    print(f"  prompt: {PROMPT_FILE.name} (v14)")
    print(f"  date  : {date.today()}")
    print(f"  repeats: {REPEATS} per case\n")

    results: dict = {}
    case_results: dict[str, list] = {}   # name -> [per-run dicts]
    all_ok = True

    for case in CASES:
        print("=" * 70)
        print(f"CASE {case['name']}  (expect: {case['expect']})")
        print(f"  prompt: {case['prompt']}")

        # follow-up cases need a prior turn to build context
        history = None
        if "followup_of" in case:
            prior_name = case["followup_of"]
            prior = case_results.get(prior_name)
            if prior:
                history = prior[-1]["messages"]  # includes the assistant reply
                print(f"  (follow-up of '{prior_name}', reusing its history)")
            else:
                print(f"  !! follow-up target '{prior_name}' not found; skipping context")

        runs = []
        for i in range(REPEATS):
            if case.get("probe") and i == 0:
                try:
                    probe = raw_probe(case["prompt"])
                    print(f"  [run {i}] raw probe: content={probe['content']!r} "
                          f"reasoning_len={probe['reasoning_len']} "
                          f"tool_calls={probe['tool_calls']}")
                except Exception as e:    # noqa: BLE001
                    probe = {"error": str(e)}
                    print(f"  [run {i}] raw probe ERROR: {e}")
            else:
                probe = None

            res = live_turn(case["prompt"], history=history)
            ok, verdict = _check(case, res)
            runs.append({"probe": probe, **res, "ok": ok, "verdict": verdict})
            all_ok &= ok

            print(f"  [run {i}] {'PASS' if ok else 'FAIL'} — {verdict}")
            print(f"           tools={[n for n, _ in res['tools']]} "
                  f"spoke={res['spoke']} canned={res['canned_phrase_fired']} "
                  f"elapsed={res['elapsed']:.1f}s")
            if res.get("narration"):
                print(f"           narration: {res['narration']!r}")
            if res.get("reply"):
                print(f"           reply: {res['reply'][:160]!r}")
            if not res.get("reply") and not res.get("error"):
                print(f"           !! EMPTY reply (round-cap or no content)")
        case_results[case["name"]] = runs
        results[case["name"]] = {"expect": case["expect"], "runs": runs}
        print()

    # ---- replication summary ----
    print("=" * 70)
    print("REPLICATION SUMMARY")
    for name, runs in case_results.items():
        exp = results[name]["expect"]
        oks = [r["ok"] for r in runs]
        narrated = [bool(r.get("narration")) for r in runs]
        empty = [not r.get("reply") and not r.get("error") for r in runs]
        tag = "ALL PASS" if all(oks) else ("SOME FAIL" if any(oks) else "ALL FAIL")
        print(f"  {name}: {tag}  ({sum(oks)}/{len(oks)} passed)")
        print(f"      narrated: {narrated}  empty_reply: {empty}")
        if exp == "observe":
            for r in runs:
                print(f"      -> spoke={r['spoke']} tools={[n for n,_ in r['tools']]} "
                      f"narration={r['narration']!r}")

    out = Path(__file__).resolve().parent / "results" / f"tool_narration_live_{MODEL}.json"
    out.write_text(json.dumps(results, indent=2, default=str))
    print("=" * 70)
    print(f"{'ALL PASS' if all_ok else 'SOME FAILED'} — wrote {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())