#!/usr/bin/env python3
"""Live smoke check for the -call model (classifier-free path).

Verifies, against a REAL llama-swap request:
  1. the model loads and answers (warm-up request with a long timeout),
  2. reasoning is actually happening (reasoning_content present in the stream,
     capped by the server-side --reasoning-budget 1024),
  3. chat.run_turn works end-to-end with the same callbacks server.py uses
     (on_sentence / on_tool / on_token), on a simple, a reasoning-heavy, and
     a tool-using prompt.

Run: .venv/bin/python experiments/live_call_check.py
NOTE: the first request evicts whatever model llama-swap currently holds
      (llama-swap auto-evicts) — expect a slow cold load, then warm.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

import chat

MODEL = "qwen4-35b-a3b-gguf-call"
chat.MODEL = MODEL

PROMPTS = [
    ("simple", "What day is it today?"),
    ("reasoning", "A train leaves station A at 60 km/h. One hour later a second "
                  "train leaves station B, 300 km away, heading toward A at "
                  "90 km/h. How many hours after the second train departs do "
                  "they meet?"),
    ("tool", "What time is it in Tokyo right now?"),
]


def raw_probe():
    """One raw streaming request: confirm reasoning_content shows up."""
    body = {"model": MODEL,
            "messages": [{"role": "user", "content": "What is 27 times 43? "
                                                     "Think it through."}],
            "stream": True}
    t0 = time.time()
    r = requests.post(f"{chat.BASE}/chat/completions", json=body,
                      stream=True, timeout=300)
    r.raise_for_status()
    reasoning, content = 0, 0
    ttft = None
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode()
        if not line.startswith("data: "):
            continue
        line = line[6:]
        if line.strip() == "[DONE]":
            break
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            rc = delta.get("reasoning_content")
            if rc:
                reasoning += len(rc)
            c = delta.get("content")
            if c:
                if ttft is None:
                    ttft = time.time() - t0
                content += len(c)
    print(f"probe: reasoning_chars={reasoning} content_chars={content} "
          f"ttft={ttft:.2f}s total={time.time() - t0:.2f}s")
    return reasoning > 0


def main():
    system = chat.build_system(open(chat.SYSTEM_PROMPT_FILE).read().strip())
    print(f"warming up {MODEL} (evicts the previously resident model)...",
          flush=True)
    t0 = time.time()
    requests.post(f"{chat.BASE}/chat/completions",
                  json={"model": MODEL,
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 1, "stream": False},
                  timeout=600)
    print(f"warm-up done in {time.time() - t0:.1f}s\n", flush=True)

    if not raw_probe():
        print("FAIL: no reasoning_content in stream — is the -call variant "
              "running with --reasoning-effort low?")
        sys.exit(1)

    ok = True
    for name, prompt in PROMPTS:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}]
        tokens, tool_rounds = [], []
        t0 = time.time()
        ttft = None

        def on_token(tok, _t0=t0):
            nonlocal ttft
            if ttft is None:
                ttft = time.time() - _t0
            tokens.append(tok)

        def on_tool(spoke=False):
            tool_rounds.append(spoke)

        reply = chat.run_turn(messages,
                              on_sentence=lambda s: None,
                              on_tool=on_tool,
                              on_token=on_token)
        elapsed = time.time() - t0
        reply = (reply or "").strip()
        status = "ok" if reply else "EMPTY"
        if not reply:
            ok = False
        print(f"[{name}] {status} ttft={ttft:.2f}s total={elapsed:.2f}s "
              f"tools={len(tool_rounds)} reply={reply[:120]!r}")

    print("\nLIVE CALL CHECK", "OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
