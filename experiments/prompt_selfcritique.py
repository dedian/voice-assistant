#!/usr/bin/env python3
"""Iterative system-prompt self-critique.

Loads a system prompt file the same way chat.py does (appends today's date),
attaches the real tool schemas from tools.py, and asks the model — in a fresh
session — to critique its own system prompt:

    "Meta-question: I am working on your environment and improving your system
    prompt. Are there any ambiguities, contradictions, confusion, or
    inaccuracies you notice in the system prompt/tool descriptions?"

Usage (from voice-assistant/):
    .venv/bin/python experiments/prompt_selfcritique.py
    .venv/bin/python experiments/prompt_selfcritique.py --prompt experiments/prompt_versions/system_prompt_v18.txt
    .venv/bin/python experiments/prompt_selfcritique.py --model qwen4-35b-a3b-gguf-voice
"""
import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import requests

BASE = "http://localhost:8001/v1"
META_QUESTION = (
    "Meta-question: I am working on your environment and improving your system prompt. "
    "Are there any ambiguities, contradictions, confusion, or inaccuracies you notice "
    "in the system prompt/tool descriptions?"
)


def build_system(base: str) -> str:
    """Mirror of chat.build_system (keep in sync)."""
    today = date.today().strftime("%A, %B %d, %Y")
    return f"{base}\n\nToday is {today}."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="system_prompt.txt", help="path to the system prompt file")
    ap.add_argument("--model", default="qwen4-35b-a3b-gguf-call")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--temp", type=float, default=0.3, help="match chat.py")
    ap.add_argument("--no-tools", action="store_true", help="omit tool schemas")
    ap.add_argument("--timeout", type=float, default=300)
    args = ap.parse_args()

    base_prompt = Path(args.prompt).read_text().strip()
    system = build_system(base_prompt)

    tools = None
    if not args.no_tools:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import tools as va_tools  # noqa: E402  (registration side effect only)
        tools = va_tools.tools_schema()

    payload = {
        "model": args.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": META_QUESTION},
        ],
        "temperature": args.temp,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools

    t0 = time.time()
    r = requests.post(f"{args.base}/chat/completions", json=payload, timeout=args.timeout)
    r.raise_for_status()
    data = r.json()
    elapsed = time.time() - t0

    msg = (data.get("choices") or [{}])[0].get("message") or {}
    print(f"--- model: {args.model} | prompt: {args.prompt} | {elapsed:.1f}s ---")
    reasoning = msg.get("reasoning_content")
    if reasoning:
        print("\n[reasoning]\n" + reasoning.strip() + "\n")
    print("\n[response]\n" + (msg.get("content") or "").strip())
    usage = data.get("usage")
    if usage:
        print(f"\n[usage] {json.dumps(usage)}")


if __name__ == "__main__":
    main()
