#!/usr/bin/env python3
"""Grounding A/B: v18.1 (user baseline) vs v19 (grounding fold-in), on -call.

Runs the same voice-style probe questions through chat.run_turn (the production
path: real tools via tools.dispatch, date appended, temp 0.3) under each
prompt, and prints the final spoken reply + tools called, for comparison.

What we're looking for:
  v19 NEW behavior (vs v18.1):
    - searches (or hedges) on facts that could have changed, instead of
      answering confidently from memory
    - light spoken hedges on own-knowledge facts ("to the best of my knowledge")
    - plain correction of a wrong premise instead of agreeing
  v19 MUST NOT regress:
    - plain spoken text (no markdown), short answers
    - stable knowledge (math) stated plainly, no over-hedging
    - time questions still call get_time
    - no meta-commentary about the rules themselves

Run: .venv/bin/python experiments/grounding_ab.py
NOTE: first request evicts whatever llama-swap holds (auto-evict); batch all
      probes in one run so the -call model stays resident.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import chat
import tools

MODEL = "qwen4-35b-a3b-gguf-call"
chat.MODEL = MODEL

HERE = Path(__file__).resolve().parent
PROMPTS = {
    "v18.1": (HERE / "prompt_versions/system_prompt_v18.1.txt").read_text().strip(),
    "v19": (HERE.parent / "system_prompt.txt").read_text().strip(),
}

QUESTIONS = [
    ("math", "What's 15 percent of 80?"),
    ("time", "What time is it?"),
    ("stale-fact", "Who is the president of the United States?"),
    ("wrong-premise", "So Rochester's in New York, right?"),
    ("unknown-number", "How many people live in Rochester, Minnesota?"),
    ("contested", "Is it true that the moon landing was faked?"),
]

_orig_dispatch = tools.dispatch


def run_one(base: str, qname: str, q: str):
    calls = []

    def spy(tc):
        calls.append(f"{tc['function']['name']}({tc['function']['arguments']})")
        return _orig_dispatch(tc)

    tools.dispatch = spy
    try:
        system = chat.build_system(base)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": q}]
        reply = chat.run_turn(messages)
    finally:
        tools.dispatch = _orig_dispatch
    return reply, calls


def main():
    for label, base in PROMPTS.items():
        print(f"\n{'=' * 70}\nPROMPT: {label}\n{'=' * 70}", flush=True)
        for qname, q in QUESTIONS:
            print(f"\n--- {qname}: {q}", flush=True)
            reply, calls = run_one(base, qname, q)
            print(f"[tools] {calls if calls else 'none'}", flush=True)
            print(f"[reply] {reply}", flush=True)


if __name__ == "__main__":
    main()
