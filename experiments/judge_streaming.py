#!/usr/bin/env python3
"""Pairwise judge: per-sentence stream (A) vs whole-response (B) synthesis.

Same text, two synthesis modes. N matches per pair with shuffled order.
WAVs come from ab_streaming/ (run ab_streaming.py --no-play first).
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

import base64
import json
import random
import time

import numpy as np
import requests
from scipy.io import wavfile

BASE = "http://localhost:8001/v1"
MODEL = "gemma4-12b-gguf-noreasoning"
N_MATCHES = 5
SR = 24000

RUBRIC = (
    'You will hear TWO spoken versions of the same multi-sentence reply. '
    "They differ only in how they were synthesized. Judge ONLY the delivery: "
    "does the speech flow naturally as one continuous utterance? Listen for "
    "seams, restarts, unnatural breaks, or dead air BETWEEN sentences. "
    "Which version sounds more like a person speaking one connected thought? "
    'Respond with JSON only: {"winner": "A" or "B" or "tie", "reason": "<one sentence>"}'
)


def b64wav(path: str) -> str:
    # whole file (RIFF header + frames), not just frames
    return base64.b64encode(open(path, "rb").read()).decode()


def judge_pair(b64_a: str, b64_b: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": RUBRIC},
                    {"type": "text", "text": "--- Version A ---"},
                    {"type": "input_audio", "input_audio": {"data": b64_a, "format": "wav"}},
                    {"type": "text", "text": "--- Version B ---"},
                    {"type": "input_audio", "input_audio": {"data": b64_b, "format": "wav"}},
                ],
            }
        ],
        "max_tokens": 200,
    }
    r = requests.post(BASE + "/chat/completions", json=body, timeout=120)
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"].strip()
    try:
        d = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
        w = str(d.get("winner", "")).strip().lower()[:1]
        d["winner"] = w if w in ("a", "b") else "tie"
        return d
    except (ValueError, KeyError):
        return {"winner": "tie", "reason": f"unparsed: {txt[:80]}"}


def main():
    pairs = ["eggs", "da_vinci", "tomatoes"]
    results = {}
    for name in pairs:
        a = b64wav(str(DATA / "ab_streaming" / f"{name}_A_stream.wav"))
        b = b64wav(str(DATA / "ab_streaming" / f"{name}_B_whole.wav"))
        wins = {"A": 0, "B": 0, "tie": 0}
        reasons = []
        for i in range(N_MATCHES):
            flip = random.random() < 0.5
            t0 = time.time()
            d = judge_pair(a, b) if flip else judge_pair(b, a)
            w = d["winner"]
            # map back to real labels
            real = {"a": "A", "b": "B", "tie": "tie"}[w] if flip else {"a": "B", "b": "A", "tie": "tie"}[w]
            wins[real] += 1
            reasons.append((real, d.get("reason", "")))
            print(f"  [{name}] m{i+1} ({time.time()-t0:.1f}s): {real} — {d.get('reason','')[:90]}")
        results[name] = wins
        print(f"{name}: {wins}\n")

    with open(DATA / "ab_streaming" / "judge_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
