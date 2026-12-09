#!/usr/bin/env python3
"""Pairwise voice ranking.

Round-robin pairwise judging of all voice_samples/*.wav by gemma4-12b
(audio input via mmproj). Judges the VOICE only — naturalness, warmth,
expressiveness, pleasantness as a voice assistant. Order shuffled per
match to kill position bias. Prints win matrix + ranking.

Usage: .venv/bin/python voice_judge.py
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
import glob
import io
import itertools
import json
import os
import random
import re
import time
import warnings

import numpy as np
import requests
from scipy.io import wavfile

warnings.filterwarnings("ignore")

BASE = "http://localhost:8001/v1/chat/completions"
MODEL = "gemma4-12b-gguf-noreasoning"
SAMPLES = str(DATA / "voice_samples")

RUBRIC = (
    "You will hear the SAME sentence read by two different TTS voices, labeled A and B. "
    "Judge ONLY the voice quality for a friendly voice assistant: naturalness, warmth, "
    "expressiveness, pleasantness, lack of robotic artifacts. Ignore the words spoken. "
    'Respond with JSON only: {"winner": "A" or "B" or "tie", "reason": "<one sentence>"}'
)


def to_b64wav(path: str) -> str:
    sr, d = wavfile.read(path)
    if d.dtype == np.float32:
        pcm = (np.clip(d, -1, 1) * 32767).astype("<i2")
    else:
        pcm = d.astype("<i2")
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return base64.b64encode(buf.getvalue()).decode()


def judge_pair(b64_a: str, b64_b: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": RUBRIC},
                    {"type": "text", "text": "--- Voice A ---"},
                    {"type": "input_audio", "input_audio": {"data": b64_a, "format": "wav"}},
                    {"type": "text", "text": "--- Voice B ---"},
                    {"type": "input_audio", "input_audio": {"data": b64_b, "format": "wav"}},
                ],
            }
        ],
        "max_tokens": 200,
    }
    r = requests.post(BASE, json=body, timeout=120)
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
    files = sorted(glob.glob(f"{SAMPLES}/*.wav"))
    voices = [re.sub(r"\.wav$", "", os.path.basename(f)) for f in files]
    n = len(voices)
    print(f"[voice_judge] {n} voices, {n*(n-1)//2} matches")
    b64 = {v: to_b64wav(f) for v, f in zip(voices, files)}

    rng = random.Random(42)
    wins = {v: 0 for v in voices}
    ties = {v: 0 for v in voices}
    matrix = {a: {b: 0 for b in voices} for a in voices}
    details = []
    t0 = time.time()

    matches = list(itertools.combinations(voices, 2))
    for k, (v1, v2) in enumerate(matches, 1):
        a_is_v1 = rng.random() < 0.5
        b64_a, b64_b = (b64[v1], b64[v2]) if a_is_v1 else (b64[v2], b64[v1])
        d = judge_pair(b64_a, b64_b)
        w = d["winner"]
        winner = (v1 if a_is_v1 else v2) if w == "a" else (v2 if a_is_v1 else v1) if w == "b" else None
        if winner is None:
            ties[v1] += 1
            ties[v2] += 1
        else:
            loser = v2 if winner == v1 else v1
            wins[winner] += 1
            matrix[winner][loser] += 1
        details.append({"pair": [v1, v2], "winner": winner, "reason": d.get("reason", "")})
        if k % 10 == 0 or k == len(matches):
            print(f"  {k}/{len(matches)} matches  ({time.time()-t0:.0f}s elapsed)")
        time.sleep(0.2)

    print("\n" + "=" * 60)
    print(f"VOICE RANKING (round-robin, {n} voices)")
    print("=" * 60)
    ranked = sorted(voices, key=lambda v: (-wins[v], -ties[v]))
    for rank, v in enumerate(ranked, 1):
        losses = (n - 1) - wins[v] - ties[v]
        print(f" {rank:2d}. {v:12s} wins={wins[v]:2d}  ties={ties[v]:2d}  losses={losses:2d}")

    print("\nHead-to-head (rows beat columns):")
    short = {v: v[:8] for v in voices}
    print(" " * 12 + "".join(f"{short[v]:>9s}" for v in voices))
    for a in voices:
        row = f" {short[a]:10s}"
        for b in voices:
            row += f"{'—':>9s}" if a == b else f"{matrix[a][b]:>9d}"
        print(row)

    with open(f"{SAMPLES}/results.json", "w") as f:
        json.dump({"wins": wins, "ties": ties, "matrix": matrix, "details": details}, f, indent=2)
    print(f"\nResults saved to {SAMPLES}/results.json")


if __name__ == "__main__":
    main()
