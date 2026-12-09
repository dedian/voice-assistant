#!/usr/bin/env python3
"""Prosody tuning loop.

Holds the voice constant (af_heart) and varies the levers we actually control:
  - system-prompt punctuation/style instructions (LLM output)
  - Kokoro TTS speed

Each candidate is rendered through Kokoro on a fixed set of prompts, then judged
by gemma4-12b (audio input via mmproj) on spoken delivery only.

Two judging modes:
  absolute (default): score each sample 0-10
  --pairwise:        compare candidates head-to-head, shuffled order, win matrix

Usage:
  .venv/bin/python prosody_tune.py            # absolute scores
  .venv/bin/python prosody_tune.py --pairwise # pairwise win matrix

All sample WAVs are saved to prosody_test/ so you can listen.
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
import base64
import io
import itertools
import json
import os
import random
import time
import warnings

import numpy as np
import requests
from scipy.io import wavfile

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

BASE = "http://localhost:8001/v1/chat/completions"
MODEL = "gemma4-12b-gguf-noreasoning"
REPO_ID = "hexgrad/Kokoro-82M"
SAMPLE_RATE = 24000

TODAY = time.strftime("Today is %A, %B %d, %Y.")
BASE_SYSTEM = open(f"{_root}/system_prompt.txt").read().strip()

# Candidate = baseline prompt + style instruction. "faster" isolates the TTS
# speed lever (same text instructions as baseline, different speed).
CANDIDATES = {
    "baseline": "",
    "pauses": " Use ellipses (...) for trailing thoughts and semicolons for medium-length pauses between related ideas. Vary your sentence length.",
    "rhythm": " Vary sentence length dramatically: mix very short punchy sentences with longer flowing ones. End punchy sentences with periods so they land.",
    "conversational": " Write exactly how people talk: contractions, fragments, trailing thoughts. Use commas for breath pauses, and question marks when genuinely asking something.",
    "faster": "",
}
SPEEDS = {"faster": 1.15}

PROMPTS = [
    "What's the weather like in your part of the world today?",
    "Tell me something interesting that happened this week.",
    "If you could have dinner with anyone, who would it be and why?",
]

ABS_RUBRIC = (
    'The user asked a voice assistant: "{q}". The assistant\'s spoken reply follows. '
    "Judge ONLY the spoken delivery — prosody: pitch variation, rhythm, pacing, "
    "naturalness, coherence across sentences. Ignore the content. "
    'Respond with JSON only: {"score": <integer 0-10>, "comment": "<one sentence>"}'
)

PAIR_RUBRIC = (
    'The user asked a voice assistant: "{q}". You will hear TWO spoken replies to '
    "that question, labeled A and B. Judge ONLY the spoken delivery — prosody: "
    "pitch variation, rhythm, pacing, naturalness. Ignore the content. "
    'Respond with JSON only: {"winner": "A" or "B" or "tie", "reason": "<one sentence>"}'
)


def llm_reply(system: str, user: str) -> str:
    r = requests.post(
        BASE,
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": 300,
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


class Synth:
    """Lazy Kokoro pipeline (loaded once)."""

    def __init__(self, voice: str, device="auto"):
        from tts import pick_device

        self.voice = voice
        self.device = pick_device(device)
        self.pipe = None

    def render(self, text: str, speed: float = 1.0) -> np.ndarray:
        if self.pipe is None:
            from kokoro import KPipeline

            print(f"[tune] loading Kokoro on {self.device}...")
            self.pipe = KPipeline(repo_id=REPO_ID, lang_code="a", device=self.device)
        gen = self.pipe(text, voice=self.voice, speed=speed)
        chunks = [c for _, _, c in gen]
        return np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float32)


def to_b64wav(audio: np.ndarray, sr: int) -> str:
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    wavfile.write(buf, sr, pcm)
    return base64.b64encode(buf.getvalue()).decode()


def judge(question: str, b64: str, rubric: str) -> dict:
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": rubric.replace("{q}", question)},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ],
            }
        ],
        "max_tokens": 200,
    }
    r = requests.post(BASE, json=body, timeout=120)
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"].strip()
    try:
        return json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
    except (ValueError, KeyError):
        return {"raw": txt}


def judge_pair(question: str, b64_a: str, b64_b: str) -> dict:
    """Two-audio pairwise call. Returns {"winner": "A"|"B"|"tie", "reason": ...}."""
    body = {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": PAIR_RUBRIC.replace("{q}", question)},
                    {"type": "text", "text": "--- Reply A ---"},
                    {"type": "input_audio", "input_audio": {"data": b64_a, "format": "wav"}},
                    {"type": "text", "text": "--- Reply B ---"},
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


def generate_samples(synth: Synth, out: str) -> dict:
    """Generate + synthesize every candidate x prompt once. Returns samples dict."""
    samples = {}
    for cand, extra in CANDIDATES.items():
        system = f"{BASE_SYSTEM}{extra} {TODAY}"
        speed = SPEEDS.get(cand, 1.0)
        samples[cand] = []
        for i, q in enumerate(PROMPTS):
            t0 = time.time()
            text = llm_reply(system, q)
            audio = synth.render(text, speed)
            wav_path = f"{out}/{cand}_{i}.wav"
            wavfile.write(wav_path, SAMPLE_RATE, (np.clip(audio, -1, 1) * 32767).astype("<i2"))
            samples[cand].append({"text": text, "audio": audio, "wav": wav_path})
            print(f"[gen {cand:14s}] p{i} ({time.time()-t0:.1f}s)  {text[:70]!r}")
    return samples


def run_absolute(samples: dict, out: str):
    results = {c: [] for c in CANDIDATES}
    for cand in CANDIDATES:
        for i, q in enumerate(PROMPTS):
            d = judge(q, to_b64wav(samples[cand][i]["audio"], SAMPLE_RATE), ABS_RUBRIC)
            score = float(d.get("score", -1))
            comment = d.get("comment", d.get("raw", ""))
            results[cand].append({"prompt": i, "score": score, "comment": comment})
            print(f"[{cand:14s}] p{i} score={score:4.1f}  judge: {comment}")

    print("\n" + "=" * 60)
    print("ABSOLUTE SCOREBOARD (avg prosody score, 0-10)")
    print("=" * 60)
    ranked = sorted(CANDIDATES, key=lambda c: np.mean([r["score"] for r in results[c]]), reverse=True)
    for rank, cand in enumerate(ranked, 1):
        scores = [r["score"] for r in results[cand]]
        print(f" {rank}. {cand:14s} avg={np.mean(scores):5.2f}  per-prompt: {scores}")
    with open(f"{out}/results_absolute.json", "w") as f:
        json.dump(results, f, indent=2)


def run_pairwise(samples: dict, out: str, seed: int = 42):
    rng = random.Random(seed)
    cands = list(CANDIDATES)
    wins = {c: 0 for c in cands}
    ties = {c: 0 for c in cands}
    matrix = {a: {b: 0 for b in cands} for a in cands}  # matrix[a][b] = a's wins vs b
    details = []

    for c1, c2 in itertools.combinations(cands, 2):
        for i in range(len(PROMPTS)):
            q = PROMPTS[i]
            a_is_c1 = rng.random() < 0.5
            b64_c1 = to_b64wav(samples[c1][i]["audio"], SAMPLE_RATE)
            b64_c2 = to_b64wav(samples[c2][i]["audio"], SAMPLE_RATE)
            b64_a, b64_b = (b64_c1, b64_c2) if a_is_c1 else (b64_c2, b64_c1)
            d = judge_pair(q, b64_a, b64_b)
            w = d["winner"]
            # map A/B back to candidates
            winner_cand = (c1 if a_is_c1 else c2) if w == "a" else (c2 if a_is_c1 else c1) if w == "b" else None
            if winner_cand is None:
                ties[c1] += 1
                ties[c2] += 1
            else:
                loser = c2 if winner_cand == c1 else c1
                wins[winner_cand] += 1
                matrix[winner_cand][loser] += 1
            details.append({"pair": [c1, c2], "prompt": i, "a_is": c1 if a_is_c1 else c2,
                            "winner": winner_cand, "reason": d.get("reason", "")})
            label = winner_cand if winner_cand else "tie"
            print(f"[{c1:14s} vs {c2:14s}] p{i} -> {label:14s}  {d.get('reason','')[:80]}")

    print("\n" + "=" * 60)
    print("PAIRWISE SCOREBOARD (wins / ties, all prompts)")
    print("=" * 60)
    total = (len(cands) - 1) * len(PROMPTS)
    ranked = sorted(cands, key=lambda c: (-wins[c], -ties[c]))
    for rank, cand in enumerate(ranked, 1):
        losses = total - wins[cand] - ties[cand]
        print(f" {rank}. {cand:14s} wins={wins[cand]:2d}  ties={ties[cand]:2d}  losses={losses:2d}")
    print("\nHead-to-head (rows beat columns):")
    header = " " * 16 + "".join(f"{c[:6]:>8s}" for c in cands)
    print(header)
    for a in cands:
        row = f" {a:14s}"
        for b in cands:
            row += f"{'—':>8s}" if a == b else f"{matrix[a][b]:>8d}"
        print(row)
    with open(f"{out}/results_pairwise.json", "w") as f:
        json.dump({"wins": wins, "ties": ties, "matrix": matrix, "details": details}, f, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairwise", action="store_true", help="pairwise judging instead of absolute scores")
    ap.add_argument("--voice", default="af_heart", help="Kokoro voice (default af_heart)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = str(DATA / "prosody_test" / args.voice)
    os.makedirs(out, exist_ok=True)
    synth = Synth(args.voice)
    samples = generate_samples(synth, out)
    if args.pairwise:
        run_pairwise(samples, out, seed=args.seed)
    else:
        run_absolute(samples, out)
    print(f"\nSamples saved to {out}/ for listening.")


if __name__ == "__main__":
    main()
