#!/usr/bin/env python3
"""Repro: what does Breeze do with punctuation-only / degenerate sentence pieces,
and where does the 'random noise around periods' in normal text come from?

Mimics the server's stream-TTS path exactly: one BreezeWSSession per "turn",
pieces fed in the order chat._flush() would emit them (a 'flush' piece each),
audio saved per case + per piece, then transcribed with Parakeet for a first
'listen'. A repeated case checks whether the fixed seed (42) makes identical
text produce identical audio (determinism).

Usage:
    cd voice-assistant
    .venv/bin/python experiments/breeze_period_repro.py

Output: experiments/data/breeze_period_repro/<label>.wav + results.json
"""
import json
import os
import sys
import time

import numpy as np
from scipy.io import wavfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tts import BreezeSynthesizer, BreezeWSSession, speakable  # noqa: E402
from stt import transcribe  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "data", "breeze_period_repro")
os.makedirs(OUT, exist_ok=True)

# (label, [pieces]) — pieces = what chat._flush() would hand to TTS, in order.
# A piece ending in ". " etc. is a mid-turn flush; the last piece of a turn is
# usually a bare sentence (tail flush, no trailing space).
CASES = [
    # --- degenerate punctuation (the reported '.........' repro) ---
    ("periods9", ["........."]),
    ("periods5", ["....."]),
    ("period1", ["."]),
    ("ellipsis3", ["..."]),
    ("hello_period", ["Hello."]),
    ("hello_double", ["Hello.."]),
    ("hello_ellipsis", ["Hello..."]),
    ("wait_ellipsis", ["Wait...", "I mean, hello."]),
    ("two_sents", ["Hello.", "World."]),
    ("excl", ["Hi!", "Bye!"]),
    ("tag_only", ["(sighs)"]),
    ("commas", ["Hello, world, goodbye."]),
    # --- normal text (where the 'random noise' was also heard) ---
    ("normal3", ["The weather is nice today.",
                 "It is sunny and warm.",
                 "I think we should go outside."]),
    ("normal1", ["The weather is nice today. It is sunny and warm. "
                 "I think we should go outside."]),
    ("ellipsis_char", ["Wait… I didn't expect that."]),   # U+2026 + curly quote
    ("emdash", ["Well — that's surprising."]),            # U+2014
    ("quotes_curly", ["I said 'hello' to her."]),         # U+2018/2019
    ("quotes_straight", ["I said 'hello' to her."]),      # control: straight quotes
    ("quotes_dcurly", ['I said "hello" to her.']),        # U+201C/201D
    ("quotes_dstraight", ['I said "hello" to her.']),     # control
    ("numbers", ["There are 3 of us."]),
    ("unterminated", ["This is a sentence with no period"]),
    # --- LLM 'beat' punctuation: a lone run of dots on its own line, which
    # chat._flush turns into its own piece ('.\n' is a terminator) ---
    ("beat_dots", ["...", "I'll be right back."]),
    ("beat_dots2", ["..", "I'll be right back."]),
    ("beat_ellipsis_u", ["…", "I'll be right back."]),    # lone U+2026
    ("dots2", [".."]),
    ("dots6", ["......"]),
    ("dots7", ["......."]),
    ("dots10", [".........."]),
    ("tag_laughs", ["(laughs)"]),
]

# Run again to check determinism (seed=42 is sent on every start).
REPEAT = ("normal3", ["The weather is nice today.",
                      "It is sunny and warm.",
                      "I think we should go outside."])


def run_case(synth, label, pieces):
    t0 = time.time()
    sess = BreezeWSSession(synth)
    sess.open()
    for p in pieces:
        print(f"[{label}] feed {p!r} -> speakable {speakable(p)!r}", flush=True)
        sess.feed(p)
    sess.end()
    frames = []
    speaking_at = []  # s16 sample offset where each 'speaking' arrived
    while True:
        try:
            msg = sess.recv(timeout=120)
        except TimeoutError:
            print(f"[{label}] TIMEOUT waiting for done", flush=True)
            break
        if isinstance(msg, bytes):
            frames.append(msg)
        else:
            m = json.loads(msg)
            if m.get("type") == "speaking":
                speaking_at.append(sum(len(f) for f in frames) // 2)
            elif m.get("type") == "done":
                break
            elif m.get("type") == "error":
                print(f"[{label}] server error: {m}", flush=True)
                break
    sess.close()
    pcm16 = np.frombuffer(b"".join(frames), dtype="<i2") if frames else np.zeros(0, "<i2")
    path = os.path.join(OUT, f"{label}.wav")
    if pcm16.size:
        wavfile.write(path, 24000, pcm16)
    audio = pcm16.astype(np.float32) / 32768.0
    dur = len(pcm16) / 24000.0
    # 50 ms RMS profile (1200 samples @ 24 kHz) — where is the energy?
    win = 1200
    rms = [round(float(np.sqrt(np.mean(a * a))), 4)
           for a in (audio[i:i + win] for i in range(0, len(audio), win))
           if len(a) == win]
    # Per-piece slices (at 'speaking' boundaries) + per-piece STT.
    piece_texts = []
    bounds = [0] + speaking_at + [len(pcm16)]
    for i in range(len(bounds) - 1):
        seg = pcm16[bounds[i]:bounds[i + 1]]
        if len(seg) < int(24000 * 0.15):
            piece_texts.append("(short/silent)")
            continue
        seg_path = os.path.join(OUT, f"{label}_p{i + 1}.wav")
        wavfile.write(seg_path, 24000, seg)
        text, _, _ = transcribe(seg_path)
        piece_texts.append(text)
    if pcm16.size:
        full_text, stt_el, _ = transcribe(path)
    else:
        full_text, stt_el = "(no audio)", 0.0
    rec = dict(label=label, pieces=pieces,
               speakable=[speakable(p) for p in pieces],
               n_speaking=len(speaking_at),
               speaking_at_samples=speaking_at,
               duration=round(dur, 3),
               wall_s=round(time.time() - t0, 1),
               rms50ms=rms, stt=full_text,
               piece_stt=piece_texts)
    print(f"[{label}] {dur:.2f}s audio, {len(speaking_at)} piece(s), "
          f"wall {rec['wall_s']}s, STT: {full_text!r}", flush=True)
    print(f"[{label}] piece STT: {piece_texts}", flush=True)
    return rec, pcm16


def main():
    synth = BreezeSynthesizer(voice="mika")
    results = []
    first_pcm = {}
    for label, pieces in CASES:
        rec, pcm = run_case(synth, label, pieces)
        results.append(rec)
        first_pcm[label] = pcm
        time.sleep(0.2)
    # Determinism check: same text, same seed, fresh sessions.
    label, pieces = REPEAT
    base = first_pcm[label]
    for n in (2, 3):
        rec, pcm = run_case(synth, f"{label}_r{n}", pieces)
        if pcm.size and base.size:
            same_len = pcm.size == base.size
            diff = float(np.max(np.abs(pcm.astype(np.int32) -
                                       base[:min(pcm.size, base.size)].astype(np.int32)))) \
                if same_len else float("nan")
        else:
            same_len, diff = (pcm.size == base.size), float("nan")
        rec["determinism_vs_r1"] = dict(same_length=same_len, max_abs_sample_diff=diff)
        results.append(rec)
        print(f"[{label}_r{n}] determinism vs r1: same_len={same_len} "
              f"max_diff={diff}", flush=True)
        time.sleep(0.2)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} clips to {OUT}")


if __name__ == "__main__":
    main()
