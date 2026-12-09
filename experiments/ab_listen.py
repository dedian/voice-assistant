#!/usr/bin/env python3
"""A/B voice comparison: plays voice samples in rotating rounds.

Usage: .venv/bin/python ab_listen.py af_heart af_sky af_nova [--rounds 3] [--gap 1.0]

Order rotates each round (position bias control). Prints the schedule first.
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
import time

import numpy as np
import sounddevice as sd
from scipy.io import wavfile


def load(path: str):
    sr, d = wavfile.read(path)
    if d.dtype == np.int16:
        d = d.astype(np.float32) / 32768
    elif d.dtype == np.int32:
        d = d.astype(np.float32) / 2147483648
    return sr, d.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voices", nargs="+")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--gap", type=float, default=1.0)
    args = ap.parse_args()

    clips = [(v, *load(str(DATA / "voice_samples" / f"{v}.wav"))) for v in args.voices]
    n = len(clips)
    rounds = [clips[r:] + clips[:r] for r in range(args.rounds)]

    print("Schedule:")
    for i, r in enumerate(rounds, 1):
        print(f"  round {i}: " + " -> ".join(c[0] for c in r))
    print("Playing...", flush=True)
    time.sleep(1.0)

    for r in rounds:
        for v, sr, d in r:
            sd.play(d, sr)
            sd.wait()
            time.sleep(args.gap)
    print("Done.")


if __name__ == "__main__":
    main()
