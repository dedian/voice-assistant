#!/usr/bin/env python3
"""A/B: per-sentence streaming synthesis vs whole-response synthesis.

Mode A (stream): split on sentence boundaries (same heuristic as chat.py),
synthesize each sentence in a separate Kokoro call, concatenate.
Mode B (whole): one Kokoro call for the full text.

Saves both WAVs per text, prints timing, then plays each A/B pair for
listening. Use multi-sentence texts — with one sentence the modes are
identical.

Usage: .venv/bin/python ab_streaming.py [--voice af_heart] [--no-play]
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
import os
import time
import warnings

import numpy as np
from scipy.io import wavfile

warnings.filterwarnings("ignore")

REPO_ID = "hexgrad/Kokoro-82M"
OUT = str(DATA / "ab_streaming")

TEXTS = {
    "eggs": (
        "Here's the thing about boiling eggs. Start them in cold water, not "
        "boiling — that's what keeps the shell from cracking. Once it comes to "
        "a boil, give them ten minutes for soft, twelve for hard. Then straight "
        "into ice water so they're easy to peel."
    ),
    "da_vinci": (
        "Leonardo da Vinci is a great pick. He kept notebooks on everything — "
        "anatomy, flight, hydraulics, even recipes. The crazy part is he wrote "
        "in mirror script, so you had to read it with a mirror. I'd love to "
        "see how his mind connected all of it."
    ),
    "tomatoes": (
        "Do you want the short answer or the long one? The short one is: it "
        "depends on the soil. The long one involves pH, drainage, and whether "
        "your tomatoes are determinate or indeterminate. Which way do you "
        "want to go?"
    ),
}


def split_sentences(text: str) -> list[str]:
    """Same heuristic as chat.py: terminator followed by space (or end)."""
    out, buf = [], text
    while True:
        idx = -1
        for term in (". ", "! ", "? ", ".\n", "!\n", "?\n"):
            i = buf.find(term)
            if i != -1 and (idx == -1 or i < idx):
                idx = i
        if idx == -1:
            break
        out.append(buf[: idx + 1].strip())
        buf = buf[idx + 2 :]
    if buf.strip():
        out.append(buf.strip())
    return out


class Synth:
    def __init__(self, voice: str, device="auto"):
        from tts import pick_device

        self.voice = voice
        self.device = pick_device(device)
        self.pipe = None

    def render(self, text: str) -> np.ndarray:
        if self.pipe is None:
            from kokoro import KPipeline

            print(f"[ab] loading Kokoro on {self.device}...")
            self.pipe = KPipeline(repo_id=REPO_ID, lang_code="a", device=self.device)
        gen = self.pipe(text, voice=self.voice, speed=1.0)
        chunks = [c[2] for c in gen]
        return np.concatenate(chunks)


def save_wav(path: str, audio: np.ndarray, sr: int = 24000):
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    wavfile.write(path, sr, pcm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--no-play", action="store_true")
    args = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    synth = Synth(args.voice)
    sr = 24000
    pairs = []

    for name, text in TEXTS.items():
        sents = split_sentences(text)
        print(f"\n=== {name} ({len(sents)} sentences) ===")

        # Mode A: per-sentence
        t0 = time.time()
        first = None
        audio_a = []
        for s in sents:
            ts = time.time()
            a = synth.render(s)
            if first is None:
                first = time.time() - t0
            audio_a.append(a)
            print(f"  A: {time.time()-ts:5.2f}s  {s[:60]}...")
        audio_a = np.concatenate(audio_a)
        total_a = time.time() - t0

        # Mode B: whole
        t0 = time.time()
        audio_b = synth.render(text)
        total_b = time.time() - t0

        pa = f"{OUT}/{name}_A_stream.wav"
        pb = f"{OUT}/{name}_B_whole.wav"
        save_wav(pa, audio_a)
        save_wav(pb, audio_b)
        pairs.append((name, pa, pb))
        print(f"  A: {total_a:5.2f}s synth, {len(audio_a)/sr:4.1f}s audio (first sentence ready in {first:.2f}s)")
        print(f"  B: {total_b:5.2f}s synth, {len(audio_b)/sr:4.1f}s audio (first audio ready in {total_b:.2f}s)")

    if not args.no_play:
        import sounddevice as sd

        print("\nPlaying each pair: A (stream) then B (whole)...")
        time.sleep(0.5)
        for name, pa, pb in pairs:
            for tag, p in (("A", pa), ("B", pb)):
                a, _ = wavfile.read(p)[::-1]  # (sr, data) -> (data, sr)
                print(f"--- {name} {tag} ---", flush=True)
                sd.play(a.astype(np.float32) / 32768, sr)
                sd.wait()
                time.sleep(0.8)
        print("Done. WAVs in", OUT)


if __name__ == "__main__":
    main()
