"""Unit test for vad.VadGate using our own TTS as the "voice".

Verifies the endpointing state machine on synthetic streams (no mic needed):
  * speech + trailing silence  -> exactly one utterance, right length
  * pure silence               -> no utterance
  * sub-MIN_SPEECH blip        -> dropped
  * overlong utterance         -> force-ended near MAX_UTTERANCE_MS

Run: .venv/bin/python experiments/test_vad.py
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tts import Synthesizer  # noqa: E402
from vad import (MAX_UTTERANCE_MS, TRAILING_SILENCE_MS,  # noqa: E402
                 VadGate)

SR = 16000
CHUNK = 1600  # 100 ms


def to_16k(audio24k: np.ndarray) -> np.ndarray:
    g = np.gcd(24000, SR)
    return resample_poly(audio24k, SR // g, 24000 // g).astype(np.float32)


def stream(parts: list[tuple[np.ndarray, float]]) -> list[np.ndarray]:
    """Feed (audio, silence_after_s) segments in 100 ms chunks; collect endpoints."""
    gate = VadGate()
    out = []
    for audio, silence in parts:
        for a in (audio, np.zeros(int(silence * SR), np.float32)):
            for i in range(0, len(a), CHUNK):
                out += gate.feed(a[i:i + CHUNK])
    return out


def main():
    synth = Synthesizer(device="cpu")
    speech = to_16k(synth.synthesize("The quick brown fox jumps over the lazy dog."))
    speech_s = len(speech) / SR
    print(f"speech: {speech_s:.2f}s @16k")
    blip = speech[:int(0.15 * SR)]
    # One long synthesis (>15s of near-continuous speech; concatenating
    # separate syntheses would add quiet tails that split the utterance).
    long_speech = to_16k(synth.synthesize(
        "The quick brown fox jumps over the lazy dog. " * 6))
    print(f"long speech: {len(long_speech) / SR:.1f}s")

    # 1. speech + 1s trailing silence -> one utterance of the right length
    t0 = time.time()
    utts = stream([(speech, 1.0)])
    dur = time.time() - t0
    assert len(utts) == 1, f"expected 1 utterance, got {len(utts)}"
    # The utterance must contain the whole speech (model-detected end may be
    # a bit before the audio's quiet tail) plus up to one trailing-silence
    # window. Exact length depends on where Silero sees speech end, so check
    # bounds, not an exact value; the e2e test checks the transcript.
    got = len(utts[0]) / SR
    lo, hi = speech_s - 0.1, speech_s + TRAILING_SILENCE_MS / 1000 + 0.3
    assert lo <= got <= hi, f"utterance {got:.2f}s outside [{lo:.2f}, {hi:.2f}]"
    print(f"1 ok: one utterance {got:.2f}s (speech {speech_s:.2f}s + tail), {dur:.1f}s total")

    # 2. pure silence -> nothing
    assert stream([(np.zeros(int(2 * SR), np.float32), 0)]) == []
    print("2 ok: silence produces no utterance")

    # 3. blip shorter than MIN_SPEECH_MS -> dropped
    assert stream([(blip, 1.0)]) == []
    print("3 ok: 0.15s blip dropped (< MIN_SPEECH_MS)")

    # 4. overlong utterance -> force-ended near MAX_UTTERANCE_MS
    utts = stream([(long_speech, 0)])
    assert len(utts) == 1, f"expected 1 force-ended utterance, got {len(utts)}"
    got = len(utts[0]) / SR
    assert abs(got - MAX_UTTERANCE_MS / 1000) < 0.5, f"force-end at {got:.2f}s"
    print(f"4 ok: overlong utterance force-ended at {got:.2f}s")

    print("VAD OK")


if __name__ == "__main__":
    main()