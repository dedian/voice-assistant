"""A/B: small.en vs turbo (large-v3-turbo) on clean + noisy audio.

Reproduces the "dropped words" stress test from the STT noise-floor probing,
but compares the two model sizes at the same (new default) beam_size=5.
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

import numpy as np
from faster_whisper import WhisperModel
from stt import load_wav, wer, BEAM_SIZE
from ab_streaming import TEXTS


def add_noise(sig, snr_db, seed=0):
    sp = float(np.mean(sig ** 2))
    n_pow = sp / (10 ** (snr_db / 10.0))
    rng = np.random.default_rng(seed)
    return (sig + rng.normal(0, np.sqrt(n_pow), sig.shape)).astype(np.float32)


def run(model, audio, beam):
    segs, _ = model.transcribe(audio, language="en", beam_size=beam,
                               vad_filter=False, condition_on_previous_text=False)
    return " ".join(s.text.strip() for s in segs)


def main():
    print(f"beam_size={BEAM_SIZE}  (loading small.en, cached)")
    small = WhisperModel("small.en", device="cpu", compute_type="int8")
    print("loading turbo (~1.6 GB download on first run)...")
    turbo = WhisperModel("turbo", device="cpu", compute_type="int8")
    print("both loaded.\n")

    for key in ("da_vinci", "eggs", "tomatoes"):
        ref = TEXTS[key]
        clean = load_wav(str(DATA / "ab_streaming" / f"{key}_B_whole.wav"))
        print(f"=== {key} ===")
        print(f"{'SNR':>8s}  {'small.en':>9s}  {'turbo':>9s}")
        for snr in (None, 3, 0, -3):
            audio = clean if snr is None else add_noise(clean, snr)
            label = "clean" if snr is None else f"{snr:+d} dB"
            w_small = wer(ref, run(small, audio, BEAM_SIZE))
            w_turbo = wer(ref, run(turbo, audio, BEAM_SIZE))
            print(f"{label:>8s}  {w_small:9.1%}  {w_turbo:9.1%}")
        print()


if __name__ == "__main__":
    main()
