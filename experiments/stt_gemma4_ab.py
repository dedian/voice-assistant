"""A/B: gemma4-12b audio transcription (STT) vs faster-whisper (current STT).

Feasibility test for using gemma4-12b as both the brain AND the STT engine
(one model loaded, no separate Whisper). Synthesizes assistant-style utterances
with our own Kokoro TTS (known ground truth), then transcribes each with:
  (a) gemma4-12b via llama-server's OpenAI /v1/audio/transcriptions, and
  (b) faster-whisper via stt.py (the current production STT).

Reports word-error-rate (vs ground truth) and wall-clock time side by side.

NOTE: the first gemma request loads the 12B model (evicts whatever is resident,
e.g. qwen4-35b) — warmup time is reported separately and excluded from per-utterance
timing.

Usage:
    .venv/bin/python experiments/stt_gemma4_ab.py
"""
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import requests
from scipy.io import wavfile
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))  # voice-assistant root

import stt  # noqa: E402  (current STT + wer())
from tts import Synthesizer, SAMPLE_RATE as TTS_SR  # noqa: E402

BASE = "http://localhost:8001/v1"
GEMMA = "gemma4-12b-gguf"
TARGET_SR = 16000  # what both STT engines want
OUT_DIR = _HERE / "results"

# Assistant-style utterances: short, representative, written-form == spoken-form
# (no digits/symbols, so WER against ground truth is meaningful).
UTTERANCES = [
    "What's the time in Rochester?",
    "What's the weather going to be like today?",
    "Remind me to check the oven in a few minutes.",
    "Turn on the living room lights and close all the downstairs doors.",
    "Search for the best Italian restaurant near me and add it to my list.",
]


def to_16k_wav(audio24: np.ndarray) -> bytes:
    """float32 mono @24kHz -> 16kHz mono 16-bit PCM WAV bytes."""
    g = np.gcd(TTS_SR, TARGET_SR)
    a16 = resample_poly(audio24, TARGET_SR // g, TTS_SR // g).astype(np.float32)
    pcm = (np.clip(a16, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, TARGET_SR, pcm)
    return buf.getvalue()


# Without a transcription-enforcing prompt, gemma4 sometimes ANSWERS the audio
# (questions/imperatives) instead of transcribing it. This prompt fixes that.
TRANSCRIBE_PROMPT = (
    "Transcribe the audio verbatim. Output only what is spoken, nothing else."
)


def transcribe_gemma(wav_bytes: bytes, model: str = GEMMA, timeout: int = 300,
                     prompt: str | None = TRANSCRIBE_PROMPT) -> str:
    """POST to llama-server's OpenAI-compatible transcription endpoint."""
    data = {"model": model, "language": "en"}
    if prompt:
        data["prompt"] = prompt
    r = requests.post(
        f"{BASE}/audio/transcriptions",
        files={"file": ("utt.wav", wav_bytes, "audio/wav")},
        data=data,
        timeout=timeout,
    )
    r.raise_for_status()
    try:
        return r.json().get("text", "").strip()
    except ValueError:
        return r.text.strip()


def warmup(wav_bytes: bytes, model: str = GEMMA, retries: int = 30) -> float:
    """Trigger model load (evicts resident model). Returns seconds to first success."""
    t0 = time.time()
    last = None
    for i in range(retries):
        try:
            transcribe_gemma(wav_bytes, model, timeout=300)
            return time.time() - t0
        except Exception as e:  # model loading / connection errors
            last = e
            time.sleep(2)
    raise RuntimeError(f"gemma warmup failed after {retries} tries: {last}")


def main():
    print("synthesizing utterances with Kokoro TTS...", flush=True)
    synth = Synthesizer(device="auto")
    wavs = {}
    for u in UTTERANCES:
        a24 = synth.synthesize(u)
        wavs[u] = to_16k_wav(a24)
        dur = len(a24) / TTS_SR
        print(f"  [{dur:4.1f}s] {u}", flush=True)

    # warmup: load gemma4 (this evicts the resident model, e.g. qwen4-35b)
    print(f"\nwarming up {GEMMA} (loads 12B model, evicts resident model)...", flush=True)
    load_s = warmup(wavs[UTTERANCES[0]])
    print(f"  model ready in {load_s:.1f}s\n", flush=True)

    print(f"loading faster-whisper ({stt.DEFAULT_MODEL})...", flush=True)
    stt.get_model()

    print(f"\n{'='*78}")
    print(f"{'utterance':38s} {'whisper WER':>12s} {'gemma4 WER':>12s}")
    print(f"{'='*78}")
    results = []
    w_sum = {"whisper": 0.0, "gemma": 0.0}
    t_sum = {"whisper": 0.0, "gemma": 0.0}
    for u in UTTERANCES:
        wav_bytes = wavs[u]
        # faster-whisper (current STT) — decode 16k WAV bytes to a float32 ndarray
        _, pcm = wavfile.read(io.BytesIO(wav_bytes))
        a16 = pcm.astype(np.float32) / 32768.0
        wt, wtime, _ = stt.transcribe(a16)
        # gemma4
        g0 = time.time()
        gt = transcribe_gemma(wav_bytes)
        gtime = time.time() - g0

        ww = stt.wer(u, wt)
        gw = stt.wer(u, gt)
        w_sum["whisper"] += ww
        w_sum["gemma"] += gw
        t_sum["whisper"] += wtime
        t_sum["gemma"] += gtime
        results.append({"utt": u, "whisper": wt, "gemma": gt,
                        "whisper_wer": ww, "gemma_wer": gw,
                        "whisper_s": wtime, "gemma_s": gtime})
        print(f"{u[:38]:38s} {ww:>11.1%} {gw:>11.1%}")
        print(f"    ref:    {u}")
        print(f"    whisper:{' ':8s}{wt}   ({wtime:.2f}s)")
        print(f"    gemma4: {' ':8s}{gt}   ({gtime:.2f}s)")
        print()

    n = len(UTTERANCES)
    print(f"{'='*78}")
    print(f"avg WER   whisper: {w_sum['whisper']/n:.1%}   gemma4: {w_sum['gemma']/n:.1%}")
    print(f"avg time  whisper: {t_sum['whisper']/n:.2f}s   gemma4: {t_sum['gemma']/n:.2f}s")
    print(f"(gemma4 load/warmup excluded from per-utterance time; took {load_s:.1f}s)")

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / "stt_gemma4_ab.json"
    out.write_text(json.dumps({"load_s": load_s, "results": results}, indent=2))
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()