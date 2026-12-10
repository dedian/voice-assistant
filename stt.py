"""STT: faster-whisper transcription (CPU, int8).

Model: turbo (large-v3-turbo) by default — most noise-robust (halves WER at low
SNR vs small.en), ~1.6GB, still fast on CPU int8. Override with STT_MODEL env
var (e.g. "small.en" for a lighter ~244MB model, "medium", "large-v3").

Usage:
    .venv/bin/python stt.py                        # benchmark on ab_streaming WAVs (known ground truth)
    .venv/bin/python stt.py path/to/file.wav       # transcribe a single file
    .venv/bin/python stt.py --model medium         # different model size
"""
import argparse
import os
import re
import time

import numpy as np
from faster_whisper import WhisperModel
from scipy.io import wavfile
from scipy.signal import resample_poly

DEFAULT_MODEL = os.environ.get("STT_MODEL", "turbo")
BEAM_SIZE = int(os.environ.get("STT_BEAM_SIZE", "5"))  # 1=fastest, 5=more accurate
DEVICE = "cpu"
COMPUTE = "int8"
TARGET_SR = 16000  # faster-whisper expects 16kHz float32 mono when given an array

import threading

_model = None
_model_lock = threading.Lock()


def get_model(size: str = DEFAULT_MODEL) -> WhisperModel:
    global _model
    with _model_lock:
        if _model is None:
            t0 = time.time()
            _model = WhisperModel(size, device=DEVICE, compute_type=COMPUTE)
            print(f"[stt] loaded {size} on {DEVICE} ({COMPUTE}) in {time.time()-t0:.1f}s")
    return _model


def load_wav(path: str) -> np.ndarray:
    """Load a WAV file as float32 mono at 16kHz (the faster-whisper array interface).

    Bypasses faster-whisper's av.open file decode (PyAV 19 dropped the
    metadata_errors kwarg it passes), and matches the real mic->STT path.
    """
    sr, data = wavfile.read(path)
    if data.ndim > 1:
        data = data.mean(axis=1)  # mixdown to mono
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        data = (data.astype(np.float32) - 128.0) / 128.0
    if sr != TARGET_SR:
        g = __import__('math').gcd(sr, TARGET_SR)
        data = resample_poly(data, TARGET_SR // g, sr // g)
    return data.astype(np.float32)


def _normalize_peak(audio: np.ndarray, target: float = 0.85) -> np.ndarray:
    """Boost quiet recordings up to a target peak so small.en doesn't drop words.

    Only ever amplifies (never shrinks already-loud audio), so a quiet laptop
    mic is brought up to a usable level without amplifying the noise floor of a
    loud one. This is the fix for "low mic gain -> dropped words."
    """
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak < 1e-6 or peak >= target:
        return audio
    return (audio * (target / peak)).astype(np.float32)


def transcribe(audio, size: str = DEFAULT_MODEL, normalize: bool = True) -> tuple[str, float, float]:
    """audio: WAV path or float32 16kHz mono ndarray. Returns (text, elapsed, duration).

    normalize (default True) peak-normalizes quiet audio up to ~0.85 so low mic
    gain doesn't cost words; pass normalize=False to disable.
    """
    if isinstance(audio, (str, os.PathLike)):
        audio = load_wav(audio)
    audio = np.asarray(audio, dtype=np.float32)
    if normalize:
        audio = _normalize_peak(audio)
    model = get_model(size)
    t0 = time.time()
    segments, info = model.transcribe(audio, language="en", beam_size=BEAM_SIZE,
                                     vad_filter=False, condition_on_previous_text=False)
    text = " ".join(s.text.strip() for s in segments)
    return text, time.time() - t0, info.duration


def record_ptt(device: int = 13) -> np.ndarray:
    """Push-to-talk capture: records until Enter. Returns float32 mono 16kHz.

    Default device 13 = pipewire default (stable, no xruns; raw ALSA hw devices
    overflow under the GIL at small block sizes). Records at the device's native
    rate, resamples to 16kHz, trims up to 1.5s of trailing silence.
    """
    import sounddevice as sd
    from scipy.signal import resample_poly

    dev_sr = int(sd.query_devices(device)["default_samplerate"])
    chunks: list[np.ndarray] = []

    def callback(indata, frames, t, status):
        if status:
            print(f"[mic] {status}")
        chunks.append(indata.copy())

    with sd.InputStream(device=device, samplerate=dev_sr, channels=1, dtype="float32",
                        callback=callback, blocksize=dev_sr // 20):
        input("speaking... press Enter when done\n")
    audio = np.concatenate(chunks, axis=0).squeeze() if chunks else np.zeros(0, np.float32)
    if dev_sr != TARGET_SR:
        g = __import__('math').gcd(dev_sr, TARGET_SR)
        audio = resample_poly(audio, TARGET_SR // g, dev_sr // g)
    # cut up to 1.5s of trailing silence
    if len(audio) > TARGET_SR * 1.5:
        tail = audio[-int(TARGET_SR * 1.5):]
        if np.abs(tail).max() < 0.01:
            audio = audio[:-TARGET_SR]
    # pad ~300ms of silence: recording stops the instant Enter is pressed, so
    # a quick press can clip the last phoneme (STT then guesses the truncated
    # word). The tail pad gives both engines room to finish it.
    audio = np.concatenate([audio, np.zeros(int(TARGET_SR * 0.3), np.float32)])
    return audio


# --- WER (word error rate) against known ground truth -----------------------

def _norm(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^a-z0-9'\s]", "", text)
    return text.split()


def wer(ref: str, hyp: str) -> float:
    """Word error rate via Levenshtein on word lists."""
    r, h = _norm(ref), _norm(hyp)
    if not r:
        return 0.0 if not h else 1.0
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i-1] == h[j-1] else 1
            d[i][j] = min(d[i-1][j] + 1, d[i][j-1] + 1, d[i-1][j-1] + cost)
    return d[len(r)][len(h)] / len(r)


# --- benchmark on the ab_streaming WAVs (clean synthetic, known text) -------

def benchmark(size: str = DEFAULT_MODEL):
    import glob
    # ground truth: the full TEXTS from ab_streaming (import, don't duplicate)
    from ab_streaming import TEXTS
    files = sorted(glob.glob("ab_streaming/*.wav"))
    if not files:
        print("no ab_streaming/*.wav found — run ab_streaming.py first")
        return
    print(f"model: {size}  device: {DEVICE} ({COMPUTE})")
    print(f"{'file':45s} {'dur':>5s} {'time':>6s} {'rtf':>6s} {'WER':>6s}")
    tot_wer, tot_rtf, n = 0.0, 0.0, 0
    for f in files:
        key = re.sub(r"_(A|B)_(stream|whole)\.wav$", "", os.path.basename(f))
        ref = TEXTS.get(key, "")
        if not ref:
            continue
        text, elapsed, dur = transcribe(f, size)
        w = wer(ref, text)
        rtf = elapsed / dur if dur else 0
        tot_wer += w
        tot_rtf += rtf
        n += 1
        print(f"{os.path.basename(f):45s} {dur:5.1f} {elapsed:6.2f} {rtf:6.2f} {w:6.1%}")
        print(f"    ref: {ref[:80]}...")
        print(f"    hyp: {text[:80]}...")
    if n:
        print(f"\navg WER {tot_wer/n:.1%}   avg RTF {tot_rtf/n:.2f} "
              f"(1.0 = realtime; lower = faster than realtime)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="*", help="WAV files to transcribe (no files = benchmark)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="faster-whisper model size")
    args = ap.parse_args()

    if args.files:
        get_model(args.model)
        for f in args.files:
            text, elapsed, dur = transcribe(f, args.model)
            print(f"[{os.path.basename(f)}] {dur:.1f}s audio in {elapsed:.2f}s:\n{text}\n")
    else:
        benchmark(args.model)
