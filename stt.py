"""STT: speech-to-text transcription (CPU, int8).

Two backends, picked by the STT_MODEL env var (default "parakeet"):

- "parakeet" (default): Parakeet TDT 0.6B v3, int8 ONNX via onnx-asr.
  Non-autoregressive: ~0.67GB, loads in ~1s, and a 4.6s utterance transcribes
  in ~0.3s on CPU (RTF ~0.07) — several times faster than whisper turbo.
  English-only. Weights are cached locally; HF_HUB_OFFLINE is set so no
  HuggingFace network calls are made.
- faster-whisper sizes ("turbo", "small.en", "medium", "large-v3"): the legacy
  backend. "turbo" (large-v3-turbo) is the most noise-robust (halves WER at low
  SNR vs small.en), ~1.6GB, autoregressive and slower.

Usage:
    .venv/bin/python stt.py                        # benchmark on ab_streaming WAVs (known ground truth)
    .venv/bin/python stt.py path/to/file.wav       # transcribe a single file
    .venv/bin/python stt.py --model turbo          # use the whisper backend instead
"""
import argparse
import os
import re
import time

# Parakeet weights are cached locally; never reach out to HuggingFace (same
# convention as tts.py). An explicit HF_HUB_OFFLINE in the env still wins.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

PARAKEET = "parakeet"  # STT_MODEL value that selects the onnx-asr backend
PARAKEET_ID = "nemo-parakeet-tdt-0.6b-v3"
DEFAULT_MODEL = os.environ.get("STT_MODEL", PARAKEET)
BEAM_SIZE = int(os.environ.get("STT_BEAM_SIZE", "5"))  # whisper backend only: 1=fastest, 5=more accurate
DEVICE = "cpu"
COMPUTE = "int8"
TARGET_SR = 16000  # both backends expect 16kHz float32 mono when given an array

import threading

_model = None
_model_lock = threading.Lock()


def _load_parakeet():
    import onnx_asr
    import onnxruntime

    opts = onnxruntime.SessionOptions()
    # Cap ONNX Runtime threads: STT shares the box with llama-server (-t 8) and
    # TTS, so don't let it grab all cores for a sub-second job.
    opts.intra_op_num_threads = min(8, os.cpu_count() or 8)
    t0 = time.time()
    m = onnx_asr.load_model(PARAKEET_ID, quantization="int8",
                            providers=["CPUExecutionProvider"], sess_options=opts)
    print(f"[stt] loaded parakeet tdt 0.6b v3 int8 on cpu in {time.time()-t0:.1f}s")
    return m


def _load_whisper(size: str):
    from faster_whisper import WhisperModel

    t0 = time.time()
    m = WhisperModel(size, device=DEVICE, compute_type=COMPUTE)
    print(f"[stt] loaded {size} on {DEVICE} ({COMPUTE}) in {time.time()-t0:.1f}s")
    return m


def get_model(size: str = DEFAULT_MODEL):
    """Load (once) and return the STT model: parakeet adapter or WhisperModel."""
    global _model
    with _model_lock:
        if _model is None:
            _model = _load_parakeet() if size == PARAKEET else _load_whisper(size)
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


def _recognize_parakeet(model, audio: np.ndarray) -> str:
    """One recognize() call; if it comes back empty, retry with 0.25s of silence
    padded on both ends (a clipped first/last phoneme can make the model give up
    on short clips — same trick open-cascade's speech server uses)."""
    text = model.recognize(audio, sample_rate=TARGET_SR)
    if isinstance(text, (list, tuple)):
        text = " ".join(text)
    if not text:
        pad = np.zeros(int(TARGET_SR * 0.25), np.float32)
        text = model.recognize(np.concatenate([pad, audio, pad]), sample_rate=TARGET_SR)
        if isinstance(text, (list, tuple)):
            text = " ".join(text)
    return text or ""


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
    if hasattr(model, "recognize"):  # parakeet adapter (onnx-asr)
        text = _recognize_parakeet(model, audio)
        return text, time.time() - t0, len(audio) / TARGET_SR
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
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help="STT backend: 'parakeet' (default) or a faster-whisper size")
    args = ap.parse_args()

    if args.files:
        get_model(args.model)
        for f in args.files:
            text, elapsed, dur = transcribe(f, args.model)
            print(f"[{os.path.basename(f)}] {dur:.1f}s audio in {elapsed:.2f}s:\n{text}\n")
    else:
        benchmark(args.model)
