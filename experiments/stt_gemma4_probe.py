"""Probe: can we stop gemma4 from ANSWERING audio and force verbatim transcription?

The /v1/audio/transcriptions endpoint let gemma4 answer questions/imperatives
instead of transcribing (2/5 assistant-style utterances). This tries two levers
on the failing utterances:
  (1) transcription endpoint + a `prompt` style hint
  (2) chat/completions with an input_audio part + a transcription system prompt

Usage: .venv/bin/python experiments/stt_gemma4_probe.py
"""
import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
import requests
from scipy.io import wavfile
from scipy.signal import resample_poly

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))
from tts import Synthesizer, SAMPLE_RATE as TTS_SR  # noqa: E402

BASE = "http://localhost:8001/v1"
GEMMA = "gemma4-12b-gguf"
TARGET_SR = 16000

# the two utterances gemma4 answered instead of transcribing
FAILING = [
    "What's the time in Rochester?",
    "Search for the best Italian restaurant near me and add it to my list.",
]


def wav16(audio24: np.ndarray) -> bytes:
    g = np.gcd(TTS_SR, TARGET_SR)
    a16 = resample_poly(audio24, TARGET_SR // g, TTS_SR // g).astype(np.float32)
    pcm = (np.clip(a16, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    wavfile.write(buf, TARGET_SR, pcm)
    return buf.getvalue()


def via_transcription_prompt(wav_bytes: bytes) -> str:
    r = requests.post(
        f"{BASE}/audio/transcriptions",
        files={"file": ("u.wav", wav_bytes, "audio/wav")},
        data={"model": GEMMA, "language": "en",
              "prompt": "Transcribe the audio verbatim. Output only what is spoken, nothing else."},
        timeout=120,
    )
    r.raise_for_status()
    try:
        return r.json().get("text", "").strip()
    except ValueError:
        return r.text.strip()


def via_chat_audio(wav_bytes: bytes) -> str:
    b64 = base64.b64encode(wav_bytes).decode()
    payload = {
        "model": GEMMA,
        "messages": [
            {"role": "system", "content":
                "You are a speech-to-text engine. Transcribe the audio verbatim. "
                "Output ONLY the transcription — never answer, explain, or comment."},
            {"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}
            ]},
        ],
        "max_tokens": 200,
        "temperature": 0,
    }
    r = requests.post(f"{BASE}/chat/completions", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"].strip()


def main():
    synth = Synthesizer(device="auto")
    for u in FAILING:
        wb = wav16(synth.synthesize(u))
        print(f"\nref: {u}")
        for label, fn in [("transcription+prompt", via_transcription_prompt),
                          ("chat+input_audio+sys", via_chat_audio)]:
            t0 = time.time()
            try:
                out = fn(wb)
                print(f"  [{label:24s} {time.time()-t0:5.2f}s] {out[:160]}")
            except Exception as e:
                print(f"  [{label:24s}] ERROR: {str(e)[:160]}")


if __name__ == "__main__":
    main()