"""Mic → STT smoke test: push-to-talk capture, transcribe, print.

Verifies the real-audio path (USB mic on device 8, TV noise and all) before
wiring it into the chat REPL.

Usage:
    .venv/bin/python mic_test.py                  # record once, transcribe, print
    .venv/bin/python mic_test.py --save out.wav   # also save the recording
    .venv/bin/python mic_test.py --device 5       # different input device
"""
import argparse

import numpy as np
import sounddevice as sd

from stt import transcribe

SR = 16000  # record directly at 16kHz (PortAudio resamples from the device native rate)


def record_ptt(device: int, sr: int = SR) -> np.ndarray:
    """Push-to-talk: Enter to start speaking, Enter when done. Returns float32 mono."""
    chunks: list[np.ndarray] = []

    def callback(indata, frames, t, status):
        if status:
            print(f"[mic] {status}")
        chunks.append(indata.copy())

    input("press Enter when ready to speak...\n")
    with sd.InputStream(device=device, samplerate=sr, channels=1, dtype="float32",
                        callback=callback, blocksize=sr // 10):
        input("speaking... press Enter when done\n")
    audio = np.concatenate(chunks, axis=0).squeeze() if chunks else np.zeros(0, np.float32)
    # cut up to 1.5s of trailing silence
    if len(audio) > SR * 1.5:
        tail = audio[-SR * 1.5:]
        if np.abs(tail).max() < 0.01:
            audio = audio[:-SR]
    return audio


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=8, help="input device index (default 8 = USB mic)")
    ap.add_argument("--save", help="also save the recording to this WAV path")
    args = ap.parse_args()

    audio = record_ptt(args.device)
    print(f"recorded {len(audio)/SR:.1f}s")
    if args.save:
        from scipy.io import wavfile
        wavfile.write(args.save, SR, audio)
        print(f"saved {args.save}")
    text, elapsed, dur = transcribe(audio)
    print(f"\n[{elapsed:.2f}s to transcribe]\n{text}")


if __name__ == "__main__":
    main()
