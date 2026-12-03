"""Mic → STT smoke test: push-to-talk capture, transcribe, print.

Verifies the real-audio path (headset mic, TV noise and all) before
wiring it into the chat REPL.

Usage:
    .venv/bin/python mic_test.py                  # record once, transcribe, print
    .venv/bin/python mic_test.py --save out.wav   # also save the recording
    .venv/bin/python mic_test.py --device 5       # different input device
"""
import argparse
import os

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from stt import transcribe

SR = 16000  # STT target rate


def record_ptt(device: int) -> np.ndarray:
    """Push-to-talk: Enter to start speaking, Enter when done. Returns float32 mono 16kHz.

    Records at the device's native rate (raw ALSA hw devices won't software-
    resample — the USB mic only does 44.1kHz), then resamples to 16kHz.
    """
    dev_sr = int(sd.query_devices(device)["default_samplerate"])
    chunks: list[np.ndarray] = []

    def callback(indata, frames, t, status):
        if status:
            print(f"[mic] {status}")
        chunks.append(indata.copy())

    input("press Enter when ready to speak...\n")
    # 22ms blocks: 4.4ms (dev_sr//10) xruns on raw ALSA hw devices under the GIL;
    # PTT doesn't need tight blocks since we trim the tail anyway.
    with sd.InputStream(device=device, samplerate=dev_sr, channels=1, dtype="float32",
                        callback=callback, blocksize=dev_sr // 20):
        input("speaking... press Enter when done\n")
    audio = np.concatenate(chunks, axis=0).squeeze() if chunks else np.zeros(0, np.float32)
    if dev_sr != SR:
        g = __import__('math').gcd(dev_sr, SR)
        audio = resample_poly(audio, SR // g, dev_sr // g)
    # cut up to 1.5s of trailing silence
    if len(audio) > SR * 1.5:
        tail = audio[-int(SR * 1.5):]
        if np.abs(tail).max() < 0.01:
            audio = audio[:-SR]
    return audio


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=13,
                    help="input device index (default 13 = pipewire default; 9 = raw ALSA Logi H340)")
    ap.add_argument("--save", help="also save the recording to this WAV path")
    args = ap.parse_args()

    audio = record_ptt(args.device)
    print(f"recorded {len(audio)/SR:.1f}s")
    if args.save:
        from scipy.io import wavfile
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        wavfile.write(args.save, SR, audio)
        print(f"saved {args.save}")
    text, elapsed, dur = transcribe(audio)
    print(f"\n[{elapsed:.2f}s to transcribe]\n{text}")


if __name__ == "__main__":
    main()
