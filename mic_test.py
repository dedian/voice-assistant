"""Mic → STT smoke test: push-to-talk capture, transcribe, print.

Verifies the real-audio path (headset mic, TV noise and all) before
wiring it into the chat REPL.

Usage:
    .venv/bin/python mic_test.py                  # record once, transcribe, print
    .venv/bin/python mic_test.py --save out.wav   # also save the recording
    .venv/bin/python mic_test.py --device 9       # different input device
"""
import argparse
import os

from stt import record_ptt, transcribe
from stt import TARGET_SR as SR


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--device", type=int, default=13,
                    help="input device index (default 13 = pipewire default; 9 = raw ALSA Logi H340)")
    ap.add_argument("--save", help="also save the recording to this WAV path")
    args = ap.parse_args()

    input("press Enter when ready to speak...")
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
