#!/usr/bin/env python3
"""One-shot Breeze delivery-direction tester.

Sends one text with one stage/delivery instruction to the local breeze-server
and saves the result as WAV, for A/B'ing instructions by ear.

    .venv/bin/python experiments/breeze_direction.py \
        --instruction "Speak slowly with a restrained, serious tone." \
        --text "We need to discuss what happened last night."

Useful flags:
  --voice        registered voice id (default: mika; see --list-voices)
  --cfg-scale    how hard to push toward the instruction. 1.0 = neutral,
                 >1 pushes harder, past ~2 it gets harsh (per Breeze docs).
  --seed         different seeds give genuinely different takes.
  --out          output path (default: experiments/data/breeze/direction_<ts>.wav)

API notes (local runtime, ~/models/breeze-tts-2/bin/docs/server.md):
  - `instruction` is a *delivery direction* when sent with `voice_id`
    (clone); without a voice it becomes a *voice description* (design).
  - Response is chunked 16-bit PCM at 24 kHz.
"""

import argparse
import datetime
import os
import sys
import wave

import requests

BREEZE_URL = "http://127.0.0.1:8137"
SAMPLE_RATE = 24000
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "data", "breeze")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--instruction", required=True,
                    help="stage/delivery direction, e.g. 'a tired, flat monotone'")
    ap.add_argument("--text", required=True, help="text to speak")
    ap.add_argument("--voice", default="mika",
                    help="registered voice id (default: mika)")
    ap.add_argument("--cfg-scale", type=float, default=1.0,
                    help="guidance strength toward the instruction (default 1.0; "
                         "raise if ignored, harsh past ~2)")
    ap.add_argument("--seed", default="42", help="RNG seed (default 42)")
    ap.add_argument("--url", default=BREEZE_URL, help=f"breeze-server URL (default {BREEZE_URL})")
    ap.add_argument("--out", default=None, help="output wav path")
    ap.add_argument("--list-voices", action="store_true",
                    help="list registered voices and exit")
    args = ap.parse_args()

    url = args.url.rstrip("/")
    try:
        r = requests.get(f"{url}/health", timeout=5)
        r.raise_for_status()
    except requests.RequestException as e:
        sys.exit(f"breeze-server not reachable at {url} ({e}). "
                 "Start it first: ./run-breeze-server.sh")

    if args.list_voices:
        r = requests.get(f"{url}/v1/voices", timeout=5)
        r.raise_for_status()
        for v in r.json():
            print(v["id"])
        return

    body = {
        "text": args.text,
        "instruction": args.instruction,
        "voice_id": args.voice,
        "cfg_scale": str(args.cfg_scale),
        "seed": args.seed,
    }
    print(f"[breeze_direction] voice={args.voice} cfg_scale={args.cfg_scale} "
          f"seed={args.seed}")
    print(f"[breeze_direction] instruction: {args.instruction}")
    print(f"[breeze_direction] text: {args.text}")

    import time
    t0 = time.time()
    try:
        r = requests.post(f"{url}/v1/audio/speech", data=body, stream=True,
                          timeout=(5, 300))
    except requests.RequestException as e:
        sys.exit(f"request failed: {e}")
    if r.status_code == 404:
        sys.exit(f"voice_id '{args.voice}' not found on the server. "
                 f"Run with --list-voices to see what's registered.")
    if r.status_code != 200:
        sys.exit(f"server returned {r.status_code}: {r.text[:300]}")
    pcm = b"".join(c for c in r.iter_content(65536) if c)
    elapsed = time.time() - t0
    r.close()

    if not pcm:
        sys.exit("server returned no audio")
    out = args.out or os.path.join(
        DEFAULT_OUT_DIR,
        f"direction_{datetime.datetime.now():%Y%m%d_%H%M%S}_s{args.seed}.wav")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)

    dur = len(pcm) / 2 / SAMPLE_RATE
    print(f"[breeze_direction] {dur:.2f}s audio in {elapsed:.1f}s "
          f"({dur / max(elapsed, 1e-6):.2f}x realtime) -> {out}")


if __name__ == "__main__":
    main()
