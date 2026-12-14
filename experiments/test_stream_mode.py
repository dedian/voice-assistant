"""E2E: stream-mode TTS (--tts-mode stream) against a live server.

Verifies the Breeze WS-session streaming path end-to-end:
  1. a multi-sentence turn produces audio (stream mode works)
  2. first-audio latency is low (per-sentence streaming, not whole-turn)
  3. pieces arrive incrementally over time (streaming, not batched at end)
  4. inter-piece pauses (~--tts-pause-ms of silence) are baked in
  5. the turn completes with `done` and no errors

Run with a stream-mode server already listening:
    .venv/bin/python experiments/test_stream_mode.py [port]   (default 8766)
"""
import asyncio
import base64
import json
import sys
import time

import numpy as np
import websockets

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
SR = 24000
SILENCE_ABS = 0.002   # |sample| below this counts as silence

# Elicits a multi-sentence reply so the stream worker produces several pieces.
PROMPT = ("Tell me three fun facts: one about octopuses, one about penguins, "
          "and one about crows. Put each fact in its own sentence.")


def decode(msg) -> np.ndarray:
    raw = base64.b64decode(msg["data"])
    return np.frombuffer(raw, dtype="<f4").astype(np.float32)


def is_silent(a: np.ndarray) -> bool:
    return a.size == 0 or float(np.max(np.abs(a))) < SILENCE_ABS


async def main():
    async with websockets.connect(f"ws://localhost:{PORT}/?name=stream-test") as ws:
        await ws.recv()  # welcome
        await ws.recv()  # history

        print("[t0] sending multi-sentence text turn ...", flush=True)
        t0 = time.monotonic()
        await ws.send(json.dumps({"type": "text", "text": PROMPT}))

        audio_events = []   # (t_offset, samples, is_silent)
        types_seen = []
        done = False
        err = None
        while not done:
            left = 240.0 - (time.monotonic() - t0)
            if left <= 0:
                raise TimeoutError(f"turn did not finish; last types {types_seen[-8:]}")
            raw = await asyncio.wait_for(ws.recv(), timeout=left)
            m = json.loads(raw)
            t = m.get("type")
            types_seen.append(t)
            if t == "audio":
                a = decode(m)
                audio_events.append((time.monotonic() - t0, a, is_silent(a)))
            elif t == "done":
                done = True
            elif t == "error":
                err = m
                done = True

    if err:
        print(f"[FAIL] server reported error: {err}", flush=True)
        sys.exit(1)
    if "done" not in types_seen:
        print(f"[FAIL] no done event; types seen: {types_seen}", flush=True)
        sys.exit(1)

    # ---- analysis -------------------------------------------------------
    piece_audios = [a for (_, a, s) in audio_events if not s]
    pause_audios = [a for (_, a, s) in audio_events if s]
    all_audio = (np.concatenate([a for (_, a, _) in audio_events])
                 if audio_events else np.zeros(0, np.float32))
    total_dur = len(all_audio) / SR

    first_audio_t = audio_events[0][0] if audio_events else None
    last_audio_t = audio_events[-1][0] if audio_events else None
    span = (last_audio_t - first_audio_t) if audio_events else 0.0

    print(f"[audio] messages={len(audio_events)}  pieces={len(piece_audios)}  "
          f"pauses={len(pause_audios)}", flush=True)
    print(f"[audio] total_duration={total_dur:.2f}s  "
          f"first_audio=+{first_audio_t:.2f}s  last_audio=+{last_audio_t:.2f}s  "
          f"stream_span={span:.2f}s", flush=True)
    if pause_audios:
        pdurs = [round(len(a) / SR, 3) for a in pause_audios]
        print(f"[audio] pause durations (s): {pdurs}", flush=True)

    # arrival timeline (shows streaming: pieces spread over time, not batched)
    tl = [f"+{t:.2f}{'(S)' if s else ''}" for (t, _, s) in audio_events]
    print(f"[audio] arrival timeline: {' '.join(tl)}", flush=True)
    print(f"[types] {types_seen}", flush=True)

    # ---- assertions -----------------------------------------------------
    ok = True

    def check(cond, msg):
        nonlocal ok
        print(f"  [{'PASS' if cond else 'FAIL'}] {msg}", flush=True)
        ok = ok and cond

    check(len(piece_audios) >= 1, "audio was produced (stream mode works)")
    check(len(piece_audios) >= 2, "multiple pieces streamed (>=2 sentences)")
    check(first_audio_t is not None and first_audio_t < 60.0,
          f"first-audio latency reasonable ({first_audio_t:.1f}s < 60s)")
    check(span > 0.3, f"pieces arrived over time (streaming span {span:.1f}s > 0.3s)")
    check(len(pause_audios) >= 1, "inter-piece pause(s) present")
    if pause_audios:
        near = [d for d in (len(a) / SR for a in pause_audios) if 0.15 <= d <= 0.6]
        check(len(near) >= 1, "pause duration near 300ms (0.15-0.6s)")

    print("STREAM MODE E2E " + ("OK" if ok else "FAILED"), flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    asyncio.run(main())