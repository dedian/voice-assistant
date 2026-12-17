#!/usr/bin/env python3
"""Breeze CPU tuning: WS streaming timing on the assistant's real path.

Sends a fixed passage sentence-by-sentence (like the LLM stream does) over one
WS session and measures what the user actually experiences:
  - per piece: speaking -> first audio (the real "first audio" per sentence)
  - overall: first audio after send, total wall, audio seconds, RTF
  - chunk cadence: gap between audio frames (smoothness proxy)

Usage: start breeze-server --cpu with the model under test, then
  .venv/bin/python experiments/breeze_cpu_ab.py [--url http://127.0.0.1:8137]
      [--ws-port 8138] [--voice mika] [--label q4_k-dd2] [--json results/breeze_cpu_ab.json]
"""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tts import BREEZE_DEFAULT_VOICE, SAMPLE_RATE

# Same passage as test_breeze_ws.py so results are comparable.
PASSAGE = [
    "The old lighthouse stood at the edge of the cliff, its paint peeling in long strips.",
    "Every night the beam swept across the dark water, and sailors far at sea knew they were close to home.",
    "But by day it was just a tower of weathered stone, forgotten by everyone except the keeper.",
    "He climbed the one hundred and twelve steps each evening, same as his father had, same as his father's father.",
]


async def run(ws_url: str, voice: str):
    import websockets

    pieces = []  # [text, t_speaking, t_first_audio, bytes]
    cur = None
    t_first_overall = None
    total_bytes = 0
    frame_gaps = []  # (t_gap, bytes) between binary messages

    async with websockets.connect(ws_url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"expected ready, got {ready}")
        await ws.send(json.dumps({"type": "start", "voice_id": voice, "seed": 42}))
        while True:
            m = json.loads(await ws.recv())
            if m.get("type") == "started":
                break
            if m.get("type") == "error":
                raise RuntimeError(f"session error: {m}")
        t_send = time.perf_counter()
        for s in PASSAGE:
            await ws.send(json.dumps({"type": "text", "text": s}))
            await asyncio.sleep(0.05)  # simulate LLM streaming between sentences
        await ws.send(json.dumps({"type": "end", "text": ""}))

        last_frame_t = None
        async for msg in ws:
            if isinstance(msg, (bytes, bytearray)):
                now = time.perf_counter()
                if t_first_overall is None:
                    t_first_overall = now
                if last_frame_t is not None:
                    frame_gaps.append(now - last_frame_t)
                last_frame_t = now
                if cur is not None:
                    if cur[2] is None:
                        cur[2] = now
                    cur[3] += len(msg)
                total_bytes += len(msg)
            else:
                m = json.loads(msg)
                t = m.get("type")
                if t == "speaking":
                    cur = [m.get("text", ""), time.perf_counter(), None, 0]
                    pieces.append(cur)
                elif t == "done":
                    break
                elif t == "error":
                    raise RuntimeError(f"session error: {m}")
        t_end = time.perf_counter()

    audio_s = total_bytes / 2 / SAMPLE_RATE
    return {
        "pieces": pieces,
        "t_first_overall": t_first_overall - t_send,
        "t_end": t_end - t_send,
        "audio_s": audio_s,
        "frame_gaps": frame_gaps,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8137")
    ap.add_argument("--ws-port", type=int, default=8138)
    ap.add_argument("--voice", default=BREEZE_DEFAULT_VOICE)
    ap.add_argument("--label", default="")
    ap.add_argument("--json", default="", help="append result as one JSON line")
    args = ap.parse_args()

    ws_url = f"ws://127.0.0.1:{args.ws_port}"
    r = asyncio.run(run(ws_url, args.voice))

    print(f"label={args.label or '?'}  voice={args.voice}  ws={ws_url}")
    print(f"  {'piece':>5} {'first-audio':>12} {'audio-s':>8}  text")
    for i, (txt, t_sp, t_fa, n) in enumerate(r["pieces"]):
        fa = (t_fa - t_sp) if t_fa else float("nan")
        print(f"  {i:>5} {fa*1000:>11.0f} ms {n/2/SAMPLE_RATE:>8.2f}  {txt[:60]!r}")
    audio_s = r["audio_s"]
    wall = r["t_end"]
    # steady-state gen rate: audio after first audio / time after first audio
    steady = audio_s / max(wall - r["t_first_overall"], 1e-6)
    print(f"  first audio (overall): {r['t_first_overall']*1000:.0f} ms after send")
    print(f"  total: {audio_s:.2f} s audio in {wall:.2f} s wall "
          f"(RTF {audio_s/wall:.2f}x incl. per-piece overhead, "
          f"steady {steady:.2f}x after first audio)")
    g = r["frame_gaps"]
    if g:
        import statistics
        p95 = sorted(g)[int(0.95 * len(g)) - 1]
        print(f"  chunk gaps: n={len(g)} mean={statistics.mean(g)*1000:.0f} ms "
              f"p95={p95*1000:.0f} ms max={max(g)*1000:.0f} ms")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "label": args.label, "voice": args.voice,
            "first_audio_ms": round(r["t_first_overall"] * 1000),
            "wall_s": round(wall, 2), "audio_s": round(audio_s, 2),
            "rtf": round(audio_s / wall, 3),
            "steady_rtf": round(steady, 3),
            "pieces": [
                {"text": t[:80], "first_audio_ms": round((fa - sp) * 1000) if fa else None,
                 "audio_s": round(n / 2 / SAMPLE_RATE, 2)}
                for t, sp, fa, n in r["pieces"]
            ],
        }
        with out.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  recorded -> {out}")


if __name__ == "__main__":
    main()
