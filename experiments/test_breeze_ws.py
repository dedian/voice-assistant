#!/usr/bin/env python3
"""Does a breeze-server WS session keep prosody consistent across separately-fed
sentences, the way a single HTTP pass does?

Background: per-sentence HTTP requests are independent generations, so tone/volume
drifts between sentences (the bug the current default `--tts-mode stream`
fixes by keeping one WS session open across the turn). The WS session API
lets us feed text as the LLM streams it (low first-audio latency) while
holding ONE session open. But the docs only
promise cross-piece conditioning for voice-design sessions ("the opening piece
doubles as the reference for everything after it") -- for a cloned `voice_id`
session it is unstated whether pieces carry prosody state across each other.
Measure it instead of guessing.

Three syntheses of the same passage, same voice + seed (42):
  A. per-sentence HTTP  (old sentence mode: independent calls -- drift expected)
  B. whole HTTP         (turn mode: one call, single pass -- consistency baseline)
  C. WS session         (one `text` message per sentence, one session)

Per-sentence RMS + spectral centroid (the delivery metrics the breeze docs use);
drift = std/range across sentences. Lower drift = more consistent. If C tracks B
and both are well under A, the WS session preserves continuity and is worth
wiring into server.py for low-latency streaming. Saves WAVs for a listening test.

Usage: breeze-server running (GPU or --cpu), then:
  .venv/bin/python experiments/test_breeze_ws.py [--url http://127.0.0.1:8137]
                                                 [--ws-port 8138] [--voice default]
"""

# --- experiments bootstrap: repo root for core imports (tts), data dirs ---
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

import numpy as np
from scipy.io import wavfile

from tts import BreezeSynthesizer, SAMPLE_RATE, BREEZE_DEFAULT_VOICE

OUT = _pl.Path(__file__).resolve().parent / "results" / "breeze_ws"

# A story-ish passage: varied sentence lengths + punctuation, like real replies.
PASSAGE = [
    "The old lighthouse stood at the edge of the cliff, its paint peeling in long strips.",
    "Every night the beam swept across the dark water, and sailors far at sea knew they were close to home.",
    "But by day it was just a tower of weathered stone, forgotten by everyone except the keeper.",
    "He climbed the one hundred and twelve steps each evening, same as his father had, same as his father's father.",
]


def save_wav(path, audio: np.ndarray, sr: int = SAMPLE_RATE):
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    wavfile.write(str(path), sr, pcm)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else 0.0


def centroid(x: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Spectral centroid (Hz) -- brightness/tone proxy, the docs' delivery metric."""
    if len(x) < 2 or not np.any(x):
        return 0.0
    win = x * np.hanning(len(x))
    X = np.abs(np.fft.rfft(win))
    f = np.fft.rfftfreq(len(win), 1.0 / sr)
    tot = X.sum()
    return float((f * X).sum() / tot) if tot else 0.0


def drift(vals) -> tuple[float, float]:
    """(std, range) across per-sentence values -- lower = more consistent."""
    a = np.asarray(vals, dtype=float)
    return float(a.std()), float(a.max() - a.min())


# --- mode A: per-sentence HTTP (independent generations) ---
def mode_a_per_sentence(synth: BreezeSynthesizer):
    return [synth.synthesize(s) for s in PASSAGE]


# --- mode B: whole HTTP (single pass -- turn mode) ---
def mode_b_whole(synth: BreezeSynthesizer):
    return [synth.synthesize(" ".join(PASSAGE))]


# --- mode C: WS session (one text message per sentence) ---
async def mode_c_ws(ws_url: str, voice: str):
    import websockets

    segments: list[tuple[str, np.ndarray]] = []  # (piece_text, audio)
    cur_text, cur_buf = "", bytearray()
    t0 = time.perf_counter()
    t_first_audio = None

    async with websockets.connect(ws_url, max_size=None) as ws:
        ready = json.loads(await ws.recv())
        if ready.get("type") != "ready":
            raise RuntimeError(f"expected ready, got {ready}")
        await ws.send(json.dumps({"type": "start", "voice_id": voice, "seed": 42}))
        # wait for started (a `queued` may come first if a slot is busy)
        while True:
            m = json.loads(await ws.recv())
            if m.get("type") == "started":
                break
            if m.get("type") == "error":
                raise RuntimeError(f"session error: {m}")
            # queued / other: keep waiting

        t_send = time.perf_counter()
        for s in PASSAGE:
            await ws.send(json.dumps({"type": "text", "text": s}))
        await ws.send(json.dumps({"type": "end", "text": ""}))

        async for msg in ws:
            if isinstance(msg, bytes):
                if t_first_audio is None:
                    t_first_audio = time.perf_counter() - t_send
                cur_buf.extend(msg)
            else:
                m = json.loads(msg)
                t = m.get("type")
                if t == "speaking":
                    if cur_buf:
                        segments.append((cur_text, _to_f32(cur_buf)))
                    cur_text, cur_buf = m.get("text", ""), bytearray()
                elif t == "done":
                    if cur_buf:
                        segments.append((cur_text, _to_f32(cur_buf)))
                    break
                elif t == "error":
                    raise RuntimeError(f"session error: {m}")
                # queued: ignore

    return segments, t_first_audio, time.perf_counter() - t0


def _to_f32(buf: bytearray) -> np.ndarray:
    return np.frombuffer(bytes(buf), dtype="<i2").astype(np.float32) / 32768.0


def table(title: str, per_sentence: list[np.ndarray]):
    print(f"\n  {title}")
    print(f"    {'sent':>4}  {'rms':>7}  {'centroid':>9}  {'secs':>6}")
    rs, cs = [], []
    for i, x in enumerate(per_sentence):
        r, c = rms(x), centroid(x)
        rs.append(r); cs.append(c)
        print(f"    {i:>4}  {r:>7.4f}  {c:>9.1f}  {len(x)/SAMPLE_RATE:>6.2f}")
    return rs, cs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8137")
    ap.add_argument("--ws-port", type=int, default=8138,
                    help="breeze-server WS port (auto-detected from /health if possible)")
    ap.add_argument("--voice", default=BREEZE_DEFAULT_VOICE)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    # reuse the repo client for A/B (also validates the server is up + voice registered)
    synth = BreezeSynthesizer(voice=args.voice, url=args.url)

    # auto-detect WS port from /health
    ws_url = f"ws://127.0.0.1:{args.ws_port}"
    try:
        h = synth._session.get(f"{args.url}/health", timeout=5).json()
        if h.get("ws_port"):
            ws_url = f"ws://127.0.0.1:{h['ws_port']}"
    except Exception:
        pass

    print(f"passage: {len(PASSAGE)} sentences, voice={args.voice!r}, seed=42")
    print(f"HTTP: {args.url}   WS: {ws_url}")

    print("\n[A] per-sentence HTTP ...")
    a = mode_a_per_sentence(synth)
    print("[B] whole HTTP (single pass) ...")
    b = mode_b_whole(synth)
    print("[C] WS session (per-sentence text messages) ...")
    c_segs, t_first, t_total = asyncio.run(mode_c_ws(ws_url, args.voice))
    c = [x for _, x in c_segs]

    # save WAVs
    save_wav(OUT / "A_per_sentence.wav", np.concatenate(a))
    save_wav(OUT / "B_whole.wav", b[0])
    save_wav(OUT / "C_ws_session.wav", np.concatenate(c) if c else np.zeros(0))
    for i, x in enumerate(a):
        save_wav(OUT / f"A_s{i}.wav", x)
    for i, x in enumerate(c):
        save_wav(OUT / f"C_s{i}.wav", x)

    # metrics
    print("\n=== per-sentence delivery metrics ===")
    a_r, a_c = table("A  per-sentence HTTP", a)
    b_r, b_c = table("B  whole HTTP (baseline)", b)
    c_r, c_c = table("C  WS session", c)

    # B is one piece; compare drift of A vs C against B's single-pass values.
    print("\n=== drift (std / range across sentences; lower = more consistent) ===")
    for name, rs, cs in (("A per-sentence HTTP", a_r, a_c), ("C WS session", c_r, c_c)):
        rs_d, rs_rng = drift(rs)
        cs_d, cs_rng = drift(cs)
        print(f"  {name:<20} rms std={rs_d:.4f} range={rs_rng:.4f}   "
              f"centroid std={cs_d:.1f}Hz range={cs_rng:.1f}Hz")

    # how close is each mode's per-sentence mean to the single-pass (B) values?
    if b_r and b_c:
        b_rms, b_cen = b_r[0], b_c[0]
        print(f"\n  B single-pass reference: rms={b_rms:.4f} centroid={b_cen:.1f}Hz")
        for name, rs, cs in (("A", a_r, a_c), ("C", c_r, c_c)):
            if not rs:
                continue
            # mean per-sentence rms/centroid vs the whole-passage values
            m_rms = float(np.mean(rs)); m_cen = float(np.mean(cs))
            print(f"  {name} mean-per-sentence: rms={m_rms:.4f} (Δ{m_rms-b_rms:+.4f})  "
                  f"centroid={m_cen:.1f}Hz (Δ{m_cen-b_cen:+.1f})")

    print(f"\n[C] timing: first-audio={t_first:.2f}s after first text, total={t_total:.2f}s "
          f"(pieces={len(c)})")
    print("[C] piece texts (what the session actually drained):")
    for i, (txt, _) in enumerate(c_segs):
        print(f"    {i}: {txt!r}")
    print(f"\nWAVs saved to {OUT}/  (A_per_sentence / B_whole / C_ws_session + per-sentence)")
    print("Listen: do A's sentences drift in tone/volume vs B/C? Does C match B?")


if __name__ == "__main__":
    main()