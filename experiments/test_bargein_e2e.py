"""E2E: barge-in / interruption against a live server.

Three scenarios on one connection:
  1. Voice barge-in: stream utterance A (long reply -> turn stays in flight),
     then stream a DIFFERENT utterance B while turn A is running. Expect an
     `interrupted` message, turn A ends early, turn B gets its own
     heard/user/done.
  2. Explicit stop: start a text turn, send {"type":"stop"} mid-turn. Expect
     `interrupted` (+ `done`) and the turn to end.
  3. Recovery: after the stop, a fresh text turn must still complete with
     `done` (no stale cancel state).

Run with a server already listening:
    .venv/bin/python experiments/test_bargein_e2e.py [port]     (default 8799)

NOTE (wake gating, 2026-12): utterance A carries the wake phrase ("Hey Betty")
so it passes the gate; utterance B is deliberately BARE — it barges in via the
per-client follow-up window that A's wake opened (default 10 s; B arrives ~2-4 s
after A is accepted). Works with wake gating on (default) or --no-wake.
"""
import asyncio
import base64
import json
import ssl
import sys
import time
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tts import Synthesizer  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8799
SR = 16000


async def connect(port: int, name: str = "e2e"):
    """Connect to the server, TLS or not (server.py defaults to wss:// with a
    self-signed cert; --no-tls servers are plain ws://)."""
    url = f"localhost:{port}/?name={name}"
    try:
        ws = await websockets.connect(f"wss://{url}",
                                      ssl=ssl._create_unverified_context(),
                                      open_timeout=5)
        print(f"[e2e] connected via wss://{url}")
        return ws
    except Exception:
        ws = await websockets.connect(f"ws://{url}", open_timeout=5)
        print(f"[e2e] connected via ws://{url}")
        return ws


# A must elicit a LONG reply so the turn is still in flight when B arrives;
# B/C/D must not resemble A (echo guard) or each other (dedup guard).
A_TEXT = "Hey Betty, tell me a long detailed story about a dragon who opened a cheese shop."
B_TEXT = "Actually, what's the weather like outside right now?"
C_TEXT = "Count slowly from one to fifteen, one number on each line."
D_TEXT = "Just reply with the single word pong."


def to_16k(a24: np.ndarray) -> np.ndarray:
    g = np.gcd(24000, SR)
    return resample_poly(a24, SR // g, 24000 // g).astype(np.float32)


def padded(speech16k: np.ndarray) -> np.ndarray:
    """~0.3 s leading silence (VAD pre-roll) + ~1.0 s trailing (endpointing)."""
    return np.concatenate([np.zeros(int(0.3 * SR), np.float32), speech16k,
                           np.zeros(int(1.0 * SR), np.float32)])


async def send_audio(ws, audio16k: np.ndarray):
    """Send audio as 100 ms chunk messages (1600 samples each)."""
    for i in range(0, len(audio16k), 1600):
        await ws.send(json.dumps({
            "type": "chunk", "sample_rate": SR,
            "data": base64.b64encode(audio16k[i:i + 1600]).decode()}))


async def collect(ws, msgs: list, stop_when, timeout: float = 180.0) -> list:
    """Read messages into `msgs` until `stop_when(msgs)`; shared list so the
    main coroutine can watch progress while the reader runs."""
    t0 = time.monotonic()
    while True:
        left = timeout - (time.monotonic() - t0)
        if left <= 0:
            raise TimeoutError(f"stop condition not met; last types: "
                               f"{[m['type'] for m in msgs][-8:]}")
        m = json.loads(await asyncio.wait_for(ws.recv(), timeout=left))
        msgs.append(m)
        if stop_when(msgs):
            return msgs


def types_of(msgs) -> list[str]:
    return [m["type"] for m in msgs]


def done_after_interrupted(ms) -> bool:
    idx = next((i for i, m in enumerate(ms) if m["type"] == "interrupted"), None)
    return idx is not None and any(m["type"] == "done" for m in ms[idx:])


async def main():
    synth = Synthesizer(device="cpu")
    a_audio = padded(to_16k(synth.synthesize(A_TEXT)))
    b_audio = padded(to_16k(synth.synthesize(B_TEXT)))

    async with await connect(PORT) as ws:
        await ws.recv()  # welcome
        await ws.recv()  # history

        # --- 1. voice barge-in ---------------------------------------------
        print("[t1] streaming utterance A (long reply) ...", flush=True)
        msgs1: list = []
        reader = asyncio.create_task(collect(
            ws, msgs1,
            lambda ms: (sum(m["type"] == "done" for m in ms) >= 2
                        and any(m["type"] == "interrupted" for m in ms)
                        and sum(m["type"] == "user" for m in ms) >= 2)))
        await send_audio(ws, a_audio)
        # Wait until turn A is actually in flight (`user` is broadcast at the
        # start of _turn), THEN barge in with B — timing is everything here.
        while not any(m["type"] == "user" for m in msgs1):
            await asyncio.sleep(0.05)
        print("[t1] turn A in flight; streaming utterance B to barge in ...",
              flush=True)
        await send_audio(ws, b_audio)
        await asyncio.wait_for(reader, timeout=200)

        t1 = types_of(msgs1)
        print("[t1] types:", t1, flush=True)
        assert "interrupted" in t1, "no interrupted event after voice barge-in"
        assert t1.count("heard") >= 2, "B was never heard"
        assert t1.count("user") >= 2, "B never submitted as its own turn"
        assert t1.count("done") >= 2, "turn B never ended with done"
        interrupted_at = t1.index("interrupted")
        assert t1.index("done", interrupted_at) > interrupted_at, \
            "no done after interrupted"
        # B's turn must produce a real reply (not an error).
        assert "error" not in t1, f"error during barge-in: {t1}"
        b_user = [m["text"] for m in msgs1 if m["type"] == "user"][1]
        print(f"[t1] OK — A interrupted, B heard as {b_user!r}", flush=True)

        # --- 2. explicit stop ----------------------------------------------
        print("[t2] starting text turn C, then sending stop ...", flush=True)
        msgs2: list = []
        await ws.send(json.dumps({"type": "text", "text": C_TEXT}))
        # Read directly until turn C is in flight (`user` broadcast), then stop.
        while not any(m["type"] == "user" for m in msgs2):
            msgs2.append(json.loads(await asyncio.wait_for(ws.recv(), timeout=120)))
        await ws.send(json.dumps({"type": "stop"}))
        await collect(ws, msgs2, done_after_interrupted)
        t2 = types_of(msgs2)
        print("[t2] types:", t2, flush=True)
        assert "interrupted" in t2, "no interrupted event after stop"
        assert "done" in t2, "no done after stop"
        assert "error" not in t2, f"error during stop: {t2}"
        print("[t2] OK — stop cancelled the in-flight turn", flush=True)

        # --- 3. recovery: a fresh turn still works --------------------------
        print("[t3] fresh text turn after stop ...", flush=True)
        msgs3: list = []
        await ws.send(json.dumps({"type": "text", "text": D_TEXT}))
        await collect(ws, msgs3, lambda ms: any(m["type"] == "done" for m in ms))
        t3 = types_of(msgs3)
        print("[t3] types:", t3, flush=True)
        assert "done" in t3, "no done for post-stop turn"
        assert "error" not in t3, f"error on post-stop turn: {t3}"
        assert "user" in t3, "post-stop turn not submitted"
        print("[t3] OK — turn completes normally after cancellation", flush=True)

    print("BARGE-IN E2E OK")


if __name__ == "__main__":
    asyncio.run(main())