"""E2E: stream TTS speech as `chunk` messages into a live server; expect a turn.

The server's Silero VAD should endpoint the utterance, STT it, and run the
full turn (heard -> user -> text -> audio -> done). Also checks:
  * wake gating: a non-addressed utterance is `ignored` (no turn, no barge-in),
  * the wake phrase is stripped from the text the LLM sees (`user` event),
  * the self-echo guard drops a transcript of the assistant's own reply,
  * client-reported playback: while the client reports playback_start the gate
    stays open, and playback_done re-anchors the follow-up window to real
    playback end (a follow-up right after the last chunk is heard gets
    through without a wake phrase).

NOTE: run against a server with wake gating ENABLED (the default). A server
started with --no-wake will fail the ignored check (it takes every utterance).

Run with a server already listening:  .venv/bin/python experiments/test_handsfree_e2e.py [port] [followup_seconds]
"""
import asyncio
import base64
import json
import ssl
import sys
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tts import Synthesizer  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8799
FOLLOWUP = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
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


def to_16k(a24: np.ndarray) -> np.ndarray:
    g = np.gcd(24000, SR)
    return resample_poly(a24, SR // g, 24000 // g).astype(np.float32)


async def stream_utterance(ws, audio16k: np.ndarray):
    """Send audio as 100ms chunk messages; collect messages until `done`."""
    for i in range(0, len(audio16k), 1600):
        await ws.send(json.dumps({
            "type": "chunk", "sample_rate": SR,
            "data": base64.b64encode(audio16k[i:i + 1600]).decode()}))
    types, text, msgs = [], "", []
    while True:
        m = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        types.append(m["type"])
        msgs.append(m)
        if m["type"] == "error":
            print(f"[e2e] error frame: {m.get('error')}", flush=True)
        if m["type"] == "text":
            text += m["text"]
        if m["type"] == "done":
            return types, text, msgs


def stream(audio16k: np.ndarray) -> np.ndarray:
    """~0.3 s leading silence (VAD pre-roll) + ~1.0 s trailing (endpointing)."""
    return np.concatenate([np.zeros(int(0.3 * SR), np.float32), audio16k,
                           np.zeros(int(1.0 * SR), np.float32)])


async def main():
    synth = Synthesizer(device="cpu")

    async with await connect(PORT) as ws:
        await ws.recv()  # welcome
        await ws.recv()  # history

        # --- 1. wake gate: non-addressed speech is ignored ------------------
        # No wake phrase, no open window -> dropped before the LLM (and
        # before dedup/barge-in). Must NOT produce a `user` event.
        noise = stream(to_16k(synth.synthesize("What is the time in Rochester?")))
        types0, _, msgs0 = await stream_utterance(ws, noise)
        print("ignored types:", types0)
        assert "ignored" in types0, "non-addressed utterance not ignored"
        assert "user" not in types0, "non-addressed utterance reached the LLM"
        assert any(m["type"] == "ignored" and m.get("reason") == "no-wake"
                   for m in msgs0), "ignored missing reason=no-wake"

        # --- 2. wake phrase -> full turn, phrase stripped -------------------
        speech = stream(to_16k(
            synth.synthesize("Hey Betty, what is the time in Rochester?")))
        types, text, msgs = await stream_utterance(ws, speech)
        print("types:", types)
        print("reply:", text.strip()[:80])
        assert "heard" in types, "no heard event"
        assert "user" in types, "turn not submitted"
        assert "done" in types
        assert "audio" in types, "no TTS audio for origin"
        # The LLM-facing text must have the wake phrase stripped.
        user_text = next(m["text"] for m in msgs if m["type"] == "user")
        assert "betty" not in user_text.lower(), \
            f"wake phrase not stripped: {user_text!r}"
        assert "rochester" in user_text.lower(), \
            f"request lost in stripping: {user_text!r}"

        # --- 3. self-echo guard ---------------------------------------------
        # Stream the assistant's own reply back as a chunk utterance; the
        # server must drop it (deduped reason=echo, or ignored if the
        # follow-up window already expired).
        if text.strip():
            echo = stream(to_16k(synth.synthesize(text.strip())))
            types2, _, _ = await stream_utterance(ws, echo)
            print("echo types:", types2)
            assert "deduped" in types2 or "ignored" in types2, \
                "self-echo not dropped"
            assert "user" not in types2, "self-echo submitted as a turn"

        # --- 4. client-reported playback anchors the follow-up window ------
        # 4a. playback_start: the reply is still "playing" on this client ->
        #     no wake phrase needed, even though the server-side window is
        #     long closed.
        await asyncio.sleep(FOLLOWUP + 1.5)   # let step 2's window expire
        await ws.send(json.dumps({"type": "playback_start"}))
        speech2 = stream(to_16k(
            synth.synthesize("And what is the weather tomorrow?")))
        types3, text3, _ = await stream_utterance(ws, speech2)
        print("playback types:", types3)
        assert "user" in types3, "utterance during playback was gated"
        # 4b. playback_done: a long reply whose audio outlived the server-side
        #     window. Wait for the completion anchor to expire, then report
        #     playback end and follow up without a wake phrase.
        await asyncio.sleep(FOLLOWUP + 1.5)
        await ws.send(json.dumps({"type": "playback_done"}))
        speech3 = stream(to_16k(synth.synthesize("Thanks, that is all.")))
        types4, text4, _ = await stream_utterance(ws, speech3)
        print("post-playback types:", types4)
        assert "user" in types4, \
            "follow-up right after playback_done was gated"

    print("HANDS-FREE E2E OK")


if __name__ == "__main__":
    asyncio.run(main())