"""E2E: stream TTS speech as `chunk` messages into a live server; expect a turn.

The server's Silero VAD should endpoint the utterance, STT it, and run the
full turn (heard -> user -> text -> audio -> done). Also checks the
self-echo guard drops a transcript of the assistant's own reply.

Run with a server already listening:  .venv/bin/python experiments/test_handsfree_e2e.py [port]
"""
import asyncio
import base64
import json
import sys
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tts import Synthesizer  # noqa: E402

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8799
SR = 16000


def to_16k(a24: np.ndarray) -> np.ndarray:
    g = np.gcd(24000, SR)
    return resample_poly(a24, SR // g, 24000 // g).astype(np.float32)


async def stream_utterance(ws, audio16k: np.ndarray):
    """Send audio as 100ms chunk messages; collect messages until `done`."""
    for i in range(0, len(audio16k), 1600):
        await ws.send(json.dumps({
            "type": "chunk", "sample_rate": SR,
            "data": base64.b64encode(audio16k[i:i + 1600]).decode()}))
    types, text = [], ""
    while True:
        m = json.loads(await asyncio.wait_for(ws.recv(), timeout=120))
        types.append(m["type"])
        if m["type"] == "text":
            text += m["text"]
        if m["type"] == "done":
            return types, text


async def main():
    synth = Synthesizer(device="cpu")
    speech = to_16k(synth.synthesize("What is the time in Rochester?"))
    stream = np.concatenate([np.zeros(int(0.3 * SR), np.float32), speech,
                             np.zeros(int(1.0 * SR), np.float32)])

    async with websockets.connect(f"ws://localhost:{PORT}/?name=e2e") as ws:
        await ws.recv()  # welcome
        await ws.recv()  # history
        types, text = await stream_utterance(ws, stream)
        print("types:", types)
        print("reply:", text.strip()[:80])
        assert "heard" in types, "no heard event"
        assert "user" in types, "turn not submitted"
        assert "done" in types
        assert "audio" in types, "no TTS audio for origin"

        # Self-echo guard: stream the assistant's own reply back as a chunk
        # utterance; the server must drop it (deduped reason=echo).
        if text.strip():
            echo = to_16k(synth.synthesize(text.strip()))
            echo = np.concatenate([np.zeros(int(0.3 * SR), np.float32), echo,
                                   np.zeros(int(1.0 * SR), np.float32)])
            types2, _ = await stream_utterance(ws, echo)
            print("echo types:", types2)
            assert "deduped" in types2, "self-echo not dropped"
            assert "user" not in types2, "self-echo submitted as a turn"

    print("HANDS-FREE E2E OK")


if __name__ == "__main__":
    asyncio.run(main())