"""Test the WS routing for client-reported playback state.

Drives the REAL server.handle_client() against a fake websocket and a real
Brain (STT/TTS/LLM mocked, no GPU/network). Verifies that playback_start /
playback_done frames from the socket reach brain.on_playback() and mutate
client state (the `playing` flag and the follow-up window). The gate behavior
driven by that state is covered by test_wake_gating.py (scenarios 12-14).

Run:  .venv/bin/python experiments/test_playback_ws.py   (from voice-assistant/)
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import server  # noqa: E402
from test_wake_gating import FakeClient, FakeSynth, ScriptedSTT  # noqa: E402


class SocketWS:
    """Fake websocket: an async iterator of pushed JSON frames + a send sink.

    Like the real websockets object, `async for raw in ws` yields raw JSON
    STRINGS (handle_client does the json.loads).
    """

    def __init__(self):
        self.sent: list[dict] = []
        self._q: asyncio.Queue[str | None] = asyncio.Queue()

    async def send(self, payload: str):
        self.sent.append(json.loads(payload))

    def push(self, obj: dict):
        self._q.put_nowait(json.dumps(obj))

    def close(self):
        self._q.put_nowait(None)

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._q.get()
        if item is None:
            raise StopAsyncIteration
        return item


async def wait_for(cond, what, timeout=5.0):
    import time
    deadline = time.time() + timeout
    while not cond() and time.time() < deadline:
        await asyncio.sleep(0.01)
    assert cond(), f"timed out waiting for {what}"


async def main():
    # Real Brain, mocked STT/TTS/LLM (same recipe as test_wake_gating).
    server.transcribe = ScriptedSTT(["irrelevant"])
    server.get_model = lambda *a, **k: None
    server.Synthesizer = FakeSynth
    brain = server.Brain(tts_backend="kokoro", wake_enabled=True,
                         followup_seconds=0.6)

    client = FakeClient("c1", "alice")
    ws = SocketWS()
    handler = asyncio.create_task(server.handle_client(ws, brain, client))

    try:
        # welcome lands first (handle_client sends it on connect); outgoing
        # messages go to client.ws, incoming frames are pushed to the socket
        await wait_for(lambda: any(m["type"] == "welcome"
                                  for m in client.ws.sent), "welcome")

        # --- playback_start from the socket opens the playing flag ---------
        assert not client.playing
        ws.push({"type": "playback_start"})
        await wait_for(lambda: client.playing, "client.playing after start")
        print("ok  playback_start frame set client.playing")

        # --- playback_done clears it and anchors the follow-up window ------
        ws.push({"type": "playback_done"})
        await wait_for(lambda: not client.playing,
                       "client.playing cleared after done")
        assert brain._wake_window_open(client), \
            "playback_done did not open the follow-up window"
        print("ok  playback_done frame cleared playing + opened window")

        # --- no error frames were produced by either message ---------------
        assert not [m for m in client.ws.sent if m["type"] == "error"], \
            f"unexpected error frames: {client.ws.sent}"
        print("ok  no error frames")

        # --- disconnect cleans up (window closed, client removed) ----------
        ws.close()
        await handler
        assert client.id not in brain.clients
        assert client.id not in brain._wake_windows
        print("ok  disconnect cleanup")
    finally:
        if not handler.done():
            handler.cancel()

    print("PLAYBACK WS ROUTING OK")


if __name__ == "__main__":
    asyncio.run(main())
