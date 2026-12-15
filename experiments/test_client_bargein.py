#!/usr/bin/env python
"""Barge-in test for the TERMINAL client (client.py).

Same regression as the web client (see experiments/test_web_bargein.js): the
server-side turn can END (all audio sent, `done` sent) while the client is
still PLAYING the audio. A follow-up turn then starts with no `interrupted`
ever arriving, and its audio was appended behind the still-playing old audio.
The fix: on a `user` echo for MY OWN new turn, flush the player.

Drives Term.recv_loop() with a fake websocket and a fake player (no audio
device needed). Run:  .venv/bin/python experiments/test_client_bargein.py
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from client import Term  # noqa: E402


class FakePlayer:
    def __init__(self):
        self.flushes = 0
        self.waits = 0

    def flush(self):
        self.flushes += 1

    def wait(self):
        self.waits += 1


class FakeWS:
    def __init__(self, msgs):
        self.msgs = [json.dumps(m) for m in msgs]

    async def recv(self):
        if self.msgs:
            return self.msgs.pop(0)
        raise ConnectionClosedForTest()


class ConnectionClosedForTest(Exception):
    pass


failures = 0


def check(name, cond, detail=""):
    global failures
    if cond:
        print(f"  ok  {name}")
    else:
        failures += 1
        print(f"  FAIL {name} — {detail}")


def run_case(msgs):
    term = Term()
    player = FakePlayer()
    term.player = player
    ws = FakeWS(msgs)
    try:
        asyncio.run(term.recv_loop(ws))
    except ConnectionClosedForTest:
        pass
    return player


WELCOME = {"type": "welcome", "client_id": "me", "name": "term"}
MY_USER = {"type": "user", "text": "hi", "origin": "me", "name": "term"}
PEER_USER = {"type": "user", "text": "peer q", "origin": "other", "name": "phone"}
INTERRUPTED = {"type": "interrupted", "origin": "me"}

print("terminal client: `user` echo for my new turn flushes queued audio")
p = run_case([WELCOME, MY_USER])
check("my user echo flushed", p.flushes == 1, f"flushes={p.flushes}")

print("terminal client: peer's `user` echo does not flush my audio")
p = run_case([WELCOME, MY_USER, PEER_USER])
check("peer user echo did not flush", p.flushes == 1, f"flushes={p.flushes}")

print("terminal client: `interrupted` (server-side barge-in) still flushes")
p = run_case([WELCOME, INTERRUPTED])
check("interrupted flushed", p.flushes == 1, f"flushes={p.flushes}")

print("terminal client: before welcome (my_id unset) no flush on user echo")
p = run_case([MY_USER])
check("no flush before welcome", p.flushes == 0, f"flushes={p.flushes}")


# ---------- Player playback-transition callbacks ----------
# The wake gate anchors the follow-up window to when audio actually stops
# sounding, so Player must fire on_start (idle->playing) and on_idle
# (playing->idle) exactly once per transition. Driven with a fake sd.
import threading  # noqa: E402
import time  # noqa: E402
import numpy as np  # noqa: E402
import client as client_mod  # noqa: E402


class FakeSD:
    def __init__(self):
        self._unblock = threading.Event()
        self.stops = 0

    def play(self, audio, sr):
        pass

    def wait(self):
        self._unblock.wait(timeout=5)
        self._unblock.clear()

    def stop(self):
        self.stops += 1
        self._unblock.set()


print("terminal client: Player reports playback start/idle transitions")
fake_sd = FakeSD()
real_sd = client_mod.sd
client_mod.sd = fake_sd
try:
    events = []
    p = client_mod.Player()
    p.on_start = lambda: events.append("start")
    p.on_idle = lambda: events.append("idle")

    def wait_for(cond, what):
        deadline = time.time() + 5
        while not cond() and time.time() < deadline:
            time.sleep(0.01)
        assert cond(), f"timed out waiting for {what}: {events}"

    p.play(np.zeros(1600, np.float32), 16000)
    wait_for(lambda: "start" in events, "on_start")
    check("first item fired on_start", True)
    fake_sd._unblock.set()                    # item finishes playing
    wait_for(lambda: "idle" in events, "on_idle")
    check("drained queue fired on_idle", True)
    p.play(np.zeros(1600, np.float32), 16000)
    wait_for(lambda: events.count("start") == 2, "second on_start")
    p.flush()                                 # barge-in: cut it
    check("flush called sd.stop", fake_sd.stops >= 1, f"stops={fake_sd.stops}")
    wait_for(lambda: events.count("idle") == 2, "second on_idle")
    check("flushed playback fired on_idle", True)
    p.stop()
finally:
    client_mod.sd = real_sd

print("CLIENT BARGE-IN OK" if not failures else f"\n{failures} FAILURE(S)")
sys.exit(1 if failures else 0)
