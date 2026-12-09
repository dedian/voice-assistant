#!/usr/bin/env python3
"""Stage 2: terminal thin client for the networked voice assistant.

Connects to server.py over WebSocket. Text is the primary interface: type a
message (or push-to-talk with !), the reply streams in as text and is spoken
(TTS audio comes back from the server and is played here). The server does
STT/LLM/TTS; this client only captures the mic and plays audio.

Multi-client (Stage 2): the server broadcasts the shared conversation, so
this client also shows what OTHER devices say/heard. TTS audio only arrives
for turns this client started (the server sends audio to the origin device
only). Sends don't block: you can type the next message while a turn runs
(the server queues turns FIFO).

Run (server.py must be running first):
    .venv/bin/python client.py --token <token>
    .venv/bin/python client.py --name desk --mic --mic-device 13
"""
import argparse
import asyncio
import base64
import json
import queue
import ssl
import threading
from urllib.parse import urlencode

import numpy as np
import sounddevice as sd
import websockets

HOST = "localhost"
DEFAULT_PORT = 8765


class Player:
    """Queue-based audio playback (plays chunks in order, non-blocking)."""

    def __init__(self):
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            audio, sr = item
            try:
                sd.play(audio, sr)
                sd.wait()
            except Exception as e:
                print(f"[play] {e}")
            self._q.task_done()

    def play(self, audio, sr):
        self._q.put((audio, sr))

    def wait(self):
        self._q.join()

    def stop(self):
        self._q.put(None)
        self._q.join()


def _audio(msg):
    audio = np.frombuffer(base64.b64decode(msg["data"]), np.float32)
    return audio, msg.get("sample_rate", 24000)


class Term:
    """Renders the shared conversation as it streams in from the server."""

    def __init__(self):
        self.player = Player()
        self.my_id = None
        self.pending = False   # a turn of ours is in flight

    def _peer(self, msg):
        name = msg.get("name", "?")
        return f"[{name}] " if msg.get("origin") != self.my_id else ""

    async def recv_loop(self, ws):
        while True:
            raw = await ws.recv()
            msg = json.loads(raw)
            t = msg.get("type")
            if t == "welcome":
                self.my_id = msg.get("client_id")
                print(f"(you are '{msg.get('name')}', id {self.my_id})")
            elif t == "history":
                msgs = msg.get("messages") or []
                if msgs:
                    print("--- conversation so far ---")
                    for m in msgs:
                        who = "assistant" if m.get("role") == "assistant" else "user"
                        body = m.get("content") or ""
                        # skip tool-call scaffolding rows
                        if m.get("role") == "assistant" and not body:
                            continue
                        print(f"  {who}> {body}")
                    print("---")
                if msg.get("in_turn"):
                    print("(a turn is in progress on another device)")
            elif t == "peer":
                ev = msg.get("event")
                who = msg.get("name", "?")
                if msg.get("client_id") != self.my_id:
                    print(f"({who} {ev})")
            elif t == "user":
                print(f"\n{self._peer(msg)}{msg.get('text', '')}", flush=True)
            elif t == "text":
                if msg.get("origin") == self.my_id:
                    print(msg.get("text", ""), end="", flush=True)
                else:
                    # stream peers' replies inline, newline-separated per event
                    print(f"{self._peer(msg)}{msg.get('text', '')}", end="", flush=True)
            elif t == "audio":
                # Server sends audio to the origin device only.
                audio, sr = _audio(msg)
                self.player.play(audio, sr)
            elif t == "heard":
                # The "user" echo covers the transcript for my own speech;
                # just note the STT latency instead of a duplicate line.
                if msg.get("origin") == self.my_id:
                    print(f"  (stt {msg.get('elapsed', 0):.1f}s)", flush=True)
                else:
                    print(f"\n[heard] {self._peer(msg)}{msg.get('text', '')}  "
                          f"({msg.get('elapsed', 0):.1f}s)")
            elif t == "deduped":
                print(f"(dropped as duplicate of a recent question: "
                      f"{msg.get('text', '')})")
            elif t == "tool":
                print(f"  [tool: {msg.get('name', '')}]", end=" ", flush=True)
            elif t == "busy":
                print("\n(assistant is busy — turn dropped)")
            elif t == "error":
                print(f"\n[error] {msg.get('error', '')}")
            elif t == "cmd_reply":
                self.player.wait()
                print(msg.get("text", ""), flush=True)
            elif t == "done":
                if msg.get("origin") == self.my_id:
                    self.pending = False
                    self.player.wait()
                    print()


async def amain(args):
    # The server serves over TLS with a self-signed cert (see server.py). For a
    # trusted LAN we accept it without strict verification.
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE
    scheme = "ws" if args.no_tls else "wss"
    qs = urlencode({"name": args.name, **({"token": args.token} if args.token else {})})
    url = f"{scheme}://{args.host}:{args.port}?{qs}"

    term = Term()
    print(f"Connecting to assistant at {scheme}://{args.host}:{args.port} ...")

    async with websockets.connect(url, max_size=16 * 2**20,
                                  ssl=None if args.no_tls else ssl_ctx) as ws:
        hint = "Type /quit to exit" + (", ! to speak" if args.mic else "") + ".\n"
        print(hint)
        recv_task = asyncio.create_task(term.recv_loop(ws))
        try:
            while True:
                try:
                    user = await asyncio.to_thread(input, "you> ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                user = user.strip()
                if not user:
                    continue
                if user == "/quit":
                    break
                if user == "!":
                    if not args.mic:
                        print("(mic is off — restart with --mic)")
                        continue
                    try:
                        from stt import record_ptt
                        audio = await asyncio.to_thread(record_ptt, args.mic_device)
                    except (KeyboardInterrupt, EOFError):
                        print("\n(cancelled)")
                        continue
                    term.pending = True
                    await ws.send(json.dumps({
                        "type": "audio",
                        "data": base64.b64encode(
                            np.ascontiguousarray(audio).tobytes()).decode()}))
                    continue
                term.pending = True
                if user.startswith("/"):
                    parts = user.split(maxsplit=1)
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    await ws.send(json.dumps({"type": "cmd", "cmd": parts[0],
                                              "args": arg}))
                else:
                    await ws.send(json.dumps({"type": "text", "text": user}))
        finally:
            recv_task.cancel()
            try:
                await recv_task
            except asyncio.CancelledError:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--mic", action="store_true",
                        help="push-to-talk: type ! to speak (STT runs on the server)")
    parser.add_argument("--mic-device", type=int, default=13,
                        help="input device index (default 13 = pipewire default)")
    parser.add_argument("--no-tls", action="store_true",
                        help="connect plain ws:// (server must run with --no-tls)")
    parser.add_argument("--token", default=None,
                        help="shared auth token (or VOICE_TOKEN env)")
    parser.add_argument("--name", default="terminal",
                        help="display name for this client (shown to other devices)")
    args = parser.parse_args()

    try:
        asyncio.run(amain(args))
    except (ConnectionRefusedError, OSError) as e:
        print(f"could not connect — is server.py running? ({e})")
    except websockets.InvalidStatus as e:
        print(f"connection rejected (status {e.response.status_code}) — wrong or "
              f"missing --token?")
    finally:
        pass


if __name__ == "__main__":
    main()