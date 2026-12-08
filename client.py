#!/usr/bin/env python3
"""Stage 1: terminal thin client for the networked voice assistant.

Connects to server.py over WebSocket. Text is the primary interface: type a
message (or push-to-talk with !), the reply streams in as text and is spoken
(TTS audio comes back from the server and is played here). The server does
STT/LLM/TTS; this client only captures the mic and plays audio.

Run (server.py must be running first):
    .venv/bin/python client.py
    .venv/bin/python client.py --mic --mic-device 13
"""
import argparse
import asyncio
import base64
import json
import queue
import ssl
import threading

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


async def recv_loop(ws, player):
    """Drain server messages: print text, play audio. Returns on 'done' or 'cmd_reply'."""
    while True:
        raw = await ws.recv()
        msg = json.loads(raw)
        t = msg.get("type")
        if t == "text":
            print(msg.get("text", ""), end="", flush=True)
        elif t == "audio":
            audio, sr = _audio(msg)
            player.play(audio, sr)
        elif t == "heard":
            print(f"\n[heard] {msg.get('text', '')}  ({msg.get('elapsed', 0):.1f}s)")
        elif t == "tool":
            print(f"  [tool: {msg.get('name', '')}]", end=" ", flush=True)
        elif t == "error":
            print(f"\n[error] {msg.get('error', '')}")
        elif t == "cmd_reply":
            player.wait()
            print(msg.get("text", ""), flush=True)
            return
        elif t == "done":
            player.wait()
            print()
            return


async def send_turn(ws, player, payload):
    await ws.send(json.dumps(payload))
    await recv_loop(ws, player)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--mic", action="store_true",
                        help="push-to-talk: type ! to speak (STT runs on the server)")
    parser.add_argument("--mic-device", type=int, default=13,
                        help="input device index (default 13 = pipewire default)")
    parser.add_argument("--no-tls", action="store_true",
                        help="connect plain ws:// (server must run with --no-tls)")
    args = parser.parse_args()

    # The server serves over TLS with a self-signed cert (see server.py). For a
    # trusted LAN we accept it without strict verification.
    ssl_ctx = ssl.create_default_context()
    ssl_ctx.check_hostname = False
    ssl_ctx.verify_mode = ssl.CERT_NONE
    scheme = "ws" if args.no_tls else "wss"
    url = f"{scheme}://{args.host}:{args.port}"

    player = Player()
    print(f"Connecting to assistant at {url} ...")

    async def amain():
        async with websockets.connect(url, max_size=16 * 2**20,
                                     ssl=None if args.no_tls else ssl_ctx) as ws:  # match server
            hint = "Type /quit to exit" + (", ! to speak" if args.mic else "") + ".\n"
            print(hint)
            while True:
                try:
                    user = input("you> ")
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
                        audio = record_ptt(args.mic_device)
                    except (KeyboardInterrupt, EOFError):
                        print("\n(cancelled)")
                        continue
                    payload = {"type": "audio",
                               "data": base64.b64encode(
                                   np.ascontiguousarray(audio).tobytes()).decode()}
                    await send_turn(ws, player, payload)
                    continue
                if user.startswith("/"):
                    parts = user.split(maxsplit=1)
                    arg = parts[1].strip() if len(parts) > 1 else ""
                    await send_turn(ws, player, {"type": "cmd", "cmd": parts[0], "args": arg})
                    continue
                print("assistant> ", end="", flush=True)
                await send_turn(ws, player, {"type": "text", "text": user})

    try:
        asyncio.run(amain())
    except ConnectionRefusedError:
        print(f"could not connect to {url} — is server.py running?")
    finally:
        player.stop()


if __name__ == "__main__":
    main()
