#!/usr/bin/env python3
"""Stage 2: terminal thin client for the networked voice assistant.

Connects to server.py over WebSocket. Text is the primary interface: type a
message (or speak with --mic: hands-free capture streams the mic to the
server's VAD, and ! stays as a push-to-talk fallback), the reply streams in
as text and is spoken (TTS audio comes back from the server and is played
here). The server does STT/VAD/LLM/TTS; this client only captures the mic
and plays audio.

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
    """Queue-based audio playback (plays chunks in order, non-blocking).

    on_start / on_idle are called from the playback thread on transitions
    (idle -> playing, playing -> idle). The terminal client uses them to
    report playback state to the server, which anchors the wake gate's
    follow-up window to when audio actually stops sounding.
    """

    def __init__(self):
        self._q = queue.Queue()
        self._playing = False   # last item still sounding (sd.wait not returned)
        self.on_start = None    # thread callback: playback begins
        self.on_idle = None     # thread callback: queue drained, nothing sounding
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            item = self._q.get()
            if item is None:
                self._q.task_done()
                break
            audio, sr = item
            if not self._playing and self.on_start:
                self.on_start()
            self._playing = True
            try:
                sd.play(audio, sr)
                sd.wait()
            except Exception as e:
                print(f"[play] {e}")
            finally:
                self._playing = False
            self._q.task_done()
            if self._q.empty() and self.on_idle:
                self.on_idle()

    @property
    def busy(self) -> bool:
        """True while anything is queued or still sounding (half-duplex gate)."""
        return not self._q.empty() or self._playing

    def play(self, audio, sr):
        self._q.put((audio, sr))

    def wait(self):
        self._q.join()

    def stop(self):
        self._q.put(None)
        self._q.join()

    def flush(self):
        """Drop queued audio + silence the current chunk WITHOUT stopping the
        player thread (barge-in: the next turn keeps using this Player).

        Drains the queue (task_done-ing each dropped item so a later join()
        doesn't hang), then sd.stop() unblocks sd.wait() in _run, which loops
        back and blocks on the now-empty queue.
        """
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
            self._q.task_done()
        sd.stop()


def _audio(msg):
    audio = np.frombuffer(base64.b64decode(msg["data"]), np.float32)
    return audio, msg.get("sample_rate", 24000)


class MicStream:
    """Hands-free capture: continuous mic audio streamed to the server as
    `chunk` messages; the server's Silero VAD (vad.py) does the endpointing.

    Half-duplex: audio is dropped while this client's own TTS is playing or
    one of our turns is in flight — otherwise the mic would hear us answer
    our own question and submit it back.
    """

    def __init__(self, ws, loop, term, device):
        self._ws, self._loop, self._term = ws, loop, term
        self._device = device
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.ptt = False   # PTT recording owns the mic; pause streaming

    def start(self):
        def cb(indata, frames, t, status):
            self._q.put(indata[:, 0].copy())
        self._stream = sd.InputStream(samplerate=16000, channels=1, dtype="float32",
                                      blocksize=1600, device=self._device, callback=cb)
        self._stream.start()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            try:
                block = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self.ptt or self._term.pending or self._term.player.busy:
                # Gated: drain stale audio so we don't dump old speech later.
                while not self._q.empty():
                    try:
                        self._q.get_nowait()
                    except queue.Empty:
                        break
                continue
            payload = json.dumps({"type": "chunk", "sample_rate": 16000,
                                  "data": base64.b64encode(
                                      np.ascontiguousarray(block).tobytes()).decode()})
            try:
                asyncio.run_coroutine_threadsafe(
                    self._ws.send(payload), self._loop).result(timeout=5)
            except Exception:
                # ws closed / loop gone: stop the InputStream too, or it keeps
                # capturing into the unbounded queue until the process exits.
                self.stop()
                return

    def stop(self):
        self._stop.set()
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass


class Term:
    """Renders the shared conversation as it streams in from the server."""

    def __init__(self):
        self.player = Player()
        self.my_id = None
        self.pending = False   # a turn of ours is in flight
        self._ws = None
        self._loop = None
        self.player.on_start = lambda: self._report_playback("playback_start")
        self.player.on_idle = lambda: self._report_playback("playback_done")

    def _report_playback(self, t):
        """Tell the server when my speakers start/stop (wake-window anchor).

        Called from the player thread; hop to the event loop to send.
        """
        if self._ws is None or self._loop is None:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._ws.send(json.dumps({"type": t})), self._loop)
            fut.add_done_callback(
                lambda f: None if f.cancelled() else f.exception())
        except Exception:
            pass

    def _peer(self, msg):
        name = msg.get("name", "?")
        return f"[{name}] " if msg.get("origin") != self.my_id else ""

    async def recv_loop(self, ws):
        self._ws = ws
        self._loop = asyncio.get_running_loop()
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
                # Client-side barge-in: my new turn starts while the previous
                # reply's audio is still playing. The server-side turn may
                # already have ended (TTS sends faster than playback), so no
                # `interrupted` will come — flush here or the new reply queues
                # behind the old audio.
                if msg.get("origin") == self.my_id:
                    self.player.flush()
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
                why = ("self-echo" if msg.get("reason") == "echo"
                       else "duplicate of a recent question")
                print(f"(dropped as {why}: {msg.get('text', '')})")
            elif t == "tool":
                print(f"  [tool: {msg.get('name', '')}]", end=" ", flush=True)
            elif t == "busy":
                print("\n(assistant is busy — turn dropped)")
            elif t == "interrupted":
                # Barge-in / stop: turn cancelled. Drop TTS still queued/playing
                # so the next utterance is heard cleanly (player thread survives).
                self.player.flush()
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
        mic = None
        if args.mic:
            mic = MicStream(ws, asyncio.get_running_loop(), term, args.mic_device)
            mic.start()
        hint = "Type /quit to exit" + (
            ", ! push-to-talk; mic is live (hands-free)" if args.mic else "") + ".\n"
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
                    if mic:
                        mic.ptt = True   # hands-free stream pauses for the hold
                    try:
                        from stt import record_ptt
                        audio = await asyncio.to_thread(record_ptt, args.mic_device)
                    except (KeyboardInterrupt, EOFError):
                        print("\n(cancelled)")
                        continue
                    finally:
                        if mic:
                            mic.ptt = False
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
            if mic:
                mic.stop()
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
                        help="enable the mic: hands-free streaming (server-side "
                             "VAD); ! stays as a push-to-talk fallback")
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