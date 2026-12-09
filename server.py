#!/usr/bin/env python3
"""Stage 1: WebSocket server for the networked voice assistant.

Wraps the existing run_turn() loop (chat.py) so thin clients (terminal
client.py, or a future web page) can send text or push-to-talk audio and
receive streamed text + TTS audio. Single shared conversation (single-user,
multi-device — see DESIGN.md); turns are serialized with a lock. STT/LLM/TTS
live here (server-side); clients are thin.

Wire protocol (JSON over WebSocket):
  client -> server:
    {"type":"text","text":"..."}              typed text
    {"type":"audio","data":<b64 float32 mono>,"sample_rate":<int, optional>}   push-to-talk
        (sample_rate defaults to 16000; the server resamples to 16 kHz before STT,
         so clients can send at their native capture rate)
    {"type":"cmd","cmd":"/reset|/prompt|/think|/voices","args":"..."}
    {"type":"stop"}                           (barge-in; real effect in Stage 2)
  server -> client:
    {"type":"text","text":<delta>}            streamed reply text
    {"type":"audio","data":<b64 float32 24k>,"sample_rate":24000}   TTS
    {"type":"heard","text":"...","elapsed":0.3}   STT result for audio input
    {"type":"cmd_reply","text":"..."}         response to a /command
    {"type":"error","error":"..."}
    {"type":"done"}                           turn complete

The web client (web/index.html) is served over the SAME port as the WebSocket,
so a phone or laptop on the LAN can just open https://<this-box-ip>:8765/.
process_request() splits the two on the "Upgrade: websocket" header (plain
HTTP -> serve the page, WebSocket -> proceed).

Browsers only allow the mic (getUserMedia) in a secure context, so the server
serves over TLS by default with a self-signed cert (auto-generated in certs/ on
first run; accept the warning once on the phone). Use --no-tls for plain
ws://http (mic then only works from localhost).

Run:
    .venv/bin/python server.py
    .venv/bin/python server.py --voice af_bella --port 8765
"""
import argparse
import asyncio
import base64
import http
import json
import math
import socket
import ssl
import subprocess
import threading
from pathlib import Path

import numpy as np
import websockets
from scipy.signal import resample_poly
from websockets.datastructures import Headers
from websockets.http11 import Response

import chat
from stt import get_model, transcribe
from tts import SAMPLE_RATE, Synthesizer, VOICES

HOST = "0.0.0.0"
DEFAULT_PORT = 8765


def _b64(audio: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(audio).tobytes()).decode()


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample float32 mono to 16 kHz (faster-whisper's expected rate).

    Browsers often ignore AudioContext({sampleRate:16000}) and run at the
    hardware rate (e.g. 48 kHz), so we resample here rather than assume 16 kHz.
    """
    if sr == 16000:
        return audio
    g = math.gcd(sr, 16000)
    return resample_poly(audio, 16000 // g, sr // g).astype(np.float32)


# --- Web client, served over plain HTTP on the same port as the WebSocket ---
WEB_DIR = Path(__file__).resolve().parent / "web"
_CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".png": "image/png",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".txt": "text/plain; charset=utf-8",
}


def _lan_ip() -> str:
    """Best-effort LAN IP so we can print a URL the phone can actually open."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"
    finally:
        s.close()


CERT_DIR = Path(__file__).resolve().parent / "certs"


def _ensure_cert() -> tuple[str, str]:
    """Return (certfile, keyfile), generating a self-signed cert if needed.

    Browsers only expose the mic (getUserMedia) in a secure context, so we serve
    over TLS. The current LAN IP goes in the SAN so the phone's cert check
    passes. If the box's IP changes, delete certs/ to regenerate.
    """
    CERT_DIR.mkdir(exist_ok=True)
    cert, key = CERT_DIR / "server.pem", CERT_DIR / "server.key"
    if cert.exists() and key.exists():
        return str(cert), str(key)
    ip = _lan_ip()
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048",
         "-keyout", str(key), "-out", str(cert),
         "-days", "3650", "-nodes",
         "-subj", "/CN=voice-assistant",
         "-addext", f"subjectAltName=DNS:localhost,IP:127.0.0.1,IP:{ip}"],
        check=True, capture_output=True)
    print(f"[tls] generated self-signed cert (SAN: localhost, 127.0.0.1, {ip}) "
          f"-> {cert}", flush=True)
    return str(cert), str(key)


def _http_response(status, ctype, data):
    """Build a clean HTTP response (no stale Content-Length/Type from reject())."""
    headers = Headers([
        ("Content-Type", ctype),
        ("Content-Length", str(len(data))),
        ("Connection", "close"),
    ])
    return Response(status, http.HTTPStatus(status).phrase, headers, data)


def _serve_static(connection, request):
    """Serve a file from web/ over plain HTTP (the browser client)."""
    path = request.path.split("?", 1)[0]
    if path in ("", "/"):
        path = "/index.html"
    root = WEB_DIR.resolve()
    file_path = (root / path.lstrip("/")).resolve()
    if root not in file_path.parents and file_path != root:
        return _http_response(404, "text/plain; charset=utf-8", b"Not found\n")
    if not file_path.is_file():
        return _http_response(404, "text/plain; charset=utf-8", b"Not found\n")
    data = file_path.read_bytes()
    ctype = _CONTENT_TYPES.get(file_path.suffix.lower(), "application/octet-stream")
    return _http_response(200, ctype, data)


def process_request(connection, request):
    """Serve the web client for plain HTTP; let WebSocket handshakes proceed.

    A WebSocket opening handshake carries an "Upgrade: websocket" header; a
    browser loading the page does not. We split on that so HTTP and WS share
    one port. Returning None lets the WebSocket handshake continue normally.
    """
    if request.headers.get("Upgrade", "").lower() != "websocket":
        return _serve_static(connection, request)
    return None


class Brain:
    """The always-on assistant: shared conversation + STT + LLM + TTS.

    Single-user by design (DESIGN.md): one shared messages list, turns
    serialized by self.lock. STT/TTS are server-side; clients are thin.
    """

    def __init__(self, voice="af_heart", tts_device="auto", model="qwen4-35b-a3b-gguf"):
        chat.MODEL = model
        self.model = model
        self.system = chat.build_system(open(chat.SYSTEM_PROMPT_FILE).read().strip())
        self.messages = [{"role": "system", "content": self.system}]
        self.think = False
        self.synth = Synthesizer(voice=voice, device=tts_device)
        self.lock = asyncio.Lock()
        threading.Thread(target=get_model, daemon=True).start()  # warm STT in bg

    async def _speak(self, ws, text, loop):
        """Synthesize text (in executor) and send the resulting audio to the client."""
        audio = await loop.run_in_executor(None, lambda: self.synth.synthesize(text))
        await ws.send(json.dumps({"type": "audio", "data": _b64(audio),
                                  "sample_rate": SAMPLE_RATE}))

    async def _turn(self, ws, user, loop):
        self.messages.append({"role": "user", "content": user})

        route, phrase = await loop.run_in_executor(None, lambda: chat.classify(user))
        if self.think:
            chat.ENABLE_THINKING, phrase = True, None
        else:
            chat.ENABLE_THINKING = (route == "HARD")

        def send_sync(payload):
            # Called from the worker thread running the turn below.
            asyncio.run_coroutine_threadsafe(ws.send(json.dumps(payload)), loop).result()

        if chat.ENABLE_THINKING:
            say = phrase or chat.THINK_PHRASE
            await self._speak(ws, say, loop)
            await ws.send(json.dumps({"type": "text", "text": say + " "}))

        def on_token(tok):
            send_sync({"type": "text", "text": tok})

        def on_tool():
            audio = self.synth.synthesize(chat.TOOL_PHRASE)  # blocking, in worker thread
            send_sync({"type": "audio", "data": _b64(audio), "sample_rate": SAMPLE_RATE})
            send_sync({"type": "text", "text": chat.TOOL_PHRASE + " "})

        try:
            reply = await loop.run_in_executor(
                None, lambda: chat.run_turn(self.messages, on_sentence=None,
                                            on_tool=on_tool, on_token=on_token))
        except Exception as e:
            self.messages.pop()  # drop the user turn on error
            await ws.send(json.dumps({"type": "error", "error": str(e)}))
            await ws.send(json.dumps({"type": "done"}))
            return
        self.messages.append({"role": "assistant", "content": reply or ""})
        if reply:
            await self._speak(ws, reply, loop)
        await ws.send(json.dumps({"type": "done"}))
        print(f"[turn] {user[:50]!r} -> {len(reply or '')} chars", flush=True)

    async def _cmd(self, ws, cmd, args, loop):
        if cmd == "/reset":
            self.messages = [{"role": "system", "content": self.system}]
            await ws.send(json.dumps({"type": "cmd_reply", "text": "(history cleared)"}))
        elif cmd == "/prompt":
            await ws.send(json.dumps({"type": "cmd_reply", "text": self.system}))
        elif cmd == "/think":
            self.think = not self.think
            state = ("ON (force reasoning every message)" if self.think
                     else "off (auto-route)")
            await ws.send(json.dumps({"type": "cmd_reply", "text": f"thinking: {state}"}))
        elif cmd == "/voices":
            if args and args in VOICES:
                self.synth.set_voice(args)
                await self._speak(ws, f"Voice set to {args}. How do I sound now?", loop)
                await ws.send(json.dumps({"type": "cmd_reply", "text": f"voice: {args}"}))
            else:
                lines = ["Available voices (current marked with *):"]
                lines += [f"  {'*' if v == self.synth.voice else ' '} {v}" for v in VOICES]
                await ws.send(json.dumps({"type": "cmd_reply", "text": "\n".join(lines)}))
        else:
            await ws.send(json.dumps({"type": "cmd_reply", "text": f"(unknown command: {cmd})"}))
        # End every command turn with `done`, like text/audio turns, so clients can
        # drain uniformly (break on done) regardless of turn type.
        await ws.send(json.dumps({"type": "done"}))


async def handle_client(ws, brain):
    loop = asyncio.get_running_loop()
    print(f"[client] connected", flush=True)
    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            t = msg.get("type")
            if t == "text":
                user = (msg.get("text") or "").strip()
                if user:
                    async with brain.lock:
                        await brain._turn(ws, user, loop)
            elif t == "audio":
                audio = np.frombuffer(base64.b64decode(msg["data"]), np.float32)
                sr = int(msg.get("sample_rate", 16000))
                if sr != 16000:
                    audio = _resample_to_16k(audio, sr)
                    print(f"[client] resampled {sr}Hz -> 16000Hz ({len(audio)} samples)", flush=True)
                heard, elapsed, _dur = await loop.run_in_executor(None, transcribe, audio)
                heard = heard.strip()
                await ws.send(json.dumps({"type": "heard", "text": heard,
                                          "elapsed": round(elapsed, 2)}))
                if not heard:
                    await ws.send(json.dumps({"type": "done"}))
                    continue
                async with brain.lock:
                    await brain._turn(ws, heard, loop)
            elif t == "cmd":
                await brain._cmd(ws, msg.get("cmd", ""), (msg.get("args") or "").strip(), loop)
            elif t == "stop":
                # Stage 1a: the whole reply is synthesized after the turn, so there's
                # nothing to cancel yet. Real barge-in (flush audio + cancel LLM) = Stage 2.
                await ws.send(json.dumps({"type": "done"}))
    except websockets.ConnectionClosed:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--voice", default="af_heart")
    parser.add_argument("--tts-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--model", default="qwen4-35b-a3b-gguf")
    parser.add_argument("--no-tls", action="store_true",
                        help="serve plain ws://http instead of wss://https "
                             "(mic then only works from localhost)")
    args = parser.parse_args()

    brain = Brain(voice=args.voice, tts_device=args.tts_device, model=args.model)

    async def handler(ws):
        await handle_client(ws, brain)

    ssl_ctx = None
    if not args.no_tls:
        cert, key = _ensure_cert()
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(cert, key)
    scheme, pagescheme = ("wss", "https") if ssl_ctx else ("ws", "http")

    async def amain():
        async with websockets.serve(handler, args.host, args.port,
                                   max_size=16 * 2**20,  # long TTS replies can be several MB
                                   process_request=process_request,
                                   ssl=ssl_ctx):
            print(f"[server] assistant on {scheme}://{args.host}:{args.port} "
                  f"(model {args.model}, voice {args.voice}) — waiting for clients", flush=True)
            print(f"[server] web client:  {pagescheme}://{_lan_ip()}:{args.port}/ "
                  f"(open on a phone/laptop on the LAN; accept the self-signed cert once)",
                  flush=True)
            await asyncio.Future()  # run forever

    asyncio.run(amain())


if __name__ == "__main__":
    main()
