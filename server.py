#!/usr/bin/env python3
"""Stage 2: multi-client WebSocket server for the networked voice assistant.

Wraps the existing run_turn() loop (chat.py) so thin clients (terminal
client.py, or the web page) can send text or push-to-talk audio and receive
streamed text + TTS audio. STT/LLM/TTS live here (server-side); clients are
thin.

Stage 2 (multi-client, one shared conversation — see DESIGN.md):
  * Client registry: every connection gets an id + display name; all clients
    tap into the SAME conversation (one shared messages list).
  * Broadcast: text deltas / heard / tool events go to every client (tagged
    with the origin); TTS audio goes ONLY to the device that asked (one
    speaker at a time — observers read the text).
  * FIFO turn queue: turns from all clients are serialized by a single worker
    (cap MAX_PENDING; over the cap -> {"type":"busy"}).
  * Multi-mic dedup: transcripts near-identical to one seen in the last
    DEDUP_WINDOW seconds are dropped (two mics catching the same utterance).
  * Presence: {"type":"peer", ...joined/left} so clients see who's on.
  * Late-join sync: a new client gets the tail of the conversation + whether
    a turn is in flight ({"type":"history", ...}).
  * Token auth (OPTIONAL, off by default): shared secret via ?token= on the
    WebSocket handshake (401 on mismatch). Enable with --token / VOICE_TOKEN.

Wire protocol (JSON over WebSocket):
  client -> server:
    {"type":"text","text":"..."}              typed text
    {"type":"audio","data":<b64 float32 mono>,"sample_rate":<int, optional>}
        push-to-talk (server resamples to 16 kHz before STT)
    {"type":"chunk","data":<b64 float32 mono>,"sample_rate":<int, optional>}
        hands-free mic stream; server-side Silero VAD + endpointing (vad.py)
        turns it into whole utterances, handled like push-to-talk audio
    {"type":"cmd","cmd":"/reset|/prompt|/voices","args":"..."}
    {"type":"stop"}                           barge-in: cancel the in-flight turn
                                              (LLM stream + queued TTS) and flush
                                              this client's audio; replies with
                                              {"type":"interrupted"} then {"type":"done"}
  server -> client:
    {"type":"welcome","client_id":"...","name":"..."}   your identity
    {"type":"history","messages":[...],"in_turn":bool}  late-join sync
    {"type":"peer","client_id":"...","name":"...","event":"joined|left"}
    {"type":"user","text":"...","origin":"...","name":"..."}  someone's input
    {"type":"text","text":<delta>,"origin":"...","name":"..."}  streamed reply
    {"type":"audio","data":<b64 float32 24k>,"sample_rate":24000}
        TTS (origin only). Replies are synthesized per sentence as the LLM
        streams, so a turn may deliver several audio chunks in order.
    {"type":"heard","text":"...","elapsed":0.3,"origin":"...","name":"..."}
    {"type":"deduped","text":"...","reason":"duplicate|echo"}
        dropped as a multi-mic duplicate, as the assistant's own voice, or as
        an echo of the wake earcon ("Yes?")
    {"type":"ignored","text":"...","reason":"no-wake"}
        hands-free utterance with no wake phrase ("hey betty") outside the
        per-client follow-up window — not addressed to the assistant, never
        reaches the LLM (see wake.py; --no-wake disables)
    {"type":"tool","name":"..."}
    {"type":"cmd_reply","text":"..."}
    {"type":"busy"}                           queue full, turn dropped
    {"type":"error","error":"..."}
    {"type":"interrupted","origin":"..."}     your turn was cancelled (barge-in/stop):
                                              flush any buffered TTS audio now
    {"type":"done","origin":"..."}            your turn complete

The web client (web/index.html) is served over the SAME port as the WebSocket,
so a phone or laptop on the LAN can just open https://<this-box-ip>:8765/.
process_request() splits the two on the "Upgrade: websocket" header. Browsers
only allow the mic (getUserMedia) in a secure context, so the server serves
over TLS by default with a self-signed cert (auto-generated in certs/).

Auth is OFF by default (LAN-only, behind a firewall, single household). To turn
it on: --token hunter2 (or VOICE_TOKEN env); clients then pass ?token=...

Run:
    .venv/bin/python server.py
    .venv/bin/python server.py --voice af_bella --port 8765
    .venv/bin/python server.py --tts-backend breeze   # needs breeze-server running
"""
import argparse
import asyncio
import base64
import difflib
import http
import json
import math
import os
import queue
import re
import secrets
import socket
import ssl
import subprocess
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import websockets
from scipy.signal import resample_poly
from websockets.datastructures import Headers
from websockets.http11 import Response

import chat
import vad
from stt import get_model, transcribe
from wake import WakeMatcher
from tts import (BREEZE_URL, BreezeSynthesizer, BreezeWSSession, SAMPLE_RATE,
                 Synthesizer, VOICES)

HOST = "0.0.0.0"
DEFAULT_PORT = 8765


def _b64(audio: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(audio).tobytes()).decode()


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """Resample float32 mono to 16 kHz (parakeet's expected rate).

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
    path = urlparse(request.path).path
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


# Set in main() from --token / VOICE_TOKEN / generated; None = auth disabled.
TOKEN: str | None = None


def process_request(connection, request):
    """Serve the web client for plain HTTP; let WebSocket handshakes proceed.

    Token auth (when enabled) gates the WebSocket handshake only (?token=...;
    the static page is harmless without it). Returning None lets the handshake
    continue.

    Origin check: WebSockets bypass CORS, so without this ANY webpage a client
    visits could open wss://<box>:8765/ and drive the assistant. Browsers
    always send Origin on WS handshakes; native clients (client.py) don't.
    We require the Origin's host:port to match the Host header (i.e. same
    origin); anything else is rejected with 403.
    """
    if request.headers.get("Upgrade", "").lower() != "websocket":
        return _serve_static(connection, request)
    origin = request.headers.get("Origin")
    if origin is not None:
        origin_host = urlparse(origin).netloc
        if origin_host != request.headers.get("Host", ""):
            print(f"[ws] rejected cross-site origin {origin!r}", flush=True)
            return _http_response(403, "text/plain; charset=utf-8",
                                  b"forbidden: cross-site origin\n")
    if TOKEN is not None:
        qs = parse_qs(urlparse(request.path).query)
        if (qs.get("token") or [None])[0] != TOKEN:
            return _http_response(401, "text/plain; charset=utf-8",
                                  b"unauthorized: bad or missing token\n")
    return None


@dataclass
class Client:
    id: str
    name: str
    ws: object
    playing: bool = False   # client is playing assistant audio (client-reported)
    # monotonic time the client last reported playback_done (None if it never
    # played anything). Echo plausibility uses this: a mic can only hear the
    # assistant around/briefly after real playback, not long after it ended.
    last_playback_end: float | None = None


@dataclass
class Job:
    kind: str          # "text" | "cmd"
    client: Client
    text: str = ""
    cmd: str = ""
    args: str = ""
    hands_free: bool = False   # arrived via the hands-free mic path (wake-gated)


class Brain:
    """The always-on assistant: shared conversation + STT + LLM + TTS.

    Single-user by design (DESIGN.md): one shared messages list, one FIFO turn
    queue drained by a single worker (run()), so turns are serialized and every
    client sees the same conversation. Text events broadcast to all clients;
    TTS audio goes only to the device that asked.
    """

    MAX_PENDING = 3        # queued turns over this -> busy
    DEDUP_WINDOW = 10.0    # seconds a transcript stays "recent" for dedup
    DEDUP_RATIO = 0.85     # fuzzy-match threshold for multi-mic dedup
    ECHO_RATIO = 0.75      # word-overlap vs last spoken turn that counts as echo
    # Seconds after playback_done a mic can still be hearing the assistant
    # (client audio buffer + AEC convergence + STT lag). The self-echo guard
    # only fires while an echo is physically plausible — see _is_self_echo.
    PLAYBACK_ECHO_GRACE = 3.0
    HISTORY_TAIL = 20      # non-system messages sent to a late joiner
    WAKE_HARD_CAP = 60.0   # a follow-up window never lives longer than this,
                           # however many in-window utterances re-arm it
    EARCON_ECHO_WINDOW = 5.0  # seconds an earcon stays "recent" for echo drops

    def __init__(self, voice="af_heart", tts_device="auto", model="qwen4-35b-a3b-gguf-voice",
                 tts_backend="kokoro", breeze_url=BREEZE_URL, tts_mode="stream",
                 tts_pause_ms=300, wake_name="betty", followup_seconds=10.0,
                 wake_enabled=True, wake_aliases=()):
        chat.MODEL = model
        self.model = model
        self.system = chat.build_system(open(chat.SYSTEM_PROMPT_FILE).read().strip())
        self._sys_mtime_ns = os.stat(chat.SYSTEM_PROMPT_FILE).st_mtime_ns
        self._sys_date = date.today()  # for the midnight rollover check in _maybe_reload_system
        self.messages = [{"role": "system", "content": self.system}]
        if tts_backend == "breeze":
            # Kokoro voice names mean nothing to Breeze — fall back to its
            # default (the registered reference-clip voice) unless a Breeze
            # voice id / description was given.
            if voice in VOICES:
                print(f"[server] voice '{voice}' is a Kokoro voice; "
                      f"using the Breeze default", flush=True)
                voice = None
            self.synth = BreezeSynthesizer(voice=voice, url=breeze_url)
        else:
            self.synth = Synthesizer(voice=voice, device=tts_device)
        # TTS granularity: "stream" (default) = one Breeze WS session per turn —
        # sentences are fed in as the LLM produces them (streaming first-audio
        # latency) while the session keeps the voice conditioning across pieces,
        # so prosody stays continuous. "sentence" = one synth call per sentence
        # (lowest latency, but each sentence is an independent generation, so
        # tone/volume can drift between them). stream is Breeze-only: with the
        # kokoro backend (or if the WS session fails to open) it falls back to
        # sentence HTTP synthesis.
        self.tts_mode = tts_mode
        self.tts_backend = tts_backend
        self.tts_pause_ms = tts_pause_ms
        # Wake-word gating (hands-free only): "Hey Betty" opens a per-client
        # follow-up window during which utterances reach the LLM without the
        # wake phrase. --no-wake restores the old always-on behavior.
        self.wake = WakeMatcher(wake_name, aliases=wake_aliases) if wake_enabled else None
        self.followup_seconds = followup_seconds
        self._wake_windows: dict[str, tuple[float, float]] = {}  # client -> (opened, expires)
        self._earcons: list[tuple[float, str]] = []  # (monotonic, earcon text) recently spoken
        threading.Thread(target=get_model, daemon=True).start()  # warm STT in bg
        # Stage 2 state
        self.clients: dict[str, Client] = {}
        self.queue: asyncio.Queue[Job] = asyncio.Queue()
        self.in_turn = False
        self._turn_client: Client | None = None  # origin of the in-flight turn
        self.recent: list[tuple[float, str]] = []   # (monotonic, transcript)
        self._spoken: list[str] = []  # what the assistant spoke last turn (echo guard)
        self._cancel = threading.Event()  # set to abort the in-flight turn (barge-in)
        self._name_n = 0

    # --- client registry / broadcast -------------------------------------

    def add_client(self, client: Client):
        self._name_n += 1
        if client.name in {c.name for c in self.clients.values()}:
            client.name = f"{client.name}-{self._name_n}"
        self.clients[client.id] = client

    def remove_client(self, client: Client):
        self.clients.pop(client.id, None)

    async def _send(self, client: Client, payload: dict):
        try:
            await client.ws.send(json.dumps(payload))
        except websockets.ConnectionClosed:
            pass

    async def _broadcast(self, payload: dict, only: Client | None = None,
                         exclude: Client | None = None):
        targets = [only] if only is not None else list(self.clients.values())
        if exclude is not None:
            targets = [c for c in targets if c is not exclude]
        await asyncio.gather(*(self._send(c, payload) for c in targets))

    def _origin(self, client: Client) -> dict:
        return {"origin": client.id, "name": client.name}

    # --- barge-in / stop -----------------------------------------------------

    async def interrupt(self, client: Client):
        """Cancel the in-flight turn (barge-in) and flush this client's audio.

        Sets the cancel flag the running turn polls (chat.run_turn checks it
        between deltas/tool calls; the TTS worker drops unsent sentences). The
        worker then finishes the turn with `interrupted` + `done`. We send
        `interrupted` here immediately so the client flushes its audio buffer
        without waiting for the worker to notice; if no turn is in flight (or
        queued) we also send `done` so the client clears its busy state.
        """
        self._cancel.set()
        await self._send(client, {"type": "interrupted", **self._origin(client)})
        if not self.in_turn and self.queue.empty():
            await self._send(client, {"type": "done", **self._origin(client)})

    # --- multi-mic dedup ---------------------------------------------------

    def _is_duplicate(self, text: str) -> bool:
        """True if a near-identical transcript was heard in the last window.

        Two mics on the LAN can catch the same utterance and transcribe it
        slightly differently — fuzzy matching handles that; the cost is that
        two people genuinely asking the same thing within ~10s collapse to
        one turn (acceptable at household scale, and the busy policy mostly
        prevents it anyway).
        """
        now = time.monotonic()
        self.recent = [(t, s) for (t, s) in self.recent if now - t <= self.DEDUP_WINDOW]
        low = text.lower()
        for _, prev in self.recent:
            if difflib.SequenceMatcher(None, prev.lower(), low).ratio() >= self.DEDUP_RATIO:
                return True
        self.recent.append((now, text))
        return False

    # --- wake-word gating (hands-free) --------------------------------------

    def _wake_window_open(self, client: Client, at: float | None = None) -> bool:
        """True if this client was inside its follow-up window at time `at`
        (default: now) — no wake phrase needed.

        `at` lets the gate be evaluated against when the utterance STARTED
        rather than when STT finished: a long utterance that begins inside
        the window must not be dropped just because the window expired
        mid-sentence (the user did intend to talk to us)."""
        win = self._wake_windows.get(client.id)
        if win is None:
            return False
        return (time.monotonic() if at is None else at) < win[1]

    def _wake_window_start(self, client: Client):
        """Open a fresh follow-up window (wake phrase heard, or wake-initiated
        turn finished). Resets the hard cap: a new window, new 60 s budget."""
        now = time.monotonic()
        self._wake_windows[client.id] = (now, now + self.followup_seconds)

    def _wake_window_renew(self, client: Client):
        """Extend an open window (in-window utterance, or turn completion).

        Capped at WAKE_HARD_CAP from the window's original start so continuous
        background chatter can't keep the window open forever.
        """
        win = self._wake_windows.get(client.id)
        if win is None:
            self._wake_window_start(client)
            return
        now = time.monotonic()
        expires = min(now + self.followup_seconds, win[0] + self.WAKE_HARD_CAP)
        self._wake_windows[client.id] = (win[0], max(expires, now))

    def _wake_window_close(self, client: Client):
        self._wake_windows.pop(client.id, None)

    def _turn_in_flight_for(self, client: Client) -> bool:
        """True while THIS client's turn is being generated/sent."""
        return self.in_turn and self._turn_client is client

    def on_playback(self, client: Client, started: bool):
        """Client-reported playback state (playback_start / playback_done).

        The server can't know when its audio stops SOUNDING — only the client
        can. playback_done anchors the follow-up window to real playback end:
        the window is active while the reply is playing and for
        followup_seconds after the last chunk ends on the client.
        """
        client.playing = started
        if not started:
            client.last_playback_end = time.monotonic()
        print(f"[playback] {client.name}: {'start' if started else 'done'}",
              flush=True)
        if not started and self.wake is not None:
            self._wake_window_start(client)

    async def _earcon(self, client: Client, text: str = "Yes?"):
        """Short spoken confirmation that the wake phrase landed (wake-only
        utterance). Sent as ordinary TTS audio to the origin client."""
        loop = asyncio.get_running_loop()
        audio = await loop.run_in_executor(None, lambda: self.synth.synthesize(text))
        await self._send(client, {"type": "audio", "data": _b64(audio),
                                  "sample_rate": SAMPLE_RATE})
        self._earcons.append((time.monotonic(), text))
        print(f"[wake] earcon {text!r} -> {client.name}", flush=True)

    def _is_earcon_echo(self, text: str) -> bool:
        """True if the transcript is what we just said as an earcon ("Yes?").

        The mic can hear the earcon from the device's own speaker (no AEC
        yet, and the web client streams continuously through playback); a
        short transcript matching a recent earcon is that echo, not a turn.
        """
        now = time.monotonic()
        self._earcons = [(t, s) for (t, s) in self._earcons
                         if now - t <= self.EARCON_ECHO_WINDOW]
        words = [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 1]
        if not words:
            return False
        for _, earcon in self._earcons:
            ew = [w for w in re.findall(r"[a-z0-9']+", earcon.lower()) if len(w) > 1]
            if words == ew or (len(words) == 1 and words[0] in ew):
                return True
        return False

    def _is_self_echo(self, text: str, client: Client | None = None,
                      speech_start: float | None = None) -> bool:
        """True if the transcript is mostly what the assistant just spoke.

        Guards the loop where a mic hears the assistant's voice from speakers
        (this device despite AEC, or another device in the room) and submits it
        back as a user turn. The reference is everything spoken so far —
        thinking/tool phrases plus the reply sentences the TTS worker has
        already sent (so it also covers an echo captured MID-turn, not just
        after the turn ends) — so a captured fragment of any of it still
        matches. `list()` snapshots the reference because the TTS worker
        thread appends to it concurrently.

        Word overlap alone is NOT sufficient (real-world 2026-12): a user who
        repeats the assistant's own offer back — "look something up on the web"
        right after "...or look things up on the web" — scores ~0.85 overlap
        and got silently dropped, twice in a row. Overlap can't tell "mic
        heard Betty" from "user echoed Betty", but PHYSICS can: a mic can only
        hear the assistant while (or shortly after) the audio is actually
        reaching the device. So a high-overlap transcript is only treated as an
        echo when an echo is plausible:

          - the client is playing audio right now, or
          - this client's turn is still in flight (TTS may be streaming), or
          - the utterance STARTED (VAD onset) no more than PLAYBACK_ECHO_GRACE
            after the client's last playback_done (buffer/AEC/STT lag).

        An utterance that began well after playback ended is the user talking,
        not a mic echo — however many of the assistant's words it contains.
        """
        spoken = " ".join(list(self._spoken))
        if not spoken:
            return False
        # Single-char tokens are noise ("p.m." -> p, m vs "pm"); drop them.
        words = [w for w in re.findall(r"[a-z0-9']+", text.lower()) if len(w) > 1]
        if len(words) < 4:
            return False
        ref = {w for w in re.findall(r"[a-z0-9']+", spoken.lower()) if len(w) > 1}
        if sum(w in ref for w in words) / len(words) < self.ECHO_RATIO:
            return False
        # Overlap matches — now require a physically plausible echo source.
        if client is not None:
            if client.playing or self._turn_in_flight_for(client):
                return True
            end = client.last_playback_end
            if end is None or speech_start is None:
                # No playback evidence either way: don't drop on overlap alone.
                return False
            return speech_start <= end + self.PLAYBACK_ECHO_GRACE
        # No client context (tests): fall back to overlap-only, old behaviour.
        return True

    # --- captured utterance (PTT or VAD endpoint) ---------------------------

    async def handle_utterance(self, client: Client, audio: np.ndarray, loop,
                               hands_free: bool = False,
                               speech_start: float | None = None):
        """STT one captured utterance; wake-gate (hands-free); dedup; submit.

        hands_free=True (the `chunk` path) additionally applies wake-word
        gating: the utterance must contain the wake phrase ("hey betty", fuzzy)
        or arrive inside the client's follow-up window, or it is dropped
        (`ignored`) without reaching the LLM — and without triggering barge-in.
        Typed text and PTT audio bypass the gate entirely.

        speech_start: monotonic time the utterance's speech BEGAN (VAD onset),
        if known. The follow-up window is checked against this instead of the
        post-STT clock, so a long utterance that starts in-window survives
        even if the window expires mid-sentence.
        """
        heard, elapsed, _dur = await loop.run_in_executor(None, transcribe, audio)
        heard = heard.strip()
        print(f"[stt] {elapsed:.2f}s: {heard!r} (from {client.name})", flush=True)
        await self._send(client, {"type": "heard", "text": heard,
                                  "elapsed": round(elapsed, 2),
                                  **self._origin(client)})
        if not heard:
            await self._send(client, {"type": "done", **self._origin(client)})
            return
        if hands_free and self.wake is not None:
            # The gate is open in three cases: the timed follow-up window is
            # live, the client is still PLAYING the reply (client-reported),
            # or its own turn is still in flight server-side. From the
            # listener's point of view the conversation is active until the
            # audio stops sounding — server-side completion (LLM/TTS done,
            # audio sent) is an implementation detail.
            in_window = (self._wake_window_open(client, at=speech_start)
                         or client.playing
                         or self._turn_in_flight_for(client))
            matched = self.wake.matches(heard)
            if in_window:
                self._wake_window_renew(client)   # conversation continues
            if matched:
                # Strip the wake phrase whether we were woken or already in
                # the window — the LLM never sees "hey betty".
                heard = self.wake.strip(heard)
                if not in_window:
                    self._wake_window_start(client)
                if not heard:
                    # Wake phrase alone ("Hey Betty"): confirm we're listening
                    # and wait for the actual request.
                    await self._earcon(client)
                    await self._send(client, {"type": "done", **self._origin(client)})
                    return
            elif not in_window:
                # Not addressed to us: background noise / conversation.
                # Dropped BEFORE dedup so noise transcripts never pollute the
                # dedup history, and before barge-in so TV/conversation can't
                # cancel an in-flight turn.
                print(f"[wake] ignored (no wake phrase): {heard[:50]!r} "
                      f"(from {client.name})", flush=True)
                await self._send(client, {"type": "ignored", "text": heard,
                                          "reason": "no-wake",
                                          **self._origin(client)})
                await self._send(client, {"type": "done", **self._origin(client)})
                return
        if hands_free and self._is_earcon_echo(heard):
            print(f"[wake] dropped earcon echo: {heard[:50]!r} (from {client.name})",
                  flush=True)
            await self._send(client, {"type": "deduped", "text": heard,
                                      "reason": "echo"})
            await self._send(client, {"type": "done", **self._origin(client)})
            return
        # Self-echo BEFORE dedup: the mic can hear the assistant's own voice
        # (AEC isn't perfect; other devices' speakers leak too), and that
        # leaked transcript must never enter the dedup history — otherwise a
        # user utterance similar to what Betty just said gets dropped as a
        # "duplicate" of the assistant's own sentence (real-world 2026-12).
        if self._is_self_echo(heard, client=client, speech_start=speech_start):
            print(f"[echo] dropped self-echo: {heard[:50]!r} (from {client.name})",
                  flush=True)
            await self._send(client, {"type": "deduped", "text": heard,
                                      "reason": "echo"})
            await self._send(client, {"type": "done", **self._origin(client)})
            return
        if self._is_duplicate(heard):
            # Another device already asked this (multi-mic echo).
            print(f"[dedup] dropped near-duplicate: {heard[:50]!r} "
                  f"(from {client.name})", flush=True)
            await self._send(client, {"type": "deduped", "text": heard,
                                      "reason": "duplicate"})
            await self._send(client, {"type": "done", **self._origin(client)})
            return
        self._trigger_barge_in(client, heard)
        await self.submit(Job("text", client, text=heard, hands_free=hands_free))

    def _trigger_barge_in(self, client: Client, heard: str):
        """Cancel the in-flight turn if a genuine new utterance arrives mid-turn.

        Barge-in: someone is talking (or typing) over the assistant. Cancel the
        in-flight turn so the new question gets answered promptly instead of
        waiting for the current reply to finish. The new job queues behind the
        worker's (fast) cancel cleanup. Callers must have already filtered
        duplicates / self-echo, so this only fires on a real interruption.
        """
        if self.in_turn:
            self._cancel.set()
            print(f"[barge-in] {client.name} interrupted the in-flight turn "
                  f"with: {heard[:50]!r}", flush=True)

    # --- turn queue ---------------------------------------------------------

    async def submit(self, job: Job):
        if self.queue.qsize() >= self.MAX_PENDING:
            await self._send(job.client, {"type": "busy"})
            await self._send(job.client, {"type": "done", **self._origin(job.client)})
            return
        await self.queue.put(job)

    async def run(self):
        """Single worker: drains the FIFO queue, so turns are serialized."""
        while True:
            job = await self.queue.get()
            self.in_turn = True
            self._turn_client = job.client
            try:
                if job.kind == "text":
                    await self._turn(job)
                elif job.kind == "cmd":
                    await self._cmd(job)
            finally:
                self.in_turn = False
                self._turn_client = None

    # --- one turn ------------------------------------------------------------

    async def _speak(self, client: Client, text: str, loop):
        """Synthesize text (in executor) and send the audio to the ORIGIN client
        only — one speaker at a time; other devices read the text."""
        audio = await loop.run_in_executor(None, lambda: self.synth.synthesize(text))
        await self._send(client, {"type": "audio", "data": _b64(audio),
                                  "sample_rate": SAMPLE_RATE})

    def _maybe_reload_system(self):
        """Pick up edits to system_prompt.txt between turns (mtime check only),
        and refresh the injected 'Today is …' date when the calendar day rolls over."""
        try:
            st = os.stat(chat.SYSTEM_PROMPT_FILE)
        except OSError:
            return
        day_rolled = date.today() != self._sys_date
        if st.st_mtime_ns != self._sys_mtime_ns or day_rolled:
            new = open(chat.SYSTEM_PROMPT_FILE).read().strip()
            if new:  # never clobber a good prompt with a half-written file
                self._sys_mtime_ns = st.st_mtime_ns
                self.system = chat.build_system(new)
                self._sys_date = date.today()
                self.messages[0]["content"] = self.system
                print("[server] system prompt reloaded" +
                      (" (date rollover)" if day_rolled else ""), flush=True)

    async def _turn(self, job: Job):
        client = job.client
        loop = asyncio.get_running_loop()
        origin = self._origin(client)
        self._cancel.clear()  # fresh turn: a previous barge-in must not abort this one
        self._spoken = []   # reset the echo-guard reference for this turn
        self._maybe_reload_system()
        hist_mark = len(self.messages)  # truncate point if the turn errors mid-way
        self.messages.append({"role": "user", "content": job.text})
        await self._broadcast({"type": "user", "text": job.text, **origin})

        def send_sync(payload):
            # Called from the worker thread running the turn below.
            asyncio.run_coroutine_threadsafe(self._broadcast(payload), loop).result()

        def on_token(tok):
            send_sync({"type": "text", "text": tok, **origin})

        # TTS granularity is self.tts_mode (see __init__): "sentence" feeds
        # each sentence to the queue as the LLM completes it; "stream" does the
        # same, but the worker runs one Breeze WS session for the whole turn.
        # Either way one worker thread keeps the audio chunks ordered, and
        # `done` waits for the queue to drain so clients see the turn end only
        # after all its audio.
        tts_q: "queue.Queue[str | None]" = queue.Queue()
        parts_done = threading.Event()  # stream mode: LLM finished feeding

        def on_sentence(s):
            tts_q.put(s)

        def tts_worker():
            while True:
                text = tts_q.get()
                if text is None:
                    tts_q.task_done()
                    break
                if self._cancel.is_set():
                    tts_q.task_done()
                    continue          # dropped: barge-in / stop
                audio = self.synth.synthesize(text)
                if self._cancel.is_set():
                    tts_q.task_done()
                    continue          # synthesized, but don't send after a cancel
                asyncio.run_coroutine_threadsafe(
                    self._send(client, {"type": "audio", "data": _b64(audio),
                                        "sample_rate": SAMPLE_RATE}), loop).result()
                self._spoken.append(text)  # echo-guard ref: what actually went out
                tts_q.task_done()

        def tts_stream_worker():
            # --tts-mode stream: one Breeze WS session for the whole turn.
            # Sentences are fed as the LLM produces them (each 'flush' is one
            # piece); the session keeps the streaming voice conditioning across
            # pieces, so the turn is continuous like turn mode but with
            # streaming first-audio latency. Each piece is synthesized with no
            # inter-sentence pause, so a short silence is inserted between
            # pieces (client-agnostic: it's baked into the audio we send).
            if self.tts_backend != "breeze":
                tts_worker()  # stream is Breeze-only; fall back to HTTP sentence
                return
            pause = np.zeros(int(SAMPLE_RATE * self.tts_pause_ms / 1000),
                             dtype=np.float32)
            sess = BreezeWSSession(self.synth, seed=42)
            try:
                sess.open()
            except Exception as e:
                print(f"[server] breeze WS session open failed ({e}); "
                      f"falling back to sentence TTS", flush=True)
                try:
                    sess.close()
                except Exception:
                    pass
                tts_worker()
                return
            piece = 0
            ended = False
            ended_at = 0.0
            # Wall-clock cap waiting for the session's "done" message: if
            # breeze-server wedges (it has a history of WS trouble), this loop
            # would otherwise spin forever, tts_thread.join would never return,
            # and the single FIFO worker would deadlock every client.
            done_timeout = 120.0
            try:
                while True:
                    if self._cancel.is_set():
                        break
                    if not ended:
                        while not tts_q.empty():
                            try:
                                text = tts_q.get_nowait()
                            except queue.Empty:
                                break
                            if text is None:
                                continue
                            sess.feed(text)
                        if parts_done.is_set():
                            sess.end()
                            ended = True
                            ended_at = time.monotonic()
                    elif time.monotonic() - ended_at > done_timeout:
                        print(f"[server] breeze WS session never finished "
                              f"({done_timeout:.0f}s after end); closing", flush=True)
                        break
                    try:
                        msg = sess.recv(timeout=0.1)
                    except TimeoutError:
                        continue
                    except Exception:
                        break  # connection dropped / server error
                    if isinstance(msg, bytes):
                        pcm = (np.frombuffer(msg, dtype="<i2").astype(np.float32)
                               / 32768.0)
                        asyncio.run_coroutine_threadsafe(
                            self._send(client, {"type": "audio", "data": _b64(pcm),
                                                "sample_rate": SAMPLE_RATE}),
                            loop).result()
                    else:
                        m = json.loads(msg)
                        if m.get("type") == "speaking":
                            piece += 1
                            if piece > 1:  # pause between pieces, not before first
                                asyncio.run_coroutine_threadsafe(
                                    self._send(client, {"type": "audio",
                                                        "data": _b64(pause),
                                                        "sample_rate": SAMPLE_RATE}),
                                    loop).result()
                        elif m.get("type") == "done":
                            break
                        elif m.get("type") == "error":
                            print(f"[server] breeze WS error: "
                                  f"{m.get('message')}", flush=True)
                            break
            finally:
                sess.close()

        if self.tts_mode == "stream":
            tts_thread = threading.Thread(target=tts_stream_worker, daemon=True)
        else:
            tts_thread = threading.Thread(target=tts_worker, daemon=True)
        tts_thread.start()

        def on_tool(spoke=False, phrase=chat.TOOL_PHRASE):
            if self._cancel.is_set():
                return
            if spoke:
                return  # model narrated its own steps this round; no canned bridge
            self._spoken.append(phrase)
            audio = self.synth.synthesize(phrase)  # blocking, in worker thread
            asyncio.run_coroutine_threadsafe(
                self._send(client, {"type": "audio", "data": _b64(audio),
                                    "sample_rate": SAMPLE_RATE}), loop).result()
            send_sync({"type": "text", "text": phrase + " ", **origin})

        try:
            reply = await loop.run_in_executor(
                None, lambda: chat.run_turn(self.messages, on_sentence=on_sentence,
                                            on_tool=on_tool, on_token=on_token,
                                            cancel=self._cancel.is_set))
        except Exception as e:
            # Truncate everything this turn added — the user message AND any
            # assistant/tool rows a failed run_turn left behind. A bare pop()
            # could leave orphaned tool_calls (or tool rows without a parent)
            # in the shared history.
            del self.messages[hist_mark:]
            parts_done.set()  # stream mode: unblock the worker even on error
            tts_q.put(None)
            await loop.run_in_executor(None, tts_thread.join)
            print(f"[turn] {client.name}: {e}", flush=True)
            await self._send(client, {"type": "error", "error": str(e)})
            await self._send(client, {"type": "done", **origin})
            return
        parts_done.set()  # stream mode: no more sentences will arrive
        tts_q.put(None)
        await loop.run_in_executor(None, tts_thread.join)  # drain: audio before `done`
        if self._cancel.is_set():
            # Barge-in / stop: the turn was cancelled. Keep the partial reply
            # (what was actually generated/said) in history so the conversation
            # stays coherent, tell the origin to flush, and end the turn.
            partial = (reply or "").strip()
            if partial:
                self.messages.append({"role": "assistant", "content": partial})
                self._spoken.append(partial)
            await self._send(client, {"type": "interrupted", **origin})
            await self._send(client, {"type": "done", **origin})
            print(f"[turn] {client.name}: {job.text[:50]!r} -> INTERRUPTED "
                  f"({len(partial)} chars kept)", flush=True)
            if job.hands_free and self.wake is not None:
                self._wake_window_start(client)
            return
        self.messages.append({"role": "assistant", "content": reply or ""})
        self._spoken.append(reply or "")
        await self._send(client, {"type": "done", **origin})
        print(f"[turn] {client.name}: {job.text[:50]!r} -> {len(reply or '')} chars",
              flush=True)
        # Wake-initiated turns re-open the client's follow-up window when the
        # reply finishes, so the next utterance continues the conversation
        # without another "Hey Betty" (per-client: other devices still need it).
        # A FRESH window (not a renew): the hard cap is measured from the
        # window's start, so renewing would let a long turn (news lookup +
        # read-out > 60 s) cap the renewal into the past and strand the user.
        # NOTE: completion here means audio fully SENT. For long replies the
        # client's playback_done re-arms the window at real playback end.
        if job.hands_free and self.wake is not None:
            self._wake_window_start(client)

    async def _cmd(self, job: Job):
        client = job.client
        loop = asyncio.get_running_loop()
        cmd, args = job.cmd, job.args
        if cmd == "/reset":
            self.messages = [{"role": "system", "content": self.system}]
            self.recent.clear()
            await self._send(client, {"type": "cmd_reply", "text": "(history cleared)"})
        elif cmd == "/prompt":
            await self._send(client, {"type": "cmd_reply", "text": self.system})
        elif cmd == "/voices":
            if args and self.synth.accepts_voice(args):
                self.synth.set_voice(args)
                await self._speak(client, f"Voice set to {args}. How do I sound now?", loop)
                await self._send(client, {"type": "cmd_reply", "text": f"voice: {args}"})
            else:
                lines = ["Available voices (current marked with *):"]
                lines += [f"  {'*' if v == self.synth.voice else ' '} {v}"
                          for v in self.synth.voices]
                await self._send(client, {"type": "cmd_reply", "text": "\n".join(lines)})
        else:
            await self._send(client, {"type": "cmd_reply", "text": f"(unknown command: {cmd})"})
        # End every command turn with `done`, like text/audio turns, so clients can
        # drain uniformly regardless of turn type.
        await self._send(client, {"type": "done", **self._origin(client)})


async def handle_client(ws, brain: Brain, client: Client):
    loop = asyncio.get_running_loop()
    gate: vad.VadGate | None = None   # lazy: only streaming clients pay for it
    print(f"[client] connected: {client.name} ({client.id})", flush=True)
    brain.add_client(client)

    # Welcome + late-join sync first, THEN announce to the others (the new
    # client doesn't need its own "joined" event, and history should land
    # before any peer chatter).
    await brain._send(client, {"type": "welcome", "client_id": client.id,
                               "name": client.name})
    tail = [m for m in brain.messages if m["role"] != "system"][-brain.HISTORY_TAIL:]
    await brain._send(client, {"type": "history", "messages": tail,
                               "in_turn": brain.in_turn or not brain.queue.empty()})
    await brain._broadcast({"type": "peer", "client_id": client.id,
                            "name": client.name, "event": "joined"},
                           exclude=client)

    try:
        async for raw in ws:
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue
            try:
                t = msg.get("type")
                if t == "text":
                    user = (msg.get("text") or "").strip()
                    if user:
                        brain._trigger_barge_in(client, user)
                        await brain.submit(Job("text", client, text=user))
                elif t in ("audio", "chunk"):
                    audio = np.frombuffer(base64.b64decode(msg["data"]), np.float32)
                    sr = int(msg.get("sample_rate", 16000))
                    if sr != 16000:
                        audio = _resample_to_16k(audio, sr)
                        print(f"[client] resampled {sr}Hz -> 16000Hz ({len(audio)} samples)",
                              flush=True)
                    if t == "audio":
                        await brain.handle_utterance(client, audio, loop)
                    else:
                        # Hands-free: per-connection VAD gate yields whole
                        # utterances, then wake-word gating ("hey betty" /
                        # follow-up window). feed() runs in the executor so
                        # Silero inference doesn't block the event loop (the
                        # async-for processes one message at a time, so the
                        # gate is never fed concurrently).
                        if gate is None:
                            gate = vad.VadGate()
                        utterances = await loop.run_in_executor(None, gate.feed, audio)
                        for utt in utterances:
                            # last_onset = when this utterance's speech began;
                            # the wake window is checked against it, not the
                            # post-STT clock (long utterances straddle expiry).
                            await brain.handle_utterance(client, utt, loop,
                                                         hands_free=True,
                                                         speech_start=gate.last_onset)
                elif t == "cmd":
                    await brain.submit(Job("cmd", client, cmd=msg.get("cmd", ""),
                                           args=(msg.get("args") or "").strip()))
                elif t == "stop":
                    # Barge-in / stop: cancel the in-flight turn (LLM stream +
                    # queued TTS) and flush this client's audio buffer.
                    await brain.interrupt(client)
                elif t in ("playback_start", "playback_done"):
                    # Client-reported playback state: anchors the wake gate's
                    # follow-up window to when audio actually stops sounding.
                    brain.on_playback(client, t == "playback_start")
            except websockets.ConnectionClosed:
                raise
            except Exception as e:
                # A malformed/hostile frame (missing "data", bad sample_rate,
                # non-object JSON, ...) shouldn't kill the connection: report
                # it and keep serving this client.
                print(f"[client] bad message from {client.name}: {e!r}", flush=True)
                await brain._send(client, {"type": "error",
                                           "error": f"bad message: {e}"})
    except websockets.ConnectionClosed:
        pass
    finally:
        brain.remove_client(client)
        brain._wake_window_close(client)
        await brain._broadcast({"type": "peer", "client_id": client.id,
                                "name": client.name, "event": "left"})
        print(f"[client] disconnected: {client.name}", flush=True)


def _resolve_token(cli_token: str | None) -> str | None:
    """--token > VOICE_TOKEN env > None (auth off).

    Auth is opt-in: this is a single-household, LAN-only, behind-a-firewall
    setup, so a shared token is friction, not security. Set --token (or
    VOICE_TOKEN) if you ever expose the port beyond the LAN.
    """
    return cli_token or os.environ.get("VOICE_TOKEN") or None


def main():
    global TOKEN
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--voice", default="mika",
                        help="Kokoro voice name, or with --tts-backend breeze: "
                             "a registered voice id or free-form voice description")
    parser.add_argument("--tts-device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--tts-backend", default="breeze", choices=["kokoro", "breeze"],
                        help="Kokoro in-process, or Breeze TTS 2 via breeze-server")
    parser.add_argument("--breeze-url", default=BREEZE_URL,
                        help="breeze-server base URL (with --tts-backend breeze)")
    parser.add_argument("--tts-mode", default="stream", choices=["sentence", "stream"],
                        help="TTS granularity: 'stream' (default) = Breeze WS session, "
                             "one connection per turn (streaming latency + consistent "
                             "prosody); 'sentence' = one call per sentence (lowest "
                             "latency, prosody may drift between sentences). stream "
                             "falls back to sentence synthesis with the kokoro backend.")
    parser.add_argument("--tts-pause-ms", type=int, default=300,
                        help="silence inserted between TTS pieces in 'stream' mode "
                             "(the WS session generates each piece with no pause)")
    parser.add_argument("--model", default="qwen4-35b-a3b-gguf-call")
    parser.add_argument("--wake-name", default="betty",
                        help="wake phrase name for hands-free mode "
                             "(\"hey <name>\" opens the conversation)")
    parser.add_argument("--wake-aliases", default="",
                        help="comma-separated extra wake names / known STT "
                             "mis-transcriptions of the name (e.g. 'baddie'); "
                             "each is matched and stripped like the name")
    parser.add_argument("--followup-seconds", type=float, default=10.0,
                        help="after a wake / wake-initiated reply, utterances "
                             "from the same client reach the LLM without the "
                             "wake phrase for this long (re-armed per utterance, "
                             "hard-capped at 60 s)")
    parser.add_argument("--no-wake", action="store_true",
                        help="disable wake-word gating: every hands-free "
                             "utterance reaches the LLM (old always-on behavior)")
    parser.add_argument("--no-tls", action="store_true",
                        help="serve plain ws://http instead of wss://https "
                             "(mic then only works from localhost)")
    parser.add_argument("--token", default=None,
                        help="enable shared-token auth (or VOICE_TOKEN env); "
                             "off by default — LAN-only use needs no token")
    args = parser.parse_args()

    TOKEN = _resolve_token(args.token)
    brain = Brain(voice=args.voice, tts_device=args.tts_device, model=args.model,
                  tts_backend=args.tts_backend, breeze_url=args.breeze_url,
                  tts_mode=args.tts_mode, tts_pause_ms=args.tts_pause_ms,
                  wake_name=args.wake_name, followup_seconds=args.followup_seconds,
                  wake_enabled=not args.no_wake,
                  wake_aliases=[a.strip() for a in args.wake_aliases.split(",")
                                if a.strip()])

    async def handler(ws):
        # Identity from the handshake query: ?name=phone (id is random per conn).
        qs = parse_qs(urlparse(ws.request.path if hasattr(ws, "request") else "/").query)
        # Sanitize: the name is shown on every client (and was once rendered
        # via innerHTML); keep it to a safe charset regardless of the web fix.
        name = re.sub(r"[^A-Za-z0-9 _-]", "", (qs.get("name") or ["client"])[0])[:32] or "client"
        client = Client(id=secrets.token_hex(4), name=name, ws=ws)
        await handle_client(ws, brain, client)

    ssl_ctx = None
    if not args.no_tls:
        cert, key = _ensure_cert()
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ssl_ctx.load_cert_chain(cert, key)
    scheme, pagescheme = ("wss", "https") if ssl_ctx else ("ws", "http")

    async def amain():
        worker = asyncio.create_task(brain.run())  # FIFO turn worker
        async with websockets.serve(handler, args.host, args.port,
                                   max_size=16 * 2**20,  # long TTS replies can be several MB
                                   process_request=process_request,
                                   ssl=ssl_ctx):
            print(f"[server] assistant on {scheme}://{args.host}:{args.port} "
                  f"(model {args.model}, tts {args.tts_backend}/{brain.tts_mode}, "
                  f"voice {args.voice}) — waiting for clients",
                  flush=True)
            if brain.wake is not None:
                print(f"[server] wake word: \"hey {args.wake_name}\" "
                      f"(follow-up window {brain.followup_seconds:.0f}s, per-client)",
                      flush=True)
            else:
                print("[server] wake word: OFF (--no-wake; all hands-free "
                      "utterances reach the LLM)", flush=True)
            print(f"[server] web client:  {pagescheme}://{_lan_ip()}:{args.port}/ "
                  f"(open on a phone/laptop on the LAN; accept the self-signed cert once)",
                  flush=True)
            if TOKEN:
                print(f"[server] auth ON: clients must pass ?token={TOKEN}",
                      flush=True)
            else:
                print("[server] auth off (default; --token to enable)", flush=True)
            await worker

    asyncio.run(amain())


if __name__ == "__main__":
    main()