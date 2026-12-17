#!/usr/bin/env python3
"""TTS backends: Kokoro (in-process) and Breeze TTS 2 (via breeze-server).

Kokoro: sentence queue, background synthesis, playback via sounddevice.
Breeze: thin HTTP clients for a separate breeze-server process (see below).
"""
import json
import os
import queue
import re
import threading
import time
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached; no HF round-trips

import numpy as np
import requests
import sounddevice as sd

warnings.filterwarnings("ignore")  # kokoro/torch deprecation noise

SAMPLE_RATE = 24000
REPO_ID = "hexgrad/Kokoro-82M"

# American English voices (lang_code='a'); others exist per language (bf/bm British, jf/jm Japanese, ...)
VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam",
    "am_michael", "am_onyx", "am_puck", "am_santa",
]


MIN_FREE_VRAM = 2 * 1024**3  # Kokoro-82M is tiny (~0.5GB); 2GB free is plenty of headroom
# (voice llama-server leaves ~2.6GB free on the 5070 Ti; 4GB never fit alongside it)


_EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF\u2B00-\u2BFF\uFE0F]"
)


def speakable(text: str) -> str:
    """Strip markdown/emoji so Kokoro doesn't read formatting aloud.

    Backstop for models that ignore the 'no markdown' prompt rule (qwen4
    especially). Keeps the words, drops the markup.
    """
    text = re.sub(r"```.*?```", " ", text, flags=re.S)   # code blocks
    text = re.sub(r"`([^`]*)`", r"\1", text)              # inline code
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)    # headings
    text = re.sub(r"^\s*[-*•]\s+", "", text, flags=re.M)  # bullets
    text = re.sub(r"^\s*(\d+)[.)]\s+", r"\1, ", text, flags=re.M)  # numbered lists
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)         # links -> anchor text
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)          # bold
    text = re.sub(r"\*(.+?)\*", r"\1", text)              # italic
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"(?<!\w)_(.+?)_(?!\w)", r"\1", text)   # italic underscores
    text = _EMOJI.sub("", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


# Breeze TTS vocal-event tags (docs.breezeblue.ai/guides/audio-tags). The model may
# emit these per the system prompt; Breeze vocalizes them, Kokoro can't — so the
# Kokoro paths strip them (words kept, cue dropped) instead of reading them aloud.
_AUDIO_TAG_RE = re.compile(
    r"\((?:laughs|chuckles|sighs|gasps|snorts|yawns|whispers|pause|clears throat)\)"
)


def strip_audio_tags(text: str) -> str:
    """Drop Breeze vocal-event tags so Kokoro doesn't read them aloud."""
    text = _AUDIO_TAG_RE.sub(" ", text)
    return re.sub(r"[ \t]+", " ", text).strip()


# Tags Breeze vocalizes well — the curated list the system prompt offers the
# model, minus (pause). Anything tag-shaped that isn't here is stripped before
# it reaches Breeze, where unknown tags render as garbled blips (measured:
# invented (hoarse)/(cheerful) -> 0.6 s voiced nonsense). (pause) is dropped
# on purpose too: Breeze vocalizes it as a short voiced "ah" instead of a
# pause, so removing it from the text is what makes it true silence.
BREEZE_TAG_ALLOWLIST = frozenset({
    "(laughs)", "(chuckles)", "(sighs)", "(gasps)",
    "(snorts)", "(yawns)", "(whispers)", "(clears throat)",
})

# 1-3 lowercase words in parens = tag-shaped. The system prompt makes audio
# tags the only expected parenthetical content, so anything else of this shape
# is an invented tag. Capitalized, punctuated, or longer parentheticals pass
# through untouched (Breeze just speaks the words).
_TAG_LIKE_RE = re.compile(r"\([a-z]+(?: [a-z]+){0,2}\)")


def sanitize_breeze_tags(text: str) -> str:
    """Drop tag-shaped parentheticals Breeze doesn't render well.

    Keeps BREEZE_TAG_ALLOWLIST; strips invented tags ((hoarse), (cheerful),
    ...) and (pause). May return '' for tag-only text — callers must treat
    empty as 'nothing to say'.
    """
    text = _TAG_LIKE_RE.sub(
        lambda m: m.group(0) if m.group(0) in BREEZE_TAG_ALLOWLIST else "",
        text)
    return re.sub(r"[ \t]+", " ", text).strip()


def pick_device(prefer: str = "auto") -> str:
    """auto: use CUDA if torch sees the GPU with enough free VRAM, else CPU."""
    if prefer != "auto":
        return prefer
    try:
        import torch

        if torch.cuda.is_available():
            free, _ = torch.cuda.mem_get_info()
            if free >= MIN_FREE_VRAM:
                return "cuda"
            print(f"[tts] GPU busy ({free / 1024**3:.1f}GB free < {MIN_FREE_VRAM / 1024**3:.0f}GB), using CPU")
    except Exception:
        pass
    return "cpu"


class Speaker:
    def __init__(self, voice="af_heart", lang="a", device="auto"):
        self._voice = voice
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._thread = None
        self._pipe = None
        self._lang = lang
        self._device = device

    def start(self):
        from kokoro import KPipeline  # lazy: import is slow

        self._device = pick_device(self._device)
        print(f"[tts] loading Kokoro on {self._device} (voice: {self._voice})...", flush=True)
        self._pipe = KPipeline(repo_id=REPO_ID, lang_code=self._lang, device=self._device)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            text = self._q.get()
            if text is None:
                self._q.task_done()  # let join() in stop() complete
                break
            try:
                gen = self._pipe(text, voice=self._voice)
                audio = np.concatenate([c for _, _, c in gen])
                sd.play(audio, SAMPLE_RATE)
                sd.wait()
            except Exception as e:
                print(f"[tts error] {e}", flush=True)
            self._q.task_done()

    def set_voice(self, voice: str):
        self._voice = voice

    @property
    def voice(self):
        return self._voice

    @property
    def voices(self):
        return list(VOICES)

    def accepts_voice(self, name: str) -> bool:
        return name in VOICES

    def say(self, text: str):
        self._q.put(strip_audio_tags(speakable(text)))

    def wait(self):
        self._q.join()

    def stop(self):
        self._q.put(None)
        self._q.join()
        if self._thread:
            self._thread.join()


class Synthesizer:
    """Kokoro synthesis only — no local playback.

    The networked server (server.py) uses this to produce audio it sends to
    clients over the wire, instead of Speaker (which synthesizes AND plays
    locally on the server's own speakers). Reuses Speaker's device picking +
    pipeline load. synthesize() is blocking (it runs the Kokoro pipeline), so
    callers run it in a thread/executor.
    """

    def __init__(self, voice="af_heart", lang="a", device="auto"):
        from kokoro import KPipeline  # lazy: import is slow

        self._voice = voice
        self._lang = lang
        self._device = pick_device(device)
        print(f"[tts] loading Kokoro on {self._device} (voice: {self._voice})...", flush=True)
        self._pipe = KPipeline(repo_id=REPO_ID, lang_code=lang, device=self._device)

    @property
    def voice(self):
        return self._voice

    def set_voice(self, voice: str):
        self._voice = voice

    @property
    def voices(self):
        return list(VOICES)

    def accepts_voice(self, name: str) -> bool:
        return name in VOICES

    def synthesize(self, text: str) -> np.ndarray:
        """text -> float32 mono at SAMPLE_RATE (no playback)."""
        gen = self._pipe(strip_audio_tags(speakable(text)), voice=self._voice)
        return np.concatenate([c for _, _, c in gen])


# --- Breeze TTS 2 (via breeze-server) ---------------------------------------
#
# Breeze TTS 2 (BreezeBlue/Breeze-TTS-2, 3B params, English + Chinese) runs as
# a separate process: Breeze-TTS-2.cpp's breeze-server on a Vulkan backend,
# loading GGUF quants from HoppouAI/Breeze-TTS-2.cpp. These are NOT llama.cpp
# models — they need the Breeze-TTS-2.cpp runtime. Start the server with
# voice-assistant/run-breeze-server.sh; the classes below are thin HTTP
# clients for its API (docs: ~/models/breeze-tts-2/bin/docs).

BREEZE_URL = "http://127.0.0.1:8137"
BREEZE_DIR = os.path.expanduser("~/models/breeze-tts-2")
BREEZE_REF_WAV = os.path.join(BREEZE_DIR, "ref_voice.wav")
# Transcript of the bundled 5.36 s reference clip (required to register a clone).
BREEZE_REF_TEXT = ("The harbour lights came on one by one as the evening "
                   "tide began to turn.")
BREEZE_DEFAULT_VOICE = "default"
BREEZE_DEFAULT_INSTRUCTION = "Speak clearly and naturally."


class BreezeSynthesizer:
    """Breeze TTS 2 via breeze-server's HTTP API — synthesis only, no playback.

    Drop-in replacement for Synthesizer (Kokoro) in server.py: same `voice`
    property, `set_voice()`, and `synthesize() -> float32 mono @ SAMPLE_RATE`.
    The model itself (~4.3GB VRAM at q8_0) lives in the breeze-server process;
    this is a streaming HTTP client for it.

    A voice is either a registered voice id on the server (a clone —
    `GET /v1/voices` lists saved + cached ones) or any free-form string, which
    the server treats as a voice description (voice design). On first use the
    bundled reference clip is registered as a saved voice named "default", so
    the assistant gets a stable identity without re-encoding the clip on every
    start (once registered, the server persists it to its voices dir).
    """

    def __init__(self, voice=None, url=BREEZE_URL, device="auto"):
        # `device` is accepted for interface parity with Synthesizer; the
        # GPU/CPU choice belongs to breeze-server (--cpu / --te-cpu flags).
        self.url = url.rstrip("/")
        self._session = requests.Session()
        self._voice = None
        self._known: set[str] = set()
        self._check_health()
        self._register_default_voice()
        self.set_voice(voice or BREEZE_DEFAULT_VOICE)

    # -- server contact -------------------------------------------------------

    def _check_health(self):
        try:
            r = self._session.get(f"{self.url}/health", timeout=5)
            r.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(
                f"breeze-server not reachable at {self.url} ({e}). "
                "Start it first — see voice-assistant/run-breeze-server.sh"
            ) from e

    def _register_default_voice(self):
        """Register the bundled reference clip as saved voice 'default', once."""
        if not os.path.exists(BREEZE_REF_WAV):
            return
        try:
            r = self._session.get(f"{self.url}/v1/voices/{BREEZE_DEFAULT_VOICE}",
                                  timeout=5)
            if r.status_code == 200:
                self._known.add(BREEZE_DEFAULT_VOICE)
                return
            with open(BREEZE_REF_WAV, "rb") as f:
                r = self._session.post(
                    f"{self.url}/v1/voices",
                    files={"ref_audio": ("ref_voice.wav", f, "audio/wav")},
                    data={"name": BREEZE_DEFAULT_VOICE, "ref_text": BREEZE_REF_TEXT},
                    timeout=120,
                )
            r.raise_for_status()
            self._known.add(BREEZE_DEFAULT_VOICE)
            print(f"[breeze] registered reference clip as voice "
                  f"'{BREEZE_DEFAULT_VOICE}'", flush=True)
        except requests.RequestException as e:
            print(f"[breeze] could not register default voice ({e}); "
                  "voice design will be used instead", flush=True)

    # -- voice handling ---------------------------------------------------------

    @property
    def voice(self):
        return self._voice

    @property
    def voices(self):
        """Voice ids registered on the server (saved + cached)."""
        try:
            r = self._session.get(f"{self.url}/v1/voices", timeout=5)
            r.raise_for_status()
            self._known = {v["id"] for v in r.json()}
        except requests.RequestException:
            pass
        return sorted(self._known)

    def accepts_voice(self, name: str) -> bool:
        # Any non-empty string is valid: a registered id or a free-form voice
        # description (the server designs a voice from it).
        return bool(name and name.strip())

    def set_voice(self, voice: str):
        self._voice = (voice or "").strip() or BREEZE_DEFAULT_VOICE
        if self._voice not in self._known:
            # Refresh the server's voice list so a clone registered after this
            # process started (e.g. 'mika') is used as voice_id, not treated
            # as a free-form voice description. No-op for descriptions.
            self.voices

    # -- synthesis ----------------------------------------------------------------

    def synthesize(self, text: str) -> np.ndarray:
        """text -> float32 mono at SAMPLE_RATE (no playback), same contract as
        Synthesizer.synthesize. Blocks until the whole response has streamed."""
        text = sanitize_breeze_tags(speakable(text))
        if not text:
            return np.zeros(0, dtype=np.float32)
        body = {"text": text, "cfg_scale": "1.0", "seed": "42"}
        if self._voice in self._known:
            body["voice_id"] = self._voice
        else:
            body["instruction"] = self._voice
        chunks: list[bytes] = []
        for attempt in range(4):
            try:
                r = self._session.post(f"{self.url}/v1/audio/speech",
                                       data=body, stream=True,
                                       timeout=(5, 300))
                if r.status_code == 409:  # all generation slots busy — back off
                    r.close()
                    time.sleep(0.5 * (2 ** attempt))
                    continue
                if r.status_code == 404 and "voice_id" in body:
                    # voice vanished (server restarted?): fall back to design
                    r.close()
                    self._known.discard(self._voice)
                    body.pop("voice_id")
                    body["instruction"] = self._voice
                    continue
                r.raise_for_status()
                chunks = [c for c in r.iter_content(65536) if c]
                break
            except requests.exceptions.ChunkedEncodingError as e:
                # streamed response cut mid-body == truncated audio == error
                raise RuntimeError(f"breeze-server stream truncated: {e}") from e
        else:
            raise RuntimeError("breeze-server busy after 4 attempts (409)")
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        pcm = np.frombuffer(b"".join(chunks), dtype="<i2")
        return pcm.astype(np.float32) / 32768.0

    def start_body(self, seed="42"):
        """Body for a WebSocket 'start' message: voice_id for a registered
        voice, instruction for a free-form description. Mirrors what
        synthesize() sends over HTTP, so both TTS paths get the same voice."""
        body = {"seed": str(seed)}
        if self._voice in self._known:
            body["voice_id"] = self._voice
        else:
            body["instruction"] = self._voice
        return body


class BreezeWSSession:
    """Breeze TTS 2 via the WebSocket session API — one connection per turn.

    A single session keeps the streaming voice conditioning across every piece
    of a turn, so sentences spoken as separate pieces still sound like one
    continuous utterance. The HTTP /v1/audio/speech path re-conditions per
    call, which is what made per-sentence audio drift (hence the default
    --tts-mode stream).

    Lifecycle (protocol: ~/models/breeze-tts-2/bin/docs/websocket.md):
        open()    connect, wait 'ready', send 'start', wait 'started'
        feed(t)   send 'flush' for one client-split sentence -> its own piece
        end()     send 'end'; server speaks the rest, then replies 'done'
        recv()    next message: a json dict, or bytes of s16le mono PCM
        close()   drop the socket (also cancels any in-flight generation)

    The caller drives recv() in a loop. 'speaking' marks a piece boundary
    (insert your own inter-piece pause there if you want one); binary frames
    are that piece's audio at self.sample_rate. Pass recv(timeout=...) to
    interleave feeding with reading from a single thread. Raises
    TimeoutError on a recv timeout and websockets' ConnectionClosed when the
    server hangs up.
    """

    def __init__(self, synth, seed=42):
        # `synth` is a BreezeSynthesizer; we reuse its health check, voice
        # registration, and voice_id-vs-instruction resolution so the WS and
        # HTTP paths stay on the same voice without a second health probe.
        self._synth = synth
        self._seed = seed
        self._ws = None
        self.sample_rate = SAMPLE_RATE

    @property
    def voice(self):
        return self._synth.voice

    def _ws_url(self):
        # WS port is reported by /health (defaults to the HTTP port + 1).
        url = self._synth.url
        ws_port = None
        try:
            ws_port = requests.get(f"{url}/health", timeout=5).json().get("ws_port")
        except requests.RequestException:
            pass
        from urllib.parse import urlparse
        p = urlparse(url)
        if not ws_port:
            ws_port = (p.port or 80) + 1
        scheme = "wss" if p.scheme == "https" else "ws"
        return f"{scheme}://{p.hostname}:{ws_port}"

    def open(self):
        """Connect + start the session. Raises on any unexpected message."""
        from websockets.sync.client import connect
        self._ws = connect(self._ws_url(), max_size=None)
        ready = json.loads(self._ws.recv(timeout=10))
        if ready.get("type") != "ready":
            raise RuntimeError(f"breeze WS: expected 'ready', got {ready}")
        self.sample_rate = ready.get("sample_rate") or SAMPLE_RATE
        self._ws.send(json.dumps({"type": "start", **self._synth.start_body(self._seed)}))
        started = json.loads(self._ws.recv(timeout=10))
        if started.get("type") != "started":
            raise RuntimeError(f"breeze WS: 'start' rejected: {started}")
        return self

    def feed(self, text):
        """Queue one client-split sentence; 'flush' speaks it as its own piece.
        Tag-only pieces (e.g. a lone (pause) line) sanitize to '' and are
        skipped — that is what makes (pause) true silence."""
        text = sanitize_breeze_tags(speakable(text))
        if text:
            self._ws.send(json.dumps({"type": "flush", "text": text}))

    def end(self):
        """Last text: the server speaks whatever is left, then replies 'done'."""
        self._ws.send(json.dumps({"type": "end", "text": ""}))

    def recv(self, timeout=None):
        return self._ws.recv(timeout=timeout)

    def close(self):
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
            self._ws = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()


class BreezeSpeaker:
    """Breeze TTS 2 + local playback for the REPL — same duck-typed interface
    as Speaker (start/say/wait/stop/set_voice + .voice), so chat.py can switch
    backends with --tts-backend. Synthesis happens in breeze-server; this only
    queues, plays, and waits."""

    def __init__(self, voice=None, url=BREEZE_URL, device="auto"):
        self.synth = BreezeSynthesizer(voice=voice, url=url, device=device)
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._thread = None

    @property
    def voice(self):
        return self.synth.voice

    @property
    def _voice(self):  # chat.py's /voices reads speaker._voice directly
        return self.synth.voice

    def start(self):
        print(f"[breeze] using {self.synth.url} (voice: {self.synth.voice})",
              flush=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            text = self._q.get()
            if text is None:
                self._q.task_done()  # let join() in stop() complete
                break
            try:
                audio = self.synth.synthesize(text)
                if audio.size:
                    sd.play(audio, SAMPLE_RATE)
                    sd.wait()
            except Exception as e:
                print(f"[breeze error] {e}", flush=True)
            self._q.task_done()

    def set_voice(self, voice: str):
        self.synth.set_voice(voice)

    @property
    def voices(self):
        return self.synth.voices

    def accepts_voice(self, name: str) -> bool:
        return self.synth.accepts_voice(name)

    def say(self, text: str):
        self._q.put(speakable(text))

    def wait(self):
        self._q.join()

    def stop(self):
        self._q.put(None)
        self._q.join()
        if self._thread:
            self._thread.join()
