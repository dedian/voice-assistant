#!/usr/bin/env python3
"""Kokoro TTS speaker: sentence queue, background synthesis, playback via sounddevice."""
import os
import queue
import re
import threading
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached; no HF round-trips

import numpy as np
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

    def say(self, text: str):
        self._q.put(speakable(text))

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

    def synthesize(self, text: str) -> np.ndarray:
        """text -> float32 mono at SAMPLE_RATE (no playback)."""
        gen = self._pipe(speakable(text), voice=self._voice)
        return np.concatenate([c for _, _, c in gen])
