#!/usr/bin/env python3
"""Kokoro TTS speaker: sentence queue, background synthesis, playback via sounddevice."""
import os
import queue
import threading
import warnings

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached; no HF round-trips

import numpy as np
import sounddevice as sd

warnings.filterwarnings("ignore")  # kokoro/torch deprecation noise

SAMPLE_RATE = 24000
REPO_ID = "hexgrad/Kokoro-82M"


class Speaker:
    def __init__(self, voice="af_heart", lang="a", device="cpu"):
        self._voice = voice
        self._q: "queue.Queue[str | None]" = queue.Queue()
        self._thread = None
        self._pipe = None
        self._lang = lang
        self._device = device

    def start(self):
        from kokoro import KPipeline  # lazy: import is slow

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

    def say(self, text: str):
        self._q.put(text)

    def wait(self):
        self._q.join()

    def stop(self):
        self._q.put(None)
        self._q.join()
        if self._thread:
            self._thread.join()
