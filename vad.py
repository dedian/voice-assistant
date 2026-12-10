"""Hands-free voice activity detection: Silero VAD v6 + endpointing.

Phase 1 of the hands-free plan (TODO.md): continuous mic chunks stream from
the clients to the server; this module turns that stream into whole
utterances. One VadGate per client connection (the Silero model carries
per-stream state, so it can't be shared).

The state machine is deliberately simple (DESIGN.md: "endpointing is a few
lines of state, not a model"):

  * feed() 16 kHz mono float32 chunks of ANY size; they are split into
    512-sample (32 ms) windows, the Silero window size.
  * speech onset (prob >= threshold) starts an utterance; a short pre-roll
    of windows is kept so the onset consonant isn't clipped.
  * trailing silence of TRAILING_SILENCE_MS ends the utterance.
  * blips shorter than MIN_SPEECH_MS (coughs, "mm-hm") are dropped.
  * utterances longer than MAX_UTTERANCE_MS are force-ended.

feed() returns the list of completed utterances (16 kHz float32 arrays,
possibly empty) so the caller can hand them to STT.

Model: silero-vad (MIT, ~2 MB ONNX) via the package's OnnxWrapper
(onnxruntime, CPU, 1 thread).
"""
from collections import deque

import numpy as np
import torch
from silero_vad import load_silero_vad

SAMPLE_RATE = 16000
WINDOW = 512            # 32 ms at 16 kHz — Silero's expected chunk size
WINDOW_MS = 32.0

# Endpointing parameters (README "VAD landscape" — retune by ear on real mic).
THRESHOLD = 0.5           # speech probability to count as speech
TRAILING_SILENCE_MS = 700  # silence after speech that ends an utterance
MIN_SPEECH_MS = 250       # shorter "speech" is a blip (cough, backchannel)
MAX_UTTERANCE_MS = 15000  # force-end very long utterances
PRE_ROLL_MS = 200         # audio kept before onset (don't clip consonants)


class VadGate:
    """Per-connection streaming VAD + endpointing. Not thread-safe."""

    def __init__(self, threshold: float = THRESHOLD):
        self.model = load_silero_vad(onnx=True)
        self.threshold = threshold
        self._residual = np.zeros(0, np.float32)   # sub-window carry-over
        self._preroll = deque(maxlen=max(1, int(PRE_ROLL_MS / WINDOW_MS)))
        self._buf: list[np.ndarray] = []
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._utt_ms = 0.0

    # --- internals --------------------------------------------------------

    def _reset_utterance(self):
        self.model.reset_states()
        self._buf = []
        self._in_speech = False
        self._speech_ms = 0.0
        self._silence_ms = 0.0
        self._utt_ms = 0.0

    def _window(self, win: np.ndarray) -> float:
        """Speech probability for one 512-sample window."""
        x = torch.from_numpy(win.copy())[None, :]
        return float(self.model(x, SAMPLE_RATE).item())

    def _endpoint(self) -> np.ndarray | None:
        utterance = np.concatenate(self._buf)
        self._reset_utterance()
        return utterance

    # --- public -----------------------------------------------------------

    def feed(self, chunk: np.ndarray) -> list[np.ndarray]:
        """Feed a 16 kHz mono float32 chunk; return completed utterances."""
        chunk = np.asarray(chunk, dtype=np.float32)
        data = np.concatenate([self._residual, chunk]) if self._residual.size else chunk
        done: list[np.ndarray] = []
        n_win = len(data) // WINDOW
        for i in range(n_win):
            win = data[i * WINDOW:(i + 1) * WINDOW]
            prob = self._window(win)
            if prob >= self.threshold:
                if not self._in_speech:
                    self._in_speech = True
                    self._buf = list(self._preroll)   # keep onset consonants
                self._buf.append(win)
                self._speech_ms += WINDOW_MS
                self._utt_ms += WINDOW_MS
                self._silence_ms = 0.0
            elif self._in_speech:
                self._buf.append(win)
                self._utt_ms += WINDOW_MS
                self._silence_ms += WINDOW_MS
            else:
                self._preroll.append(win)
            # End-of-utterance checks run after every window (the max-utterance
            # cap must fire during continuous speech too, not just in pauses).
            if self._in_speech:
                if self._silence_ms >= TRAILING_SILENCE_MS:
                    if self._speech_ms >= MIN_SPEECH_MS:
                        done.append(self._endpoint())
                    else:
                        self._reset_utterance()   # blip: drop it
                elif self._utt_ms >= MAX_UTTERANCE_MS:
                    done.append(self._endpoint())
        self._residual = data[n_win * WINDOW:]
        return done

    def reset(self):
        """Drop any partial utterance (e.g. after barge-in / playback).

        Deliberately NOT wired into the barge-in / `stop` path: the gate
        self-cleans when an utterance is yielded (_endpoint -> _reset_utterance),
        and a voice-triggered barge-in always arrives on an already-yielded
        utterance, so there is no stale state to clear. Resetting on an explicit
        `stop` would instead TRUNCATE a user utterance in progress (dropping the
        pre-stop audio), which is worse than letting the full utterance through.
        Kept for manual / testing use.
        """
        self._residual = np.zeros(0, np.float32)
        self._preroll.clear()
        self._reset_utterance()