#!/usr/bin/env python3
"""Probe: does the REAL assistant LLM (qwen4-35b-a3b-gguf-call) emit text that the
production splitter turns into degenerate Breeze pieces (punct-only, tag-only,
paired-single-quote)? Then synthesize the offenders through Breeze the same way
server.py does (one WS session per piece) and STT the results.

Usage: .venv/bin/python experiments/breeze_llm_probe.py
"""
import json
import os
import re
import sys
import time
import urllib.request

import numpy as np

VA = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, VA)

from chat import build_system, SYSTEM_PROMPT_FILE, _SENT_END  # noqa: E402
from tts import speakable, strip_audio_tags  # noqa: E402

BASE = "http://localhost:8001/v1"
MODEL = "qwen4-35b-a3b-gguf-call"

TURNS = [
    "Tell me a short bedtime story about a cat.",
    "I'm feeling really down today. Can you cheer me up?",
    "What do you think, is it going to rain tomorrow?",
    "Make up a joke and tell it like you're a stand-up comic.",
    "Roleplay: you're a pirate, I just boarded your ship. Say something.",
    "Explain why the sky is blue, in two sentences.",
    "I'm about to give a big presentation. Wish me luck.",
    "Sing a few lines of a happy song.",
    "Tell me what you'd do if you found a magic lamp.",
    "Pretend you're a weather reporter doing a live broadcast.",
]

# --- real production splitting (mirror of chat._flush + tts.speakable) -------
def split_pieces(text: str):
    pieces = []

    def on_sentence(s):
        if s:
            pieces.append(s)

    buf = [text]
    # exact _flush loop
    while True:
        t = "".join(buf)
        idx = -1
        for term in _SENT_END:
            i = t.find(term)
            if i != -1 and (idx == -1 or i < idx):
                idx = i
        if idx == -1:
            break
        sentence = t[: idx + 1].strip()
        buf = [t[idx + 2:]]
        if sentence:
            pieces.append(sentence)
    leftover = "".join(buf).strip()
    if leftover:
        pieces.append(leftover)
    # server.py applies speakable() per piece (and strip_audio_tags for kokoro only)
    return [speakable(p) for p in pieces if speakable(p)]


LETTER = re.compile(r"[A-Za-z0-9]")
TAG = re.compile(r"^\s*(?:\([^)]*\)\s*)+$")
SQ = re.compile(r"['\u2018\u2019]\w+['\u2018\u2019]")


def classify(p: str) -> str:
    if not LETTER.search(p):
        return "punct-only"
    if TAG.match(p):
        return "tag-only"
    if SQ.search(p):
        return "has-single-quotes"
    return "clean"


def llm_turn(system: str, user: str) -> str:
    payload = {"model": MODEL, "temperature": 0.3,
               "messages": [{"role": "system", "content": system},
                            {"role": "user", "content": user}]}
    req = urllib.request.Request(
        f"{BASE}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=120) as r:
        obj = json.loads(r.read())
    return obj["choices"][0]["message"]["content"], time.time() - t0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthesize", action="store_true",
                    help="also feed offending pieces through Breeze + STT")
    a = ap.parse_args()

    system = build_system(open(os.path.join(VA, SYSTEM_PROMPT_FILE)).read().strip())
    out = {"model": MODEL, "system_prompt_file": SYSTEM_PROMPT_FILE, "turns": []}
    offenders = []
    for i, user in enumerate(TURNS):
        raw, dt = llm_turn(system, user)
        raw = raw.strip()
        pieces = split_pieces(raw)
        cls = {p: classify(p) for p in pieces}
        out["turns"].append({"idx": i, "user": user, "raw": raw,
                             "latency_s": round(dt, 1), "pieces": pieces,
                             "classify": cls})
        print(f"\n--- turn {i+1}: {user!r}")
        print(f"    raw: {raw!r}")
        for p, c in zip(pieces, cls.values()):
            mark = "  <-- " + c if c != "clean" else ""
            print(f"    piece [{c}]: {p!r}{mark}")
            if c != "clean":
                offenders.append((i, p, c))
    out["offenders"] = offenders

    if a.synthesize:
        from scipy.io import wavfile
        from stt import transcribe
        from tts import BreezeSynthesizer, BreezeWSSession
        synth = BreezeSynthesizer(voice="mika")
        out["offender_audio"] = {}
        print("\n=== synthesizing offenders through Breeze (production path) ===")
        for i, p, c in offenders:
            sess = BreezeWSSession(synth)
            sess.open()
            sess.feed(p)
            sess.end()
            frames = []
            while True:
                try:
                    msg = sess.recv(timeout=120)
                except TimeoutError:
                    break
                if isinstance(msg, bytes):
                    frames.append(msg)
                else:
                    m = json.loads(msg)
                    if m.get("type") in ("done", "error"):
                        break
            sess.close()
            pcm16 = np.frombuffer(b"".join(frames), dtype="<i2") if frames else np.zeros(0, "<i2")
            d = pcm16.size / 24000.0
            wav = f"/tmp/offender_{i}_{c}.wav"
            if pcm16.size:
                wavfile.write(wav, 24000, pcm16)
                text, _, _ = transcribe(wav)
            else:
                text = "(no audio)"
            out["offender_audio"][f"{i}:{p!r}"] = {"dur_s": round(d, 2), "stt": text}
            print(f"  turn {i+1} {p!r} -> {d:.2f}s  STT: {text!r}")

    outdir = os.path.join(VA, "experiments", "data", "breeze_period_repro")
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "llm_probe.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {os.path.join(outdir, 'llm_probe.json')}")
    print(f"offenders: {len(offenders)}")
    for i, p, c in offenders:
        print(f"  turn {i+1} [{c}]: {p!r}")


if __name__ == "__main__":
    main()
