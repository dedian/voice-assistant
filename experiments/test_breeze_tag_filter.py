#!/usr/bin/env python3
"""Unit tests for the Breeze tag allowlist (sanitize_breeze_tags) and its
wiring into the two Breeze entry points (BreezeWSSession.feed,
BreezeSynthesizer.synthesize).

Background: the LLM invents vocal tags outside the prompt's allowlist
((hoarse), (cheerful), ...) and Breeze vocalizes every unknown tag as a
garbled blip; (pause) is vocalized as a short voiced "ah" instead of
silence. The filter strips tag-shaped parentheticals not in
BREEZE_TAG_ALLOWLIST so only well-rendered tags reach Breeze and (pause)
becomes true silence. Full diagnosis:
experiments/data/breeze_period_repro/REPORT.md

Usage:
  .venv/bin/python experiments/test_breeze_tag_filter.py            # unit only
  .venv/bin/python experiments/test_breeze_tag_filter.py --live     # + live Breeze server
"""

# --- experiments bootstrap: repo root for core imports (tts) ---
import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent.parent))

import argparse
import json

import numpy as np

from tts import (
    BREEZE_TAG_ALLOWLIST,
    BreezeSynthesizer,
    BreezeWSSession,
    sanitize_breeze_tags,
    speakable,
)

FAILS = []


def check(name, got, want):
    ok = got == want
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        print(f"       got:  {got!r}\n       want: {want!r}")
        FAILS.append(name)
    return ok


# --- unit: sanitize_breeze_tags ---

def test_sanitize():
    print("\n[sanitize_breeze_tags]")

    # invented tags are stripped (measured: 0.6 s voiced blips on Breeze)
    check("invented tag stripped",
          sanitize_breeze_tags("(hoarse) Well, well, fresh boots."),
          "Well, well, fresh boots.")
    check("invented tag at start",
          sanitize_breeze_tags("(cheerful) Good morning!"),
          "Good morning!")
    check("two invented tags",
          sanitize_breeze_tags("(hoarse) I'm fine. (cheerful) Really fine."),
          "I'm fine. Really fine.")

    # (pause) -> true silence
    check("(pause) dropped inline",
          sanitize_breeze_tags("(pause) I said, thanks."),
          "I said, thanks.")
    check("lone (pause) -> empty",
          sanitize_breeze_tags("(pause)"),
          "")

    # allowed tags pass through untouched
    for tag in sorted(BREEZE_TAG_ALLOWLIST):
        check(f"allowlist kept: {tag}",
              sanitize_breeze_tags(f"{tag} Good morning."),
              f"{tag} Good morning.")

    # non-tag parentheticals pass through (not tag-shaped)
    check("capitalized paren kept",
          sanitize_breeze_tags("Wait (Note: this is long) a moment."),
          "Wait (Note: this is long) a moment.")
    check("punctuated paren kept",
          sanitize_breeze_tags("It takes (see, below) two steps."),
          "It takes (see, below) two steps.")
    check("digit paren kept",
          sanitize_breeze_tags("In (3 days) I'll be back."),
          "In (3 days) I'll be back.")
    check("4-word paren kept (not tag-shaped)",
          sanitize_breeze_tags("As (the old saying goes, maybe) I said."),
          "As (the old saying goes, maybe) I said.")

    # ordinary text untouched
    check("plain text unchanged",
          sanitize_breeze_tags("The weather is nice today."),
          "The weather is nice today.")
    check("apostrophes untouched",
          sanitize_breeze_tags("I said 'hello' to her."),
          "I said 'hello' to her.")
    check("contractions untouched",
          sanitize_breeze_tags("I'm, don't, it's, fine."),
          "I'm, don't, it's, fine.")
    check("empty stays empty", sanitize_breeze_tags(""), "")


# --- unit: feed() wiring (mock socket, no server) ---

class _MockWS:
    def __init__(self):
        self.sent = []

    def send(self, msg):
        self.sent.append(json.loads(msg))


def test_feed_wiring():
    print("\n[BreezeWSSession.feed wiring]")
    sess = BreezeWSSession.__new__(BreezeWSSession)  # no synth/open needed
    sess._ws = _MockWS()

    sess.feed("(hoarse) Well, well, fresh boots.")
    check("feed strips invented tag",
          sess._ws.sent[-1], {"type": "flush", "text": "Well, well, fresh boots."})

    sess.feed("(pause)")
    check("feed skips lone (pause) (true silence)",
          [m for m in sess._ws.sent if m["type"] == "flush"],
          [{"type": "flush", "text": "Well, well, fresh boots."}])

    sess.feed("(pause) I said, thanks.")
    check("feed drops (pause) inline",
          sess._ws.sent[-1], {"type": "flush", "text": "I said, thanks."})

    sess.feed("(laughs) Good morning.")
    check("feed keeps allowed tag",
          sess._ws.sent[-1], {"type": "flush", "text": "(laughs) Good morning."})


# --- live: end-to-end against a running breeze-server (optional) ---

def test_live(url):
    print(f"\n[live] {url}")
    synth = BreezeSynthesizer(voice="mika", url=url)
    print(f"  voice: {synth.voice!r}")

    cases = [
        ("(pause)", "lone (pause)"),
        ("(hoarse) Well, well, fresh boots.", "invented tag inline"),
        ("(pause) I said, thanks.", "(pause) inline"),
        ("(whispers) Goodnight, Miso.", "allowed tag inline"),
        ("The weather is nice today.", "plain baseline"),
    ]
    for text, label in cases:
        audio = synth.synthesize(text)
        secs = len(audio) / 24000
        print(f"  {label:<22} {text!r:45} -> {secs:5.2f} s")
        if label == "lone (pause)":
            if audio.size:
                FAILS.append("live: lone (pause) produced audio")
                print(f"  FAIL lone (pause) should produce no audio, got {secs:.2f} s")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--live", action="store_true",
                    help="also run end-to-end against a running breeze-server")
    ap.add_argument("--url", default="http://127.0.0.1:8137")
    args = ap.parse_args()

    test_sanitize()
    test_feed_wiring()
    if args.live:
        test_live(args.url)

    print(f"\n{'=' * 50}\n{len(FAILS)} failures" if FAILS
          else f"\n{'=' * 50}\nall passed")
    if FAILS:
        for f in FAILS:
            print(f"  FAIL: {f}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
