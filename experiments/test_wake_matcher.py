"""Unit tests for wake.WakeMatcher — pure string matching, no models.

Covers the fuzzy-match + positional rule (the false-positive guard) and the
alias mechanism for known STT mis-hearings.

Run:  .venv/bin/python experiments/test_wake_matcher.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from wake import WakeMatcher  # noqa: E402

w = WakeMatcher("betty")

HITS = [
    ("hey betty what's the weather", "what's the weather"),
    ("Hey Betty, what's the weather?", "what's the weather"),
    ("hey bedty turn off the lights", "turn off the lights"),
    ("ok bette what time is it", "what time is it"),
    ("hey betsy set a timer", "set a timer"),
    ("Hey Betty", ""),
    ("betty what's for dinner", "what's for dinner"),
    ("hi betty are you there", "are you there"),
]

MISSES = [
    "that's so petty",
    "what's the weather",
    "hey what's the weather",
    "the better option",
    "she was so petty about it",
    "hey lady what time",
    "I betty knott",
]

fails = 0
for text, want in HITS:
    got = w.strip(text) if w.matches(text) else None
    ok = got == want
    fails += not ok
    print(f"{'ok ' if ok else 'FAIL'} hit  {text!r:45} -> {got!r} (want {want!r})")

for text in MISSES:
    ok = not w.matches(text)
    fails += not ok
    print(f"{'ok ' if ok else 'FAIL'} miss {text!r:45} -> matches={w.matches(text)}")

# multi-word name
wb = WakeMatcher("big betty")
ok = wb.matches("hey big betty dance") and wb.strip("hey big betty dance") == "dance"
fails += not ok
print(f"{'ok ' if ok else 'FAIL'} multi-word name 'big betty'")

# aliases (known STT mis-hearings, e.g. parakeet: "Hey Betty" -> "Hey Baddie")
wa = WakeMatcher("betty", aliases=["baddie"])
ok = wa.matches("hey baddie are you there") and wa.strip("hey baddie are you there") == "are you there"
fails += not ok
print(f"{'ok ' if ok else 'FAIL'} alias 'baddie'")

print("WAKE MATCHER OK" if fails == 0 else f"{fails} FAILURES")
sys.exit(1 if fails else 0)
