"""Wake-word gating for hands-free mode ("Hey Betty, ...").

Stage 3 wake word, STT-based variant (DESIGN.md): instead of a dedicated
always-on wake-word model (openWakeWord — which ships fixed phrases and would
need custom training for a non-standard name like "Betty"), we gate on the
STT transcript. Hands-free utterances only reach the LLM if they contain the
wake phrase — fuzzy-matched so mis-transcriptions ("bedty", "bette") still
hit — or arrive inside the per-client follow-up window that Brain opens after
a wake / a wake-initiated turn.

The matcher is stateless; all "who is being addressed" state lives in the
server (Brain). Typed text and push-to-talk bypass this module entirely.

Matching rules (deliberately dumb, tuned for a single household):
  * the name (default "betty") must START the utterance or immediately follow
    a lead-in ("hey", "ok", "hi", ...) — positional, not "anywhere": this is
    what keeps one-substitution-away words ("petty" vs "betty", same fuzzy
    ratio as "bedty") from firing on ordinary conversation;
  * the name token(s) match exactly or fuzzily (difflib ratio >= threshold,
    tokens of >= 3 chars — "bedty"/"betty" hits, "better"/"betty" doesn't);
  * multi-word names are supported ("hey big betty").
"""
import re
from difflib import SequenceMatcher

# Lead-ins that may precede the name. Exact match only: they're short, and
# fuzzy-matching them would invite false hits on noise transcripts.
LEAD_INS = ("hey", "hi", "ok", "okay", "okey", "ay", "eh", "dear")

_TOKEN_RE = re.compile(r"[a-z0-9']+")

# How far into the transcript to look for the name (token index of the name's
# first word). "Hey Betty what's the weather" -> name at index 1.
SCAN_TOKENS = 3


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class WakeMatcher:
    """Fuzzy wake-phrase matcher. Stateless and thread-safe."""

    def __init__(self, name: str = "betty", threshold: float = 0.75,
                 aliases=()):
        toks = _tokens(name)
        if not toks:
            raise ValueError(f"wake name {name!r} has no usable tokens")
        self.name_toks = toks
        self.threshold = threshold
        # Known STT mis-transcriptions of the name (e.g. parakeet heard
        # "Hey Betty" as "Hey Baddie" on clean TTS audio). Each alias is
        # matched/stripped exactly like the name itself.
        self._variants = [toks] + [_tokens(a) for a in aliases if _tokens(a)]

    def _close(self, heard: str, want: str) -> bool:
        """True if a heard token counts as the wanted name token."""
        if heard == want:
            return True
        # Short tokens are noise-prone ("a"/"I" vs parts of a name); require
        # enough letters for a fuzzy match to mean something.
        if len(heard) < 3 or len(want) < 3:
            return False
        return SequenceMatcher(None, heard, want).ratio() >= self.threshold

    def _locate(self, text: str) -> tuple[int, list[str]] | None:
        """(token index, matched variant) of the wake phrase, or None."""
        toks = _tokens(text)
        for variant in self._variants:
            n = len(variant)
            if len(toks) < n:
                continue
            for i in range(min(len(toks) - n + 1, SCAN_TOKENS + 1)):
                if i > 0 and toks[i - 1] not in LEAD_INS:
                    continue
                if all(self._close(heard, want)
                       for heard, want in zip(toks[i:i + n], variant)):
                    return i, variant
        return None

    def find(self, text: str) -> int | None:
        """Index of the name's first token in `text`, or None.

        The name must fit within the first SCAN_TOKENS positions AND start the
        utterance or directly follow a lead-in ("hey"/"ok"/...). The positional
        rule is the main false-positive guard: fuzzy ratios can't tell "petty"
        from "bedty" (both one substitution from "betty"), but "so petty"
        mid-sentence never passes.
        """
        loc = self._locate(text)
        return loc[0] if loc else None

    def strip(self, text: str) -> str:
        """Remove the wake phrase (lead-in + name) from the transcript.

        "Hey Betty what's the weather" -> "what's the weather". Returns the
        text unchanged if no wake phrase is present; returns "" for a
        wake-phrase-only utterance.
        """
        loc = self._locate(text)
        if loc is None:
            return text
        i, variant = loc
        low = text.lower()
        spans = list(_TOKEN_RE.finditer(low))
        start = spans[i].start()
        # Swallow a preceding lead-in ("hey ") if there is one.
        if i > 0 and spans[i - 1].group() in LEAD_INS:
            start = spans[i - 1].start()
        end = spans[i + len(variant) - 1].end()
        return (text[:start] + text[end:]).strip(" ,.!?;:")

    def matches(self, text: str) -> bool:
        return self.find(text) is not None
