# Breeze TTS "random noise around periods" — diagnosis

Date: 2026-12 · Voice: `mika` · Model: `breeze-tts-2-q4_k-dd2.gguf` (CPU server for this
session; text path identical to GPU) · seed=42 on every `start`

## TL;DR

The noise is **Breeze-side, deterministic, and text-driven** — not sampling randomness, not
the GPU, not our pipeline. Three distinct mechanisms, all reproduced and characterized:

1. **Punctuation-only pieces → voiced Simlish.** Any piece with no letters (`...`, `..`,
   `.........`, `…`) makes Breeze generate a short *voiced* (F0 ~80–100 Hz) nonsense blip,
   or — chaotically, per dot-count — a long runaway (`.....` → 43.4 s of Simlish).
2. **Vocal-event tags → short voiced blips at sentence boundaries.** The system prompt
   *instructs* the model to place audio tags "between sentences" / "as its own line" —
   i.e. exactly around periods. Most tags render as correct breathy sounds, but
   **`(pause)` → 0.48 s voiced "ah"**, **`(whispers)` → 1.6 s of word-like Simlish**, and
   **invented tags the model emits anyway (`(hoarse)`, `(cheerful)`) → 0.6 s voiced blips**.
   This is the most likely source of "random noise around periods in *normal* text".
3. **Paired single quotes around a word → garbled, truncated audio.**
   `I said 'hello' to her.` → 0.88 s of garble ("A s and a loader."), while
   `I said "hello" to her.` (double quotes, either Unicode flavor) is clean. Curly and
   straight quotes break equally → not a Unicode bug; it's the *pairing* of single quotes.

None of these are random at runtime: with seed=42 identical text is bit-for-bit identical
audio (max_diff=0.0 across repeated sessions). The "intermittency" in production is just
text variation — some LLM outputs contain a trigger, most don't.

## What the production path actually does

`server.py` streams LLM deltas → `chat._flush()` splits on `(". ", "! ", "? ", ".\n", …)` →
each piece goes through `tts.speakable()` (strips markdown/emoji only) → fed into one
`BreezeWSSession` per turn. `speakable()` does **not** drop bare-punctuation pieces, bare
`...`, ellipsis chars, or quote pairs. `strip_audio_tags()` exists but is only applied on
the Kokoro path, not Breeze.

## Probe: does the real assistant LLM emit triggers?

`breeze_llm_probe.py` ran the live system prompt + `qwen4-35b-a3b-gguf-call` (temp 0.3)
through 10 diverse user turns, split with the exact production flush logic:

- **0 degenerate pieces** in 10/10 turns. The model writes double quotes for dialogue,
  lone apostrophes for contractions, em-dashes, and — key — **uses `(pause)` instead of
  `...` for pacing beats**, e.g. turn 4: `…it told me I was out of milk. (pause) I said,
  "Thanks, …"`. Turn 10 opens with `(pause) Good evening…`.
- It also **invents tags outside the allowlist** (`(hoarse)`, `(cheerful)`) despite the
  prompt forbidding it.
- So: bare-dot pieces are *rare* with this model/prompt (other models or prompts would
  still hit mechanism 1), but the tag path (mechanism 2) fires on a substantial fraction of
  turns, always at sentence boundaries.

## Evidence tables

### Dot-count map (deterministic per seed; durations chaotic)

| Input | Duration | Parakeet STT of output |
|---|---|---|
| `.` | — | (see results_run1) |
| `..` | 1.2 s | "Um I" |
| `...` | 0.56 s | "Oh" |
| `.....` | **43.4 s** | long Simlish paragraph |
| `......` | 0.56 s | "Arson" |
| `.......` | 4.2 s | "Defendu The think of the deer he'll go on she can." |
| `..........` | 4.0 s | "Crooping's exturdenance just because just too." |

### Tag battery (standalone piece, mika, seed 42)

| Tag | Dur | F0 (voiced?) | Parakeet STT | Verdict |
|---|---|---|---|---|
| `(pause)` | 0.48 s | 89 Hz, 8/23 win | "Ah yeah." | **voiced blip, should be silence** |
| `(chuckles)` | 0.56 s | unvoiced | "Ha" | OK |
| `(gasps)` | 0.72 s | unvoiced | "" | OK |
| `(snorts)` | 1.12 s | mostly unvoiced | "Uh." | OK |
| `(yawns)` | 1.68 s | mostly unvoiced | "W" | OK |
| `(whispers)` | 1.60 s | **85 Hz, 19/79 win** | "Sort of a month." | **word-like Simlish** |
| `(clears throat)` | 1.76 s | mostly unvoiced | "" | OK |
| `(hoarse)` *(invented)* | 0.64 s | **81 Hz, 24/31 win** | "Uh" | voiced blip |
| `(cheerful)` *(invented)* | 0.64 s | **98 Hz, 26/31 win** | "Um" | voiced blip |
| `(sighs)` | — | unvoiced | (breathy) | OK — a real sigh |

Inline check: `(pause) I said, thanks.` → 1.20 s "I said thanks, but" — the blip precedes
the clean text.

### Quotes

| Input | Dur | STT |
|---|---|---|
| `I said 'hello' to her.` (curly) | 0.88 s | "A s and a loader." |
| `I said 'hello' to her.` (straight) | 0.88 s | same garble (hexdump-verified pairing) |
| `I said "hello" to her.` (curly or straight) | 1.60 s | "I said hello to her." — clean |
| `I didn't expect that.` (lone apostrophe) | — | clean |

### Objective audio classification (resolves STT vs "noise" ambiguity)

Spectral flatness + autocorrelation F0 on all clips: **every** garbled clip is tonal/voiced
(flatness 0.000–0.004, F0 70–100 Hz) — *speech-like nonsense*, not static. Normal clips:
same metrics, correct content. A Gemma-4-12B spectrogram "listening" pass was run as a
cross-check but proved unreliable (called clean `normal1` "distorted/truncated" and voiced
dot-clips "pure noise"); objective metrics + Parakeet agree with each other and win.
Spectral centroid is a usable detector: garbled ≈ 2300–3800 Hz vs normal ≈ 1900 Hz.

## Ruled out

- **Sampling nondeterminism** — seed=42 → bit-identical audio, repeated sessions.
- **Normal multi-sentence text** — `normal1`/`normal3` clean in full and per-piece STT;
  run-1's "missing 3rd sentence" was a Parakeet truncation artifact, not Breeze.
- **Unicode quote bug** — curly and straight single quotes break identically.
- **GPU/VRAM** — repro identical on CPU server; text path unchanged.
- **Session-boundary artifacts** — per-piece STT of normal text is clean at every
  piece boundary; no onset glitches.

## Why it happens (working model of Breeze internals)

Breeze TTS 2 is an autoregressive LM over text tokens; the text frontend is baked in
(closed model, docs don't cover it). Rare/out-of-distribution token sequences — runs of
periods, paired single quotes — land outside the training distribution and the LM
extrapolates: short voiced blips, or (chaotically) long runaways until EOS. Audio tags
are a *trained* feature (Breeze vocalizes stage directions), which is why tags render as
intended sounds — and why `(pause)`/`(whispers)` render as *word-like* sounds: the LM has
no "silence" or "whisper-only" behavior for them in this quant/voice.

## Fix (implemented 2026-12, user-approved scope)

**Server-side tag allowlist** — `tts.sanitize_breeze_tags()` + `BREEZE_TAG_ALLOWLIST`
(the prompt's 9 tags **minus `(pause)`**). Tag-shaped parentheticals (1-3 lowercase
words) not on the list are stripped before reaching Breeze:
- invented tags (`(hoarse)`, `(cheerful)`, …) → dropped (kills the invented-tag half of
  mechanism 2);
- `(pause)` → dropped, i.e. **true silence** (kills the `(pause)` "ah" blip).

Applied at both Breeze entry points: `BreezeWSSession.feed()` (stream mode; tag-only
pieces sanitize to '' and are skipped) and `BreezeSynthesizer.synthesize()` (HTTP/turn
mode; tag-only text returns empty audio). Non-tag parentheticals (capitalized,
punctuated, 4+ words) pass through. Kokoro path untouched (already strips the 9 known
tags; invented tags there are just spoken as words — harmless). System prompt unchanged:
the model may still write `(pause)` as a beat marker; the server makes it real silence.

Live verification (CPU server, mika, seed 42): lone `(pause)` → **0.00 s** (was 0.48 s
voiced "ah"); `(hoarse) Well, well, fresh boots.` → 2.00 s clean (STT: "Well, well,
fresh boots."); `(pause) I said, thanks.` → 1.60 s clean; `(whispers) Goodnight, Miso.`
→ 1.36 s whispering the words (inline whispers works; the 1.6 s Simlish was the
standalone-tag case, now rare). Tests: `experiments/test_breeze_tag_filter.py`
(unit + `--live`; all pass).

**Not implemented (user deferred):**
1. `chat._flush` / server: drop pieces with no letters (or map pure-dot pieces to
   silence). Kills mechanism 1 for any model — rare for this model (probe: 0 hits).
2. `speakable()`: normalize paired single quotes to double (or strip the pair).
   Kills mechanism 3 — user hasn't noticed it in practice.
3. Prompt: model already avoids `...` (uses `(pause)`) — server-side allowlist above
   closes the invented-tag path regardless.

## Artifacts

- Harnesses: `experiments/breeze_period_repro.py`, `experiments/breeze_gemma_listen.py`,
  `experiments/breeze_llm_probe.py`
- Audio + results: `experiments/data/breeze_period_repro/` (`results.json`,
  `results_run1.json`, `tag_battery.json`, `llm_probe.json`, per-case `.wav`)
- Logs: `/tmp/breeze_period_repro2.log`, `/tmp/breeze_llm_probe.log`
- CPU breeze-server (started for this session, **killed after the session**): was PID
  833128, `:8137`/`:8138`, model `breeze-tts-2-q4_k-dd2.gguf`, `--cpu`. It had quietly
  become the live assistant's TTS backend (the assistant's default BREEZE_URL is
  `http://127.0.0.1:8137`), which is why production throughput looked slow "after the
  tag changes" — it was the ~0.35×-realtime CPU server, not the changes. Port 8137 is
  free again; start the GPU breeze-server when the VRAM budget allows (LLM resident at
  ~14.9 GB).
