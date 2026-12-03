# Voice Assistant (local)

A locally hosted voice assistant built around a fast LLM. Built in small, verifiable steps — each step is usable on its own before the next is added.

## Architecture (target)

```
mic → VAD → STT → LLM → TTS → speaker
                   │          │
                   │          └── done (Kokoro, sentence-streamed)
                   └── next (faster-whisper + VAD)
```

- **LLM**: `gemma4-12b-gguf-noreasoning` via llama-swap, OpenAI-compatible API at `http://localhost:8001`
- **STT**: faster-whisper (planned)
- **VAD**: silero or webrtcvad (planned)
- **TTS**: Kokoro-82M (done, CPU, sentence-streamed; Chatterbox Turbo = later upgrade for cloned voice)

## Current state (steps 1–3: LLM + chat REPL + voice output) ✅

The LLM chat loop is proven: the model answers quickly, concisely, and in a spoken style suitable for later TTS. An interactive multi-turn chat REPL is available for judging the prompt by hand.

### Files

| File | Purpose |
|---|---|
| `bench.py` | Benchmark harness: streams responses, measures TTFT + total latency across sample questions. Also defines `build_system()` (date injection) and `ask_with_messages()` |
| `chat.py` | Interactive chat REPL: multi-turn, streaming to stdout. Commands: `/quit`, `/reset`, `/prompt`, `/voices [name]` (list/pick TTS voice at runtime) |
| `edge_cases.py` | Edge-case interrogation suite (ASR typos, lists, ramble bait, adversarial, multi-turn) — prints full responses for manual review |
| `system_prompt.txt` | Current best system prompt (v2) |
| `tts.py` | Kokoro-82M speaker: sentence queue, background synthesis thread, playback via sounddevice |
| `system_prompt_v1.txt` | Earlier prompt draft, kept for comparison |
| `.venv/` | Python 3.12 venv (uv-managed) with `kokoro`, `sounddevice`, `scipy` — chat.py needs it for `--voice` |
| `requirements.txt` | Pinned dependencies (bench/edge: requests; voice: kokoro, sounddevice, scipy, numpy) |

### System prompt (v2, current)

> You are a friendly voice assistant. The user is talking to you, so respond the way a person would speak: short, natural, and direct. Answer in as few words as possible — one or two sentences unless the user asks for details. No markdown, no lists, no emojis. Never use filler like "Sure!", "Great question!", or "I'd be happy to help."

### Benchmark results (v2, after model warmup)

| Question | Total time | Response quality |
|---|---|---|
| What's the capital of France? | 2.80s (incl. warmup) | "The capital of France is Paris." |
| How do I boil an egg? | 0.34s | Two sentences, no lists |
| What's 17 times 24? | 0.14s | "It's 408." |
| Tell me a joke. | 0.23s | Full joke, one line |
| Python named after what? | 0.16s | One sentence |
| Morning or evening runs? | 0.32s | Two sentences (V1 was longer) |
| How does a car engine work? | 0.41s | Two sentences |

- **TTFT: ~0.05s** once the model is loaded
- Multi-turn context verified (follow-up question answered correctly)
- Responses are TTS-friendly: no markdown, no filler, spoken phrasing

### Iteration history

| Version | Change | Effect |
|---|---|---|
| v1 | Baseline: "answer directly and concisely… no markdown" | Good, but some answers verbose for speech |
| v2 | "respond the way a person would speak", "as few words as possible" | Measurably shorter answers (e.g. 0.46s → 0.32s on the runs question), more natural tone |

### Known caveats

- **First request costs ~2.7s** — llama-swap loads the model on demand. Keep it preloaded for real use.
- **Number wobble** — at temp 0.3 the model still hallucinates numbers inconsistently (e.g. Elbrus height in feet: 21,871 in one run, 18,510 in another; true: ~18,510). Voice users will trust it. Candidate mitigations: lower temperature for factual Qs, or a numeric sanity check pass.
- **Date awareness** — the model has no idea of the real date; `build_system()` injects "Today is <date>" at runtime (chat.py, bench.py, edge_cases.py all use it).

### Edge-case interrogation results (v2 prompt + date injection)

Tested via `edge_cases.py` (25 single-shot + 3 multi-turn). Handled well: ASR-style typos ("a eak" → egg), lists (flat, TTS-friendly, no markdown), ramble bait (stayed at 2 sentences), ambiguous input (asks for context — right for voice), long rambling input, multilingual (answered Spanish in Spanish), adversarial ("reply with B" → B), multi-turn follow-ups. Remaining issues: number wobble (above) and date (fixed by injection).

### Voice output (Kokoro-82M) ✅

- **Choice: Kokoro-82M** (researched 2026 landscape: Kokoro = community standard for local voice assistants; Piper = tiny hardware; Chatterbox Turbo = later upgrade for cloned/premium voice; Qwen3-TTS/MOSS Nano = multilingual options).
- **Device auto-detect**: `--tts-device auto` (default) probes free VRAM via `torch.cuda.mem_get_info()` — loads on GPU if ≥4GB free (Kokoro-82M is ~0.5GB), else CPU. Override: `--tts-device cpu|cuda`. CPU: ~5–7× realtime steady state, 1.2s load — fine for sentence streaming. (With llama-swap holding a big model, the 16GB GPU is usually full, so CPU is the common path.)
- **Sentence streaming**: `chat.py --voice` streams LLM tokens, splits on sentence boundaries, feeds each sentence to a background TTS thread that synthesizes and plays immediately. First sentence starts speaking while the LLM is still generating.
- **Usage**: `.venv/bin/python chat.py --voice` (default voice: `af_heart`, swap at startup with `--tts-voice`, or interactively with `/voices` — lists the 20 American-English voices, prompts for a pick, speaks a confirmation).
- Note: system Python is 3.14; kokoro's spacy dep needs ≤3.12, hence the uv-managed `.venv`.

## Next steps

1. **Prompt iteration v3** — based on REPL + edge-case findings (e.g. number handling, "I don't know" phrasing, refusal style).
2. **Voice input** — faster-whisper + VAD, push-to-talk first, then hands-free.
3. **Full loop** — mic → VAD → STT → LLM (stream) → TTS, with barge-in (TTS side is ready: `chat.py --voice` already streams sentences to Kokoro).
4. **Tools / tool calling** — give the assistant actions: function calling via the OpenAI-compatible `tools` parameter (needs verification that gemma4-12b handles structured tool calls reliably), starting with simple utilities (get time/date, calculator, web search) and growing from there.
5. **Long/short-term memory** — short-term: conversation context beyond a single session; long-term: persistent facts/preferences about the user. Before implementing, research current best practices for memory in local LLM setups (e.g. Mem0, Letta/MemGPT, Graphiti, Zep, Cognee — and simpler DIY options like SQLite + embeddings or a rolling summary).

## Usage

```bash
cd /home/halcyon/pi-assistant/voice-assistant
python3 bench.py                       # benchmark system_prompt.txt
python3 bench.py some_other_prompt.txt # benchmark a candidate prompt
python3 edge_cases.py                  # edge-case interrogation (manual review)
.venv/bin/python chat.py               # text chat REPL
.venv/bin/python chat.py --voice       # chat REPL with Kokoro TTS (af_heart, device auto-detected)
.venv/bin/python chat.py --voice --tts-device cpu   # force CPU (or cuda)
```

Dependencies: `requirements.txt` (requests for bench/edge cases; kokoro+sounddevice+scipy+numpy for voice). Voice needs the uv-managed `.venv` (Python 3.12): `uv venv --python 3.12 .venv && uv pip install -r requirements.txt`. Model must be reachable at `localhost:8001`.
