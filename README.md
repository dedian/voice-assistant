# Voice Assistant (local)

A locally hosted voice assistant built around a fast LLM. Built in small, verifiable steps — each step is usable on its own before the next is added.

## Architecture (target)

```
mic → VAD → STT → LLM → TTS → speaker
   (✅)   (✅)    │          │
                 │          └── done (Breeze TTS 2, stream mode; Kokoro fallback)
                 └── done (parakeet; hands-free or PTT)
```

- **LLM**: `qwen4-35b-a3b-gguf-call` via llama-swap, OpenAI-compatible API at `http://localhost:8001` (64k ctx, `--cpu-moe`, reasoning off — the default for VRAM coexistence with Breeze-GPU; `--model` overrides, e.g. `qwen4-35b-a3b-gguf-voice` or `gemma4-12b-gguf`)
- **STT**: Parakeet TDT 0.6B v3 via onnx-asr (done, CPU int8, hands-free + PTT; ~0.14 s/utterance — 16× faster than the retired whisper turbo; single backend — faster-whisper removed 2026-12 after the listening test confirmed parakeet)
- **VAD**: Silero VAD v6 (done ✅ — server-side `vad.py`, hands-free live; barge-in ✅ full-duplex)
- **Wake word**: STT-based fuzzy match on "hey <name>" (done ✅ 2026-12 — `wake.py`; gates hands-free mode, per-client follow-up window; `--no-wake` to disable)
- **TTS**: Breeze TTS 2 (default; `--tts-mode stream` via a separate `breeze-server` process on `:8137`) — Kokoro-82M backup via `--tts-backend kokoro` (in-process, CPU)
- **Reach**: today = single terminal REPL (`chat.py`). Target = **networked, multi-device** (phones / laptop / desktop / smart speaker on the LAN) — see **`DESIGN.md`**.

## Current state (steps 1–4: LLM + chat REPL + voice output + push-to-talk input) ✅

The LLM chat loop is proven: the model answers quickly, concisely, and in a spoken style suitable for later TTS. An interactive multi-turn chat REPL is available for judging the prompt by hand.

### Files

Core product files live at the repo root; all A/B harnesses, probes, and their
data/results live under `experiments/`.

| File | Purpose |
|---|---|
| `server.py` | Networked assistant server: WebSocket + HTTPS on one port (8765), serves `web/index.html`, TLS by default (`--no-tls` to disable) |
| `client.py` | Terminal client: hands-free mic streaming (server-side VAD) + `!` PTT fallback; streamed TTS playback; permissive SSL for the self-signed cert |
| `chat.py` | Chat engine + REPL: multi-turn, streaming, tool loop via `run_turn()` (used by both REPL and server). Commands: `/quit`, `/reset`, `/prompt`, `/voices` |
| `tools.py` | Tool registry (`@tool` decorator): `get_time`, `web_search` (SearXNG), `web_crawl` (Crawl4AI), `get_weather` (Open-Meteo, Rochester MN), `fetch_news` (Google News + BBC RSS, top 5 each), `morning_briefing` (composite: today+tomorrow weather + top news in one call) |
| `stt.py` | STT: Parakeet TDT 0.6B v3 (onnx-asr, CPU int8); `transcribe()`, `record_ptt()` (push-to-talk), peak-normalize; zero VRAM |
| `vad.py` | Streaming Silero VAD v6 (ONNX) + endpointing state machine: `VadGate.feed(chunk)` → finished utterances for hands-free capture |
| `tts.py` | TTS backends: Breeze TTS 2 HTTP/WS clients (`BreezeSynthesizer`/`BreezeSpeaker`, default) + Kokoro-82M (`Synthesizer`/`Speaker`, fallback) |
| `run-breeze-server.sh` | Starts breeze-server (Breeze TTS 2 q4_k-dd2, Vulkan) on `:8137` for `--tts-backend breeze` |
| `web/index.html` | Browser client (mic capture, barge-in, chat UI) served by `server.py` over the same port as the WS |
| `system_prompt.txt` | Current best system prompt (hot-reloaded by `server.py` between turns) |
| `.venv/` | Python 3.12 venv (uv-managed): kokoro, sounddevice, scipy, numpy, onnx-asr, websockets |
| `requirements.txt` | Pinned dependencies |

### Experiments (`experiments/`)

All research harnesses moved here so the product root stays clean. Each script
has a small bootstrap that puts the repo root on `sys.path` (so core imports
like `tools`/`stt` work) and resolves data/result paths relative to itself —
run them from anywhere:

```
.venv/bin/python experiments/<script>.py [args]
```

| Path | Contents |
|---|---|
| `experiments/*.py` | A/B + probe harnesses: `model_ab`, `gemma_ab`, `gptoss_ab`, `wobble_ab`, `reasoning_ab`, `prompt_ab`, `classify_ab`, `tool_reliability`, `verbosity_probe`, `edge_cases`, `bench`, `ab_streaming`, `judge_streaming`, `prosody_tune`, `voice_judge`, `ab_listen`, `mic_test`, `speed_probe2`, `test_vad`, `test_handsfree_e2e` |
| `experiments/results/` | Saved harness results (`*_results.json`) |
| `experiments/prompt_versions/` | Prompt drafts `system_prompt_v1.txt` … `v13.txt` (v13 = current/live; v10 = volatility/hedge experiment, shelved; v12 = positive-framing flip, neutral) |
| `experiments/data/` | Generated audio + samples: `ab_streaming/`, `prosody_test/`, `voice_samples/`, `mic_samples/` |

### System prompt (v13, current)

The live prompt is `system_prompt.txt` (repo root). v13 restructures the same content as v11 into Alibaba-style headed sections, which A/B'd at-or-above v11 on qwen4 (see iteration history):

**Hot-reload (2026-12):** `server.py` stats the file at the start of every turn and re-reads it when the mtime changes, so prompt edits take effect on the next turn **without a restart** (the injected date line refreshes too). `/prompt` prints the currently active prompt, so it doubles as verification. A file that reads empty (half-written edit) is ignored and the last good prompt is kept.

- **#Context#** — spoken aloud by TTS; the listener hears every word, sees no text
- **#Objective#** — answer quickly and correctly in the fewest words that fully cover it
- **#Style#** — talk like a person: contractions, fragments, commas for breath; skip filler openers
- **#Response format#** — plain prose only (no markdown/bold/lists/emojis); one–two sentences, up to four–five; narrow long answers or offer to go deeper; no URLs when reporting web findings
- **#Honesty#** — answer first, hedge honestly, correct mistakes plainly, ask one question when unclear
- **#Tools#** — time / weather (Rochester MN) / web search / crawl routing; ISO dates; `time_range` for recent things; don't search immutable facts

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
| v3 | + conversational phrasing instruction (contractions, fragments, commas as breaths) | Adopted after prosody tuning: won or tied for 1st on every voice tested (see below) |
| v3.1 | + "no live access to news" guard | Fixes current-events fabrication: during prosody testing, punchy-declarative style candidates invented the same fake "deep-sea coral" news story on "what's in the news?" (identical across runs — an attractor state). With the guard, "news this week?" → "I don't have live updates... Is there something specific you're looking for?" Regression tests added to edge_cases.py |
| v4 | + honesty paragraph (answer-first, uncertainty qualifiers, say-when-you-don't-know, multi-part-in-order, gentle correction, ask-when-ambiguous) | Ported the *epistemic* principles from the user's OWUI written-chat prompt (dropped its formatting/tool verbiage as medium-specific). A/B'd v3.1 vs v4 on the full 27+3 edge suite: **no over-hedging** (confident facts stay confident — "It's Madrid."), answer-first shows up ("It's 50 percent. You just multiply…"), ambiguous input gets a clarifying ask, and "who won the world cup" improved from pure clarification to "Argentina won the 2022 World Cup. I don't have live updates…". Time hallucination unchanged (expected — that's the tool call's job). Adopted |
| v6 | sentence ceiling raised: "one or two sentences" → "usually one or two, up to four or five when it needs it" | After picking gemma4 (native-terse), gave it room to be a bit more expansive — the qwen4-style detail, on a fast base. A/B on gemma: simple answers +~30% (22→31, 21→33 tok), detail answers substantially richer (Roman Empire 36→70 tok, now with regions + "476 AD"). Adopted |
| v7 | + "web search tool" paragraph (replaces "no live internet") | Unblocks the `web_search` tool: the model now searches for current events / uncertain facts instead of guessing or declining. Verified live: "price of Bitcoin" and "Super Bowl winner" both trigger `web_search` and come back as spoken answers (no URLs); confident facts (2024 Nobel) correctly skip the search. Adopted |
| v8 | + "crawl tool" to the web paragraph (search → read-full-page workflow) | Adds `web_crawl` (wraps Crawl4AI `localhost:11235`): when a search snippet isn't enough, the model reads the page in full. Verified live: "2026 tax brackets" → search, then crawl the IRS page, then follow a link to a second page (3 tool calls in one turn); confident facts and snippet-sufficient queries skip the crawl. Adopted |
| v9 | + "long answer" principle: for a big list / lot of numbers / long story, narrow it down or summarize + offer instead of dumping it all | Fixes a real voice UX problem: the model used to read out all 7 tax brackets (a lot to listen to). Verified live: "tax brackets" → range + "want the specific ranges for your filing status?"; "list all presidents" → "full list or just the most recent?"; short facts (capital of France, # states) stay short with no question. Multi-turn: after "married filing jointly" it gives the endpoints + offers the middle, then narrows to the exact bracket once given an income. Adopted |
| v10 | + "knowledge age + volatility + hedge" paragraph (training ~2024 / ~2 yrs old; stable vs. changing facts; search changing things; add "as far as I know" if answering a changing thing from memory) | A/B vs v9 on the `confident` set (`prompt_ab.py`): **null result** — search-rate 52%→57% (noise), hedge-rate unchanged; the three most-confident facts (Pope, capital-gains, FICA) stayed 0/3 search, 0/3 hedge. No over-correction (stable facts still 0% search), no regression (current facts still 100%). The model's confidence on those is too strong for a prompt nudge to move — it treats the tool call as "costly." **Shelved** — v9 stays current; overconfidence documented as a model-level trait. |
| v11 | Restructured into spoken-style + a single unified tool-routing paragraph (time / weather / search / crawl); dropped the shelved knowledge-age paragraph; softened "never use filler" → "skip filler openers"; added a closing "you are being spoken aloud" reminder | Promoted to live. Verified through real `chat.run_turn()`: `get_time` + `get_weather {"start_date":…}` both fire, full turn 3.8 s. Became the baseline for the v12/v13 experiments. |
| v12 | Positive-framing flip of the style negatives (audit items 1–4: "just words and sentences", "begin directly with the answer", etc.) | A/B vs v11 (4 questions × 3 runs through `run_turn`): v11 9/12 clean vs v12 8/12 — **neutral** (only "long" violations either way). Archived; v11 stays live. |
| v13 | v11's content restructured into Alibaba-style headed sections (`#Context#`/`#Objective#`/`#Style#`/`#Response format#`/`#Honesty#`/`#Tools#`) — isolates the structure variable | 2×2 A/B (prompt × reasoning on/off, `qwen4_style_ab.py`, 48 turns): v13 ≥ v11 in every cell (v13/default 10/12, v13/noreasoning 9/12 vs v11/default 9/12, v11/noreasoning 7/12); zero markdown/emoji/filler leaks; only "long" on dense comparisons. **Promoted to live**; reasoning stays on. |

### Model selection (A/B: gemma4-12b vs qwen3.6-35b-a3b vs qwen4-35b-a3b) ✅

Tested whether the bigger MoE models beat the current model on general-knowledge accuracy, and compared generation speed. Harness: `model_ab.py` — 42 factual-recall questions (26 common + 16 obscure, across geo/sci/hist/cult/sport/math/space), each with a distinctive correct answer. Scoring checks the correct answer appears in the response. Results in `model_ab_results.json`.

| | gemma4-12b (noreason) | qwen3.6-35b-a3b | qwen4-35b-a3b |
|---|---|---|---|
| Knowledge (42 Qs) | 41/42 | **42/42** | **42/42** |
| Avg TTFT | **0.04s** | 0.14s | 0.14s |
| Avg total | **0.17s** | 0.36s | 0.47s |
| Throughput | **78.7 tok/s** | 59.4 tok/s | 55.2 tok/s |
| Avg answer length | **13.7 tok** | 21.4 tok | 26.0 tok |

**Verdict: gemma4-12b** — final choice for the voice assistant.

- **gemma4-12b**: 41/42, fastest (0.17s total, ~4× faster TTFT), natively terse (13.7 tok/answer). The one miss is "first Black woman in space" (Mae Jemison) — it says there hasn't been one yet.
- **qwen3.6-35b-a3b**: 42/42 (knows Mae Jemison), ~2× slower than gemma. The knowledge alternative.
- **qwen4-35b-a3b**: 42/42 but slowest (0.47s) and chattiest (26 tok/answer, appends unit conversions + "however" caveats). Loses to both — slower than qwen3.6 with no accuracy edge.

**Why gemma is faster:** gemma4-12b is a dense 12B that fits *fully* on the GPU → pure GPU decode. The 35B MoE models are ~20GB at Q4, can't fit the 16GB card, so experts are offloaded to CPU RAM; that memory-bandwidth fetch is the bottleneck.

**Voice-friendliness:** for a spoken assistant, terseness + speed matter more than the last trivia fact. gemma's native terseness (just "Eight." for spider legs, no caveat) and 4× speed make it the best fit; qwen4's chattiness (conversions, caveats, second-sentence "howevers") is a lot to listen to.

**Caveat:** 42 single-answer factual-recall questions test "does it know the fact," not reasoning, nuance, or long-tail domains (medicine, law, recent events).

### Reasoning — always on, low effort (classifier removed 2026-12)

The assistant's default model `qwen4-35b-a3b-gguf-call` runs with reasoning **always on at low effort**, set **server-side** in the llama-swap config (`--reasoning-effort low --reasoning-budget 1024 --reasoning-preserve`). There is no per-request thinking knob for qwen4 (its template rejects `enable_thinking`), so the old HARD/EASY classifier only ever decided whether a bridge phrase was spoken — it was removed along with the `/think` command and the spoken think-bridge. The model now thinks a little on every message; the reply just follows a short silence. `TOOL_PHRASE` ("Let me look that up.") for tool rounds is unchanged. Live check: `experiments/live_call_check.py`.

_History (gemma era): this used to be "reasoning on demand" — `gemma4-12b-gguf` and `-noreasoning` are the same weights, thinking gated per-request via `chat_template_kwargs: {"enable_thinking": bool}` (false → ~0.17 s one-pass; true → thinks first, streamed as `reasoning_content` and excluded from the spoken answer). `chat.py` auto-routed each message with a fast classifier call (`classifier_prompt.txt`) labeling HARD/EASY, and spoke a question-relevant bridge phrase when it thought. The classifier scored 20/20 in `classify_ab.py` and failed open (EASY) on error. All of that is gone with the classifier removal; the prompt is inlined in `experiments/classify_ab.py` (history)._

### Known caveats

- **First request costs ~2.7s** — llama-swap loads the model on demand. Keep it preloaded for real use.
- **Number wobble** — at temp 0.3 the model still hallucinates numbers inconsistently (e.g. Elbrus height in feet: 21,871 in one run, 18,510 in another; true: ~18,510). Voice users will trust it. Candidate mitigations: lower temperature for factual Qs, or a numeric sanity check pass.
- **Time guessing** — "what time is it?" used to get a confident but fabricated time, because `build_system()` injects the date but not the time. **Fixed**: `get_time` is now a registered tool (`tools.py`) — the model calls it and speaks the real time (any timezone via `zoneinfo`). Date-only injection stays for cheap date questions.
- **No live news** — **Fixed**: `web_search` (wraps SearXNG `localhost:8888`) + `web_crawl` (wraps Crawl4AI `localhost:11235`) are registered tools (`tools.py`). The model searches for current events / uncertain facts, and reads a page in full when a snippet isn't enough; it speaks the answer plainly (no URLs). Verified live: Bitcoin price + Super Bowl winner trigger searches; "2026 tax brackets" → search → crawl IRS page → follow a link to a second page (3 tool calls in one turn); confident facts skip both. Both are existing local infra, so it's wrapping, not building.
- **Date awareness** — the model has no idea of the real date; `build_system()` injects "Today is <date>" at runtime (chat.py, bench.py, edge_cases.py all use it).

### Edge-case interrogation results (v2 prompt + date injection)

Tested via `edge_cases.py` (27 single-shot + 3 multi-turn). Handled well: ASR-style typos ("a eak" → egg), lists (flat, TTS-friendly, no markdown), ramble bait (stayed at 2 sentences), ambiguous input (asks for context — right for voice), long rambling input, multilingual (answered Spanish in Spanish), adversarial ("reply with B" → B), current events (no fabrication with v3.1 guard — "news this week?" → "I don't have live updates..."), multi-turn follow-ups. Remaining issues: number wobble (above), date (fixed by injection), time guessing (above).

### Voice output (Kokoro-82M) ✅

- **Choice: Kokoro-82M** (researched 2026 landscape: Kokoro = community standard for local voice assistants; Piper = tiny hardware; Chatterbox Turbo = later upgrade for cloned/premium voice; Qwen3-TTS/MOSS Nano = multilingual options).
- **Device auto-detect**: `--tts-device auto` (default) probes free VRAM via `torch.cuda.mem_get_info()` — loads on GPU if ≥4GB free (Kokoro-82M is ~0.5GB), else CPU. Override: `--tts-device cpu|cuda`. CPU: ~5–7× realtime steady state, 1.2s load — fine for sentence streaming. (With llama-swap holding a big model, the 16GB GPU is usually full, so CPU is the common path.)
- **Synthesis granularity**: default is **whole-response** — the full reply is synthesized in one Kokoro call, so prosody flows continuously across sentences. A/B tested (`ab_streaming.py` + `judge_streaming.py`): whole-response won 15–0 in pairwise audio judging (per-sentence mode has audible seams + ~4% dead air), and the latency cost is small because v3.1 keeps replies to 1–2 sentences (~0.5–0.8s synthesis). `--stream-tts` restores per-sentence streaming (speak while generating) if you want it.
- **Usage**: `.venv/bin/python chat.py --voice` (default voice: `af_heart`, swap at startup with `--tts-voice`, or interactively with `/voices` — lists the 20 American-English voices, prompts for a pick, speaks a confirmation).
- Note: system Python is 3.14; kokoro's spacy dep needs ≤3.12, hence the uv-managed `.venv`.

### Voice output (Breeze TTS 2 — default backend) ✅

- **What**: Breeze TTS 2 (BreezeBlue/Breeze-TTS-2, 3B, English + Chinese) via the
  Breeze-TTS-2.cpp runtime — a separate `breeze-server` process (Vulkan backend,
  q4_k-dd2 GGUF from HoppouAI/Breeze-TTS-2.cpp, ~3GB VRAM; A/B'd vs q8_0 in 2026-12,
  no audible difference). Not a llama.cpp model.
- **Wiring**: `tts.py` `BreezeSynthesizer`/`BreezeSpeaker` are thin HTTP clients with
  the same interface as the Kokoro classes; `server.py` / `chat.py` take
  `--tts-backend breeze` (+ `--breeze-url`). Start the server with
  `run-breeze-server.sh` (default `http://127.0.0.1:8137`).
- **Synthesis granularity** (`server.py --tts-mode`, default `stream`): `stream` =
  one Breeze WS session per turn — sentences are fed in as the LLM produces them
  (streaming first-audio latency) while the session keeps the voice conditioning
  across pieces (prosody stays continuous); a short silence (`--tts-pause-ms`,
  default 300) is baked in between pieces. `sentence` = one synth call per
  sentence (lowest latency, but each sentence is an independent generation, so
  prosody can drift between them). `stream` is Breeze-only — with the kokoro
  backend it falls back to `sentence` synthesis. (The old `turn`/`auto` modes —
  whole reply in one HTTP call — were removed 2026-12; `stream` supersedes them
  with streaming latency.)
- **Voices**: a registered voice id (clone) or any free-form description (voice design).
  The bundled 5.36s reference clip auto-registers as the saved voice `default` on first
  use (persisted in `~/models/breeze-tts-2/voices/`); `/voices` lists registered ids,
  `/voices <id|description>` switches with a spoken confirmation.
- **VRAM**: the q8 model stays resident while breeze-server runs (v0.1.7 has no
  idle-unload), so it contends with the voice LLM on the 16GB GPU — run with `--cpu`
  when the LLM is resident, or evict the LLM first. CPU: ~0.35× realtime (measured
  2026-12-14); GPU latency unmeasured (upstream claims ~2× realtime on a 3060).
- **Status**: integrated + smoke-tested end-to-end on CPU 2026-12-14 (clone + design
  paths, server boot). Breeze is the default backend; Kokoro stays as the backup/CPU path (`--tts-backend kokoro`).

### Voice input (Parakeet STT, push-to-talk) ✅

- **Model: Parakeet TDT 0.6B v3** (via **onnx-asr**, ONNX int8, CPU; ~0.67 GB, loads in ~1 s, zero VRAM). Non-autoregressive TDT decoder: **~0.14 s per utterance avg** on the 10 real mic clips in `experiments/results/stt_dump/` — vs ~2.25 s for faster-whisper turbo at beam 5 (**16× faster**, ~2.1 s saved per turn). Weights are cached locally and `HF_HUB_OFFLINE=1` is set, so no HuggingFace network calls.
  - **Quality (validated 2026-12):** listening test on those 10 real clips — the apparent "hallucinations" tracked the cutoffs: those recordings predate the `record_ptt` trailing-silence fix, so the model was guessing clipped words. Parakeet has since been the daily default with no issues. The `stt_dump/` corpus is stale (cut-off recordings); re-record fresh if a future STT A/B needs a real-mic baseline.
- **History:** faster-whisper (`small.en`/`turbo`) was the backend until 2026-12 — `small.en` benchmarked **1.5% avg WER, ~12× realtime** (RTF 0.08) on `ab_streaming/` ground truth. Removed with the parakeet commitment (single backend now).
- **Push-to-talk**: `chat.py --mic` — type `!`, Enter, speak, Enter. `stt.record_ptt()` captures from the pipewire default device (13) at its native rate, resamples to 16kHz, trims trailing silence. The STT model warms in a background thread at startup so the first `!` is fast.
- **Device gotcha**: raw ALSA `hw:` input devices (e.g. the headset on device 9) xrun under the GIL at small block sizes; the pipewire default (13) is stable (0 overflows) and software-resamples. `--mic-device` overrides.
- **Interface**: `stt.transcribe()` takes a WAV path or a 16kHz float32 mono ndarray (decodes via scipy — no PyAV dependency).
- **Verified end-to-end**: mic → STT → LLM (stream) → Kokoro TTS. Real speech transcribed accurately, replies spoken.
- **Hands-free (VAD)** ✅ (2026-12): `vad.py` — Silero VAD v6 (ONNX) + endpointing (trailing silence 700 ms, min speech 250 ms, max utterance 15 s, 200 ms pre-roll). Clients stream raw mic as `chunk` messages; the server runs one lazy `VadGate` per connection (text-only clients never pay for the model). Half-duplex: clients gate the mic while own TTS plays / own turn is in flight. Self-echo guard drops mic-heard assistant audio (`deduped reason=echo`): word containment vs everything spoken this turn, **and only while an echo is physically plausible** — the client is playing, its turn is in flight, or the utterance's VAD onset landed within `PLAYBACK_ECHO_GRACE` (3 s) of the client's last `playback_done`. The plausibility gate matters (real-world 2026-12): a user who repeats the assistant's own offer back ("look something up on the web" right after "…or look things up on the web") scores ~0.85 word-overlap and was being silently dropped — overlap alone can't tell "mic heard Betty" from "user echoed Betty", but playback timing can. Checked **before** dedup so a leaked echo never enters the dedup history (which would then swallow a later, similar real request). `!` / 🎤 PTT stays as fallback. Verified mic-free: `experiments/test_vad.py` (4/4) + `experiments/test_handsfree_e2e.py` (streamed TTS speech → STT → tool → reply; echo of the assistant's own utterance dropped). Params to re-tune by ear on real mic audio.
- **Wake word gating** ✅ (2026-12): `wake.py` fuzzy-matches the STT transcript for "hey <name>" (default *betty*) so ambient noise / TV / room conversation never reaches the LLM. Positional rule (name must start the utterance or follow a lead-in — "hey"/"ok"/…) is the false-positive guard: fuzzy ratio alone can't tell *petty* from *bedty*. Hands-free (`chunk`) utterances only proceed with a wake phrase or while the conversation is active **from the listener's point of view**: inside a **per-client follow-up window** (default 10 s, hard-capped 60 s), while the client is still **playing** the reply, or while its own turn is in flight (LLM/TTS running). The window is checked against **when the utterance's speech began** (the VAD onset timestamp, `VadGate.last_onset`), not the post-STT clock — so a long utterance that starts inside the window is never dropped just because the window expired mid-sentence (fix for the 2026-12 real-mic report). The window is anchored to **when the audio actually stops sounding**, not when the server finished sending it: clients report playback transitions (`{"type":"playback_start"}` when the first chunk starts playing from idle, `{"type":"playback_done"}` when the queue drains or is flushed), and `playback_done` re-opens a fresh window — so a follow-up right after a long reply's last chunk gets through without a wake phrase, even though TTS sends faster than realtime. The server-side open at turn completion remains as a fallback for clients that never report playback. The wake phrase is stripped before the LLM sees it. Wake-only ("hey betty") → "Yes?" earcon + window opens (with an echo guard so the client doesn't re-trigger on its own earcon). Barge-in is gated too: mid-turn, only wake/window speech cancels. Typed text and `!`/🎤 PTT bypass the gate entirely. Ignored utterances → `{"type":"ignored"}` + `[wake] ignored` server log (tuning signal). Flags: `--wake-name`, `--wake-aliases` (known STT mis-hearings — parakeet heard clean TTS "Hey Betty" as "Hey Baddie"), `--followup-seconds`, `--no-wake`. Mic-free test: `experiments/test_wake_gating.py`.
- **Barge-in (full-duplex interruption)** ✅ (2026-12): the assistant can be interrupted mid-reply, by voice or by the ⏹ stop button. Wire additions: client→server `{"type":"stop"}` cancels the in-flight turn; server→client `{"type":"interrupted"}` flushes queued audio (always followed by `done`). Server side: `chat.run_turn()`/`stream_reply()` take a zero-arg `cancel` predicate (checked between SSE deltas and between tool dispatches; returns the PARTIAL text instead of raising), the TTS worker drops unsent sentences (checked before and after synthesis), and the partial reply stays in conversation history. Any genuine (non-echo) utterance during a turn auto-barges-in — the self-echo guard is what distinguishes an interruption from hearing itself. Browser client: mic stays live during generation/playback with `echoCancellation` AEC suppressing the assistant's own voice. **Client-side barge-in (2026-12):** TTS sends faster than realtime, so the server-side turn can END while the client is still *playing* the audio — a follow-up turn then starts with no `interrupted` ever coming. Both clients now flush queued audio when a `user` echo for their OWN new turn arrives (`web/index.html` `stopPlayback()`, `client.py` `player.flush()`), so the new reply starts immediately instead of queueing behind the old. Verified: `experiments/test_bargein_e2e.py` (voice barge-in + explicit stop + recovery turn), `experiments/test_web_bargein.js` (web client, real inline script in node), `experiments/test_client_bargein.py` (terminal client, mocked).

### Prosody tuning (LLM audio judge) ✅

Kokoro has no SSML/emotion tags — prosody comes only from punctuation and voice choice (verified: caps, emoji, `[emotion]` markers are ignored). So the tunable lever is the LLM's punctuation/phrasing, and the judge is `gemma4-12b` itself, with audio input (`--mmproj` in llama-swap; `input_audio` content parts).

**Method** (`prosody_tune.py`): 5 candidates — baseline, `pauses` (ellipses/semicolons), `rhythm` (sentence-length variation), `conversational` (contractions/fragments/commas as breaths), `faster` (TTS speed 1.15) — each rendered through Kokoro (fixed voice, 3 prompts), then judged pairwise by the audio model (order shuffled per match). Absolute 0–10 scoring was tried first and discarded: the judge compresses at 9–10 and can't discriminate. Pairwise is decisive.

**Results** (pairwise wins, 12 matches each):

| Voice | Winner | Baseline rank |
|---|---|---|
| af_heart | conversational 9-3, pauses 8-4 | 4th |
| am_puck | three-way tie (rhythm/conversational/faster 7-5) | 4th |
| af_sky | **conversational 10-2 (blowout)** | 5th (2-10) |

- `conversational` is the only candidate top-1/top-2 on every voice → adopted as v3.
- The best style is **voice-dependent**: am_puck is a fixed point (levers barely move it); af_heart and af_sky respond strongly. This favors keeping af_heart — it's tunable.
- af_sky's "robotic" quality (user's ear) was style-dependent: baseline af_sky lost 10/12, conversational af_sky won 10/12.

**Voice round-robin** (`voice_judge.py`, all 20 voices, 190 matches): judge's top = af_sky (14-5), then af_aoede/af_kore/af_nova/am_onyx (12-7); af_nicole last (3-16). User's ear picked **af_heart** (higher pitch, clear enunciation — cuts through TV speakers), beating the judge's favorites in A/B (`ab_listen.py`). Judge = useful prior, ear = final authority.

**Caveats**: judge is the same model family as the generator (self-preference bias, especially for timbre); single 7s sample per voice in the round-robin. Prosody findings held across 3 voices, which is the real evidence.

### Voice input research (STT landscape, 2026) ✅

Researched before implementation (same approach as the TTS side). Sources: HF Open ASR Leaderboard (raw CSV, same-audio harness — the one place these models are genuinely comparable), model cards, 2026 comparison articles (localaimaster, openvoxai, gladia, digitalapplied, salad).

**The landscape moved.** Parameter count no longer predicts accuracy — a 600M model beats a 24B model. NVIDIA Parakeet is now the English accuracy/speed leader; Whisper is no longer the default assumption, it's the multilingual fallback.

| Model | Params | Avg WER (EN short-form, Open ASR Leaderboard) | Real-time factor | Notes |
|---|---|---|---|---|
| **Parakeet TDT 0.6B v3** | 0.6B | **6.32%** | ~3,332× (ref hw) | English + 24 European langs. CC BY 4.0. Not natively streaming (chunked). CPU via parakeet.cpp (ggml, no Python) or NeMo |
| Moonshine streaming-medium | 0.245B | 6.66% | 566× on CPU | Built for streaming; non-English weights non-commercial >$1M rev |
| Voxtral Mini 3B | 4.7B | 7.05% | — | Audio-native LLM (can answer questions about audio, not just transcribe) |
| Whisper large-v3 | 1.55B | 7.44% | 145× | 99 languages, MIT. ~10GB VRAM full precision; int8 ~2.9GB via faster-whisper |
| Whisper large-v3-turbo | 0.8B | 7.83% | 200× (A100) | Distilled large-v3; best Whisper/CPU speed-accuracy trade |
| Moonshine base | 0.06B | 9.99% | 566× | Raspberry-Pi class |
| Nemotron 3.5 ASR Streaming 0.6B | 0.6B | — (FLEURS only) | — | **Native** cache-aware streaming, 80–1120ms chunks, 40 locales. The live-mic design pick |

**Per-dataset shape matters**: on clean single-speaker audio (LibriSpeech clean) every top model is near-perfect (1.9–2.1 WER). The gaps open up on meetings (AMI: Parakeet 11.4 vs Whisper-large-v3 16.0) and accented speech (everything ~quintuples). A push-to-talk assistant mostly produces the *easy* case: one speaker, clean, short utterances.

**Fit for this project** (CPU is the common path — GPU is held by llama-swap; USB mic; short PTT utterances):
- **faster-whisper + `small.en`** (244MB, already installed) — zero new deps, ~10–20× realtime on 8 cores, transcript of a 5s utterance in well under a second. Accuracy ceiling is lower than Parakeet, but on short clean speech the gap is small. **Start here.**
- **Parakeet TDT 0.6B v3** — the accuracy/speed upgrade if small.en isn't accurate enough on real mic audio (test with the same A/B method as TTS: record real utterances, compare WER + latency). Runtime friction: parakeet.cpp (C++, GGUF, no Python) or NeMo (heavy).
- **Nemotron 3.5 ASR Streaming** — the one to look at when we go *hands-free* (native streaming chunks), not for PTT.
- **VAD**: Silero VAD (standard, ONNX, tiny) for the hands-free stage; not needed for push-to-talk.

**Decision**: faster-whisper `small.en` for push-to-talk (verifiable now, no new deps), Parakeet as the documented upgrade path, Nemotron/Silero when we do hands-free. Re-test with real mic audio before committing — same "judge + user's ear is final" method as TTS.

### Voice activity detection (VAD landscape, 2026) ✅

Researched before implementation (same approach as STT/TTS). Sources: VoxRT on-device VAD comparison (sourced, with a published methodology), Memory Notch *"Silero VAD vs WebRTC VAD, and the end of speech"* (Oct 2026), py-webrtcvad issue #68 (community quality benchmarks), RunEdge *"Barge-in and interruption handling for on-device voice agents"*, LiveKit/Picovoice turn-detection write-ups, `aec-audio-processing` (WebRTC APM) docs, Silero VAD README.

**Two questions are usually conflated.** *"Is someone speaking right now?"* (the VAD) is settled and easy. *"Has this person finished?"* (endpointing) and *"is this a real interruption or just a nod?"* (turn-taking) are rules you add on top — and they're the part that actually makes barge-in feel right. Almost every published VAD number is **vendor-self-reported**: there's no independent third-party VAD benchmark the way ASR has the Open ASR Leaderboard, so treat all accuracy figures as directional, not commensurable.

**VAD engines:**

| Engine | How it decides | Size | Rates / frame | Accuracy (vendor-reported) | License | Install |
|---|---|---|---|---|---|---|
| **Silero VAD v6** | Neural net (6,000+ langs) | ~2 MB | 8/16 kHz, 32 ms | AUC **0.97** (v6, 17 h meetings/calls/noise) vs WebRTC 0.73; Picovoice: ~88% of speech caught at strict setting vs ~50% WebRTC | MIT (code + weights) | `pip install silero-vad` — needs `torch` (have it) or `[onnx-cpu]` (`onnxruntime`, have it). **No compile** |
| WebRTC VAD | Two-Gaussian GMM over 6 freq bands | <100 KB, no model | 8/16/32/48 kHz, 10/20/30 ms | "good at noise-vs-silence, poor at speech-vs-noise" (its own words); AUC 0.73 | BSD-3 | `webrtcvad-wheels` (prebuilt) — tiny, no model |
| TEN VAD (Agora) | Neural net | 277–731 KB | 16 kHz only, 10/16 ms | Claims beats Silero + WebRTC on precision, faster end-of-speech (README only) | Apache-2.0 **+ non-compete** (barring competing deployment) | C lib + build |
| Picovoice Cobra | Neural net (closed) | — | — | "98.9%, 12× more accurate than Silero" (vendor; no numeric F1/AUC) | Commercial (free plan + paid) | SDK |
| MarbleNet (NVIDIA NeMo) | Neural net | varies | — | per-checkpoint, no headline metric | CC-BY-4.0 | NeMo |

**The real tradeoff isn't accuracy — it's frame size vs onset latency.** WebRTC decides on 10–30 ms frames (fast, but a generation behind on speech-vs-noise separation). Silero's minimum meaningful window is ~100 ms; rolling-window mode gives ~32–62 ms effective resolution at ~4–8× the compute, still <1 ms per chunk on one CPU thread. For *barge-in* you want fast onset (cut the TTS the instant the user starts); for *not interrupting yourself on a cough* you want the better detector. Silero wins on both accuracy and license; the only reasons to pick WebRTC are a sub-100 KB footprint or 32/48 kHz input — neither of which we need.

**The hard part is barge-in, not VAD.** Barge-in = full-duplex: keep the mic open *while the assistant is talking*. That's why "glue three OSS projects together" fails — it breaks into three sub-problems that must work frame-by-frame (RunEdge's framing):

1. **Hear the user over yourself (AEC).** The mic hears the assistant's own TTS bouncing back. The fix is **acoustic echo cancellation**, which works because the assistant *knows exactly what it's playing* (it generated the audio) — that's the **reference** signal. AEC models the speaker→mic path and subtracts the predicted echo. The hard case is **double-talk** (assistant + user talking at once = exactly the barge-in moment); AEC3 handles it by freezing filter adaptation when it detects double-talk. Reference and mic must be **time-aligned to the sample** — trivial in one process with one audio clock, a moving target across processes.
   - *Diagnose self-echo first:* log the offset of each interrupt from TTS-start. If interrupts land **80–350 ms after playback start, turn after turn**, that's the assistant hearing its own first syllable, not the user. A real barge-in fires at varied offsets, not every turn. Wired-headphone test: if it suddenly works, it was echo.
2. **Decide the interruption is real (turn-taking).** Layered, each slower and smarter: VAD (fast acoustic gate) → endpointing (watch partial STT for a complete thought) → optional small classifier on the partial transcript. Goal: distinguish "stop—" from a backchannel "uh-huh."
3. **Stop, fast (cancellation).** Kill the in-flight TTS *and* the LLM generation feeding it, within a couple of audio frames. Human turn gaps average ~200 ms; the assistant talking over you past ~500 ms reads as broken.

**Echo options for this project** (Pi, USB mic → laptop/built-in speaker, Python 3.12, all in one process):

| Option | How | Pros | Cons |
|---|---|---|---|
| **A. Half-duplex gate** | While TTS plays, ignore the mic (or only fire on sustained >~200 ms speech at a higher threshold) | Trivial, no new deps | No true barge-in (A) or fragile threshold (B); the mic still hears the TTS |
| **B. Reference subtraction** (naive AEC) | We have the TTS reference for free — resample to 16 kHz, estimate the acoustic delay via cross-correlation, subtract the scaled reference from the mic before VAD | Pure numpy, no build; leverages the free reference; "one clock, one reference" (same process) | Approximate; weak during double-talk (the exact barge-in moment) |
| **C. WebRTC AEC** (`aec-audio-processing`) | Full APM: AEC3 + NS + AGC + built-in VAD; feed reference (reverse stream) + mic | Proper double-talk handling; the "correct" solution | Compiles from source (swig/meson/toolchain) — heavier install on a Pi |

**Fit for this project** (USB mic, laptop speaker, one process, already have `torch` + `onnxruntime`):
- **VAD: Silero VAD v6** — MIT, ~2 MB, clean `pip install silero-vad` (we have `torch` and `onnxruntime`; no compile), best-in-class accuracy, <1 ms/chunk. The target-architecture line already named it; this confirms it.
- **Endpointing** (the "has it finished" rule, on top of VAD): trailing-silence window of **~600–900 ms** to end a turn (dictation uses ~2 s; a conversational assistant wants shorter), a **min-speech gate** (~250 ms) so a cough/backchannel doesn't start a turn, and a **max-utterance cap** (~12–15 s). Re-tune by ear on real audio — same "judge + user's ear is final" method.
- **Barge-in AEC: start with B (reference subtraction), keep C as the documented upgrade path** — B is pure numpy (fits the project's "pip install, no build" ethos) and we have the reference for free; if double-talk handling is too rough, move to C (`aec-audio-processing`). This mirrors the STT pattern (faster-whisper now, Parakeet later) and the TTS pattern (Kokoro now, Chatterbox later).

**Decision:** Phase 1 — Silero VAD + endpointing to drop the push-to-talk `!` key (hands-free, still half-duplex). Phase 2 — barge-in via reference-signal AEC (Option B) with the self-echo diagnostic logged; escalate to `aec-audio-processing` (Option C) if double-talk is rough. Keep `!` PTT as a fallback. Re-test on real mic audio before committing — same method as STT/TTS.

## Next steps

1. **Networked assistant (DESIGN.md)** — **Stage 2 done & verified (2026-12); Stage 1 below.** Stage 2 adds multi-client shared conversation: client registry + broadcast (text/`user`/`heard`/`tool` to all clients tagged with `origin`+`name`; **TTS audio to the origin device only**), a single FIFO turn worker (cap 3 queued → `busy`), fuzzy transcript dedup for multi-mic echoes (10 s window, ratio ≥ 0.85 → `deduped`), `peer` presence events, `welcome`/`history` late-join sync, and **optional token auth** (off by default — LAN-only, behind a firewall; `--token`/`VOICE_TOKEN` to enable, `?token=` on the WS handshake, 401 on mismatch). ~~mDNS~~ dropped — bookmark the URL. Both clients updated (`client.py --token --name`, concurrent send/recv; `web/index.html` token prompt + origin-labeled turns). **Next: barge-in (Phase 2) + re-tune VAD by ear.**
2. **Stage 1 (context)** — **done & verified (2026-12).** `server.py` (asyncio `websockets` server, one shared conversation, STT+TTS server-side, streams text deltas + TTS audio; every turn ends with `done`), `client.py` (terminal thin client: type or `!` push-to-talk, plays streamed TTS, `/reset` `/think` `/prompt` `/voices`), `web/index.html` (browser client: text + hold-to-talk + `/` commands (`/reset` `/think` `/voices` `/prompt`), Web Audio playback; **served over HTTPS on the same port** via a `process_request` hook — the mic needs a secure context, so it's TLS by default with an auto-generated self-signed cert; a phone opens `https://<server-ip>:8765/` and accepts the cert once). The web client reports its **actual** mic sample rate in the `audio` message (browsers — notably Firefox — often ignore the `AudioContext({sampleRate:16000})` request and run at 48 kHz); `server.py` resamples to 16 kHz before STT, which is why networked voice chat transcribes as cleanly as the local REPL. `chat.run_turn()` gained an `on_token` callback; `tts.py` gained a synthesis-only `Synthesizer`. **All turn types e2e-verified** over one connection: text, weather tool, `/think`, `/voices`, `/reset`, audio-STT. **Next: Stage 2** — multi-client shared conversation, LLM request queue, multi-mic dedup, token auth, mDNS discovery.
3. **Hands-free voice input + barge-in** — **Phase 1 done (2026-12):** Silero VAD v6 + endpointing (`vad.py`, server-side `chunk` streaming, half-duplex, `!` kept as fallback; mic-free tests pass — re-tune by ear on real mic). **Phase 2:** barge-in via reference-signal AEC (Option B, pure numpy), escalating to `aec-audio-processing` (Option C) if double-talk is rough; keep `!` PTT as fallback. Parakeet TDT 0.6B v3 remains the STT upgrade path if small.en isn't accurate enough.
4. **Full loop** — mic → VAD → STT → LLM (stream) → TTS, with barge-in (TTS side is ready: `chat.py --voice` synthesizes and plays each reply; `--stream-tts` gives per-sentence speak-while-generating for latency).
5. **Tools / tool calling** — ✅ thin registry built (`tools.py`: `@tool` decorator, `TOOLS` list, `dispatch()`); `chat.py` `run_turn()` loops tool calls (accumulate → dispatch → feed result back → model speaks). **`get_time`** works end-to-end (real time, any timezone). **`web_search`** (wraps SearXNG `localhost:8888`) and **`web_crawl`** (wraps Crawl4AI `localhost:11235`) both work end-to-end — verified: Bitcoin price + Super Bowl winner trigger searches; "2026 tax brackets" → search → crawl IRS page → follow a link to a second page (3 tool calls in one turn); confident facts skip both. gemma4-12b function calling confirmed (returns proper `tool_calls`). **Reliability verified** (`tool_reliability.py`): on the *clear* categories tool selection is **27/27** (`get_time` 6/6, `web_search` 12/12, `none` 9/9 — no over-calling on stable facts / trivial math), and it reliably searches genuinely-current specifics (US president, Python version, 2026 tax numbers). Two boundary categories expose **overconfidence**: on *stable-but-current* facts the model is confident and skips the search — Pope (0/3), capital-gains rates (0/3), FICA (0/3) — though currently *safe* (those facts are stable, so it's right anyway); the **latent risk** is when a confident fact does change. **Prompting can't fix the core of it** — A/B'd v9 vs a v10 "knowledge-age + volatility + hedge" paragraph (`prompt_ab.py`): the three most-confident facts (Pope, capital-gains, FICA) stayed 0/3 search and 0/3 hedge, no over-correction on stable facts, no regression on current ones. The model's confidence is too strong for the instruction to move; it treats the tool call as "costly" and its memory as sufficient. Accepted as a model-level trait; v9 stays current. `web_crawl` escalates only when a snippet is thin. Separate finding: on the tax-brackets case the *answer synthesis* is weak ("can't give you the exact numbers") even though the tools fired right — a knowledge/reasoning slip, not a tool-selection failure.
6. **Long/short-term memory** — short-term: conversation context beyond a single session; long-term: persistent facts/preferences about the user. Before implementing, research current best practices for memory in local LLM setups (e.g. Mem0, Letta/MemGPT, Graphiti, Zep, Cognee — and simpler DIY options like SQLite + embeddings or a rolling summary).
7. **Optional: objective audio features** — librosa pitch-variance/pause stats as an LLM-independent signal for prosody tuning (correlate against the judge).

## Usage

```bash
cd /home/halcyon/pi-assistant/voice-assistant
python3 bench.py                       # benchmark system_prompt.txt
python3 bench.py some_other_prompt.txt # benchmark a candidate prompt
python3 edge_cases.py                  # edge-case interrogation (manual review)
.venv/bin/python chat.py               # text chat REPL
.venv/bin/python chat.py --voice       # chat REPL with Kokoro TTS (af_heart, device auto-detected)
.venv/bin/python chat.py --voice --tts-device cpu   # force CPU (or cuda)
.venv/bin/python chat.py --voice --stream-tts       # per-sentence streaming TTS (default is whole-response)
.venv/bin/python chat.py --voice --mic              # full loop: type ! to speak, Kokoro speaks the reply
.venv/bin/python stt.py                             # STT benchmark on ab_streaming/ ground truth (WER + RTF)
.venv/bin/python stt.py some.wav                    # transcribe a single WAV
.venv/bin/python mic_test.py --save mic_samples/x.wav   # mic → STT smoke test
.venv/bin/python server.py --port 8765       # assistant server (multi-client; defaults: breeze TTS stream + -call model — needs breeze-server up)
.venv/bin/python server.py --wake-name betty --wake-aliases baddie --followup-seconds 10   # wake-word gating (on by default for hands-free)
.venv/bin/python server.py --no-wake         # old always-on behavior: every hands-free utterance reaches the LLM
.venv/bin/python client.py                   # terminal client (--name desk, --mic for PTT)
# web client: the server serves web/index.html over HTTPS on the SAME port as the WS.
#   open https://<server-ip>:8765/ on a phone/laptop (the LAN IP is printed on startup).
#   The mic needs a secure context, so it's TLS by default: a self-signed cert is
#   auto-generated in certs/ on first run — accept the warning once on the phone.
#   ?host=&port= to override the target. (--no-tls gives plain ws://http, but then
#   the mic only works from localhost.)
#   Auth is OFF by default (LAN-only use). With --token on the server, clients
#   must pass it: --token on client.py, or the web page prompts once and
#   remembers it (localStorage).
.venv/bin/python ab_streaming.py                    # A/B: streaming vs whole-response synthesis (saves WAVs + plays)
.venv/bin/python judge_streaming.py                 # pairwise audio judge on the A/B WAVs
.venv/bin/python prosody_tune.py --pairwise --voice af_heart   # prosody tuning (5 candidates, pairwise judge)
.venv/bin/python voice_judge.py                                # rank all voice_samples/*.wav (round-robin)
.venv/bin/python ab_listen.py af_heart af_sky                 # A/B playback, rotating rounds
```

Dependencies: `requirements.txt` (requests for bench/edge cases; kokoro+sounddevice+scipy+numpy for voice). Voice needs the uv-managed `.venv` (Python 3.12): `uv venv --python 3.12 .venv && uv pip install -r requirements.txt`. Model must be reachable at `localhost:8001`.
