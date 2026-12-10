# Research: local voice assistants on Reddit (2026-12)

Survey of r/LocalLLaMA (+ r/Python) threads on local LLM voice chatbots / voice assistants.
Recorded so the findings survive the session. Sources are Reddit thread IDs (URLs of the form
`https://reddit.com/r/LocalLLaMA/comments/<id>/`).

## Threads consulted

| Thread | Topic |
|---|---|
| `1lu7506` | real-time voice chat (r/LocalLLaMA) |
| `1u5uqsc` | voice-to-voice update |
| `1xle3ul` | Gemma 4 E4B small tool-calling (score 87) |
| `1wyc1sc` | Speakrail (full-duplex agent) |
| `1et6e8o` | Open-LLM-VTuber |
| `1f84p1g` | MiniOmni |
| `1irhttv` | Zonos 16B TTS |
| `1xu002m` | Portuguese home assistant, 6GB GPU (selftext removed) |
| `r/Python/1d4y99t` | on-device LLM + STT + TTS |

## Model recommendations (by use case)

| Model | Use case | Source |
|---|---|---|
| Qwen 3.5 397B (Unsloth UD-Q3_K_XL) | voice-to-voice; 24GB VRAM + ~150GB sys RAM for MoE experts, bf16 KV, 131,072 ctx | u/Responsible_Fig_1271 |
| Gemma 4 E4B | small multimodal (text+image+audio) tool-calling assistant | u/Beautiful_Bus_9237 |
| Gemma 3n E2B/E4B | multimodal voice assistant (~20GB VRAM) | u/supermansundies |
| Gemma 4 12B (microturn-finetuned) | full-duplex low-latency agent | Speakrail |
| Qwen 14B 4-bit EXL3 | real-time voice chat on 24GB (3090/4090) | u/teachersecret |
| Hermes 3 | Home Assistant voice integration | u/ravage382 |
| Qwen 3.5 4B/9B (low quant) | lightweight assistant; weak tool calling | multiple |

## Pipeline stacks reported in the wild

- **u/teachersecret**: Qwen 14B 4-bit EXL3 + **Parakeet STT** (~600× realtime on 4090, better EN
  accuracy than Whisper) + **Kokoro TTS** (~100× realtime). Latency trick: clip the first sentence
  and speak it immediately, queue the rest.
- **u/supermansundies**: Gemma E2B/E12B + Whisper Large + Omnivoice TTS; ~20GB VRAM; fork of
  github.com/fikrikarim/parlor. Rates Omnivoice best speed/cloning tradeoff.
- **Speakrail** (`1wyc1sc`): Voxtral Realtime STT + Gemma 4 12B microturn + Breeze TTS 2;
  reducible to 16GB via Pocket TTS + Q4 Voxtral. Recreation of DuplexCascade (arxiv 2603.09180).
  Fills think/tool silence with bridge phrases.
- **u/Responsible_Fig_1271**: Qwen 3.5 397B + Whisper-small + Orpheus Q4_K_XL w/ custom SNAC
  decoder on ONNX; 21.3GB VRAM.

## Community takeaways

1. **Qwen family is the pick when VRAM allows**; Gemma 4 E4B is the top small/multimodal choice.
2. STT: Whisper / Parakeet / WhisperX. TTS: Kokoro / Orpheus / Omnivoice.
3. **Turn-taking & interruption (barge-in) is the hardest problem** — harder than model quality.
   Naive VAD barge-in false-triggers on the assistant's own voice (AEC or reference-signal
   subtraction needed; Speakrail/DuplexCascade caveat).
4. **Dynamic tool scoping helps small models** — expose only the 1–2 tools relevant to the turn
   instead of the full schema.
5. MoE placement pattern: VRAM for attention/shared weights + RAM for experts (matches our
   `--n-cpu-moe` setup on the Qwen4-35B-A3B).
6. Sentence-level TTS + whole-response judging is a validated pattern (Speakrail's 15-0 A/B
   judge for whole-response prosody — matches our `ab_streaming.py` result).

## What we applied (2026-12)

- **Model decision settled by our own data, not Reddit**: `experiments/tool_reliability.py`
  (3 runs × 18 questions) — qwen4-35b-a3b: **54/54** vs gemma4-12b 46/54, gemma4-26b-a4b 44/54.
  qwen4 never answered from stale memory (15/15 on overconfidence probes) and chained
  search→crawl on all multi-step questions. Split-brain routing (small model for easy turns)
  rejected: llama-swap is single-resident, cold swap ≈20s TTFT (`gptoss_ab_results.json`), and
  both models resident needs ~22GB. See `experiments/results/tool_reliability_results.json`.
- **Voice-optimized llama-swap def** `qwen4-35b-a3b-gguf-voice`: ctx 65536→32768, `--mmproj`
  dropped (voice never sees images), `--n-cpu-moe 40`. Frees ~1.1GB vs the old def
  (13.2GB vs 14.3GB resident; ~2.7GB free). `chat.py`/`server.py` default to it.
- **TTS on GPU**: `tts.py` `MIN_FREE_VRAM` 4GB→2GB so Kokoro-82M (~0.5GB) lands on the GPU
  alongside the voice-optimized LLM server. Verified: cuda when voice def resident, cpu fallback
  otherwise.
- **Already aligned with community practice**: sentence-queue TTS + background synthesis,
  whole-response REPL default, bridge phrases (`TOOL_PHRASE`/`THINK_PHRASE`), FIFO single
  conversation + transcript dedup + echo guard, Silero VAD endpointing.
- **Barge-in is real** (TODO Phase 2, done 2026-12): `stop`/`interrupted` wire messages,
  cancel predicate threaded through `chat.run_turn()`/`stream_reply()` (partial text kept,
  not raised), TTS worker drops unsent sentences, auto-barge-in on any genuine mid-turn
  utterance (echo guard distinguishes interruption from self-echo), browser AEC
  (`echoCancellation`) instead of reference-signal subtraction. Verified by
  `experiments/test_bargein_e2e.py`.

## Backlog (research-derived, not yet done)

Tracked in TODO.md; in rough priority order:

1. **Parakeet TDT 0.6B v3 STT backend** — ~600× realtime on GPU + better EN accuracy (u/
   teachersecret). `stt.py` is cleanly factored (`STT_MODEL` env var, single `transcribe()`),
   so it's a new backend behind the same interface. Caveat: NeMo on CPU int8 is slower than
   faster-whisper — only worth it on GPU.
2. **Small-model classifier offload** — `chat.classify()` does a full round-trip to the 35B just
   to emit HARD/EASY + one bridge phrase. A 4B-class model (E4B-style) suffices for binary
   routing if it can stay resident. Better spent on thinking on/off than on split-brain LLM
   routing (see decision above).
3. **Dynamic tool scoping** — 4 tools always in schema; expose only relevant 1–2 per turn
   (takeaway #4). The classifier could pick the subset.
4. **Gemma 4 E4B native-audio probe** — accepts audio input directly; could replace STT for
   short commands (one hop instead of VAD→Whisper→LLM). Probe in `experiments/` (style of
   `gemma_ab.py`), not a rewrite.
5. **Omnivoice TTS** — only for voice cloning (additive behind the `Synthesizer` interface).

## Tooling notes (search infrastructure)

- SearXNG (`:8888`) on this box: `time_range` param silently drops most engines — prefer
  `categories=news`. Working engines: luxxle, presearch, heexy, bing, yandex, naver, seznam,
  sepiasearch. Disabled/CAPTCHA: Google, DDG, mojeek, swisscows, brave.