# Design goal: networked, multi-device voice assistant

**Status:** design goal / direction doc (not a final spec). Core decisions **locked** (see
*Decisions*); polished phone UX + smart speaker are **held** as future clients.
**Scope:** make the assistant reachable from anywhere on the **local network** — from a terminal
client and a simple website (used in the browser on phone / laptop). **LAN-only for now**
(no internet exposure, household scale). A polished phone app and a smart speaker come later.

---

## Goal

One assistant, reachable from any device on the network:

```
   phone ──┐
  laptop ──┼──(LAN)──►  always-on server  ──►  LLM (llama-swap :8001)
 desktop ──┤            (voice loop)          tools (SearXNG/Crawl4AI/Open-Meteo)
 speaker ──┘
```

- Same personality/memory regardless of which device you use.
- No install on the phone (a browser tab should be enough).
- Works with the phone on the couch, the laptop at the desk, a speaker in the kitchen.

---

## The good news: the back end is *already* service-oriented

The part that would normally be the hard rewrite is already in the right shape:

- **LLM** = llama-swap over HTTP (`localhost:8001`, OpenAI-compatible) — already a network endpoint.
- **Tools** = separate HTTP services (SearXNG `:8888`, Crawl4AI `:11235`, Open-Meteo) — already networked.
- **STT** (`faster-whisper`) and **TTS** (Kokoro) are **libraries**, not services — they run *inside*
  `chat.py` today. They don't change; they just get wrapped in a server.

**So the back end is not rewritten. What changes is exactly two things:**
1. The **voice front-end** — the terminal REPL (`chat.py`) becomes a **server with thin network clients**.
2. The **session / concurrency model** — "one process, one user, one mic/speaker" becomes
   "one server, many clients, **one shared conversation**" (single-user-multi-device).

---

## The core architectural shift

| | Today | Target |
|---|---|---|
| Process model | one process = one user = one mic/speaker = a TTY | one **always-on server** + **many thin clients** |
| Audio I/O | local `sounddevice` (mic key `!`, local speaker) | clients stream **raw mic up / audio down** over the wire |
| Who runs VAD/STT/LLM/TTS | all in `chat.py` | **server** (clients stay dumb) |
| Trigger | type `!` (push-to-talk) | **button** on a phone (easy) / **wake word** on a speaker (later) |
| Concurrency | n/a (one user) | **one shared conversation**, single-user; light LLM request queue |
| Reach | `localhost` only | `assistant.local` (mDNS) on the LAN |

**Decision:** the **server does the heavy lifting** (VAD → STT → LLM →
tools → TTS); clients only capture audio and play audio. Rationale:
- Phones don't want to run `faster-whisper` + Kokoro locally (CPU/battery).
- LAN bandwidth is free (16 kHz mono PCM ≈ 320 KB/s per direction — trivial on a home network).
- One place to improve the assistant (prompt, model, tools, voices) benefits every device at once.

**STT placement (locked):** server-side. The server box is **this machine (has a GPU)**, so
`faster-whisper` and Kokoro can move to CUDA later if CPU is the bottleneck — no client-side STT
needed. (The GPU is the upgrade path, not a different architecture.)

---

## Phased migration (evolve, don't rewrite — each stage usable on its own)

This matches the project's "small, verifiable steps" ethos. No big-bang rewrite.

- **Stage 0 (now):** terminal REPL. Works. *(unchanged)*
- **Stage 1 — reachable (two near-term clients):** wrap the existing `run_turn()` loop in a
  **WebSocket server** (Python `websockets` or FastAPI+uvicorn). Two thin clients, both just
  WebSocket clients to that server:
    - **Terminal client** — text-based, like the current REPL (type → text; existing push-to-talk
      voice kept as an option). Runs on the server box (a localhost client).
    - **Web client** — a **simple website** (Web Audio API + WebSocket), used in the browser on
      phone / laptop. v1: text + a **push-to-talk button** (no wake word yet).
  > **STATUS (2026-12): implemented & e2e-verified.** `server.py` (asyncio `websockets` server,
  > `Brain` class, one shared conversation, STT+TTS server-side, streams text deltas + TTS audio,
  > every turn ends with `done`), `client.py` (terminal thin client: type or `!` push-to-talk,
  > plays streamed TTS, `/reset` `/think` `/prompt` `/voices`), `web/index.html` (browser client:
  > text + hold-to-talk, Web Audio playback). `chat.run_turn()` gained an `on_token` callback;
  > `tts.py` gained a synthesis-only `Synthesizer`. Verified: text, weather-tool, `/think`,
  > `/voices`, `/reset`, and audio/STT turns all complete over one connection. Wire protocol: JSON
  > over WebSocket (client→server `text`/`audio`/`cmd`/`stop`; server→client `text`/`audio`/`heard`
  > /`tool`/`cmd_reply`/`error`/`done`).
- **Stage 2 — multi-client, one shared conversation:** all clients tap into **one conversation**
  (single-user-multi-device); **light LLM request queue**; handle the **multi-mic case** (two devices
  may pick up the same speech → process one turn at a time, dedup near-identical transcripts);
  **token auth**. ~~mDNS discovery (`assistant.local`)~~ — dropped (bookmark `https://<ip>:8765/` instead).
  > **STATUS (2026-12): implemented & verified.** `server.py`: `Client` registry + `Brain` broadcast
  > (text/`user`/`heard`/`tool` events fan out to all clients tagged with `origin`+`name`; **TTS audio
  > goes to the origin device only** — one speaker at a time, observers read text); single FIFO turn
  > worker (`brain.run()`, cap `MAX_PENDING=3`, over cap → `busy`); transcript-level multi-mic dedup
  > (fuzzy match vs the last 10 s, `DEDUP_RATIO=0.85` → `deduped`); presence (`peer joined/left`);
  > late-join sync (`welcome` + `history` tail + `in_turn`); **optional** token auth via `?token=`
  > on the WS handshake (401 on mismatch) — off by default (LAN-only, behind a firewall); enable with
  > `--token`/`VOICE_TOKEN`. `client.py`: concurrent send/recv (sends no longer block on `done`), `--token`/`--name`,
  > renders peers' turns. `web/index.html`: token prompt (localStorage), origin-labeled turns,
  > history/presence/dedup/busy handling. Verified e2e: two+ clients share one conversation, audio
  > only to the origin, queue cap → busy, dedup drops near-identical transcripts, wrong token → 401,
  > late joiner gets history, `/reset` clears for everyone.
- **Stage 3 — hands-free + more clients (later):** **wake word** (openWakeWord) for hands-free on the
  web client; a **polished phone UX**; a **smart speaker** (OVOS / Home Assistant Voice, or a thin
  custom speaker client — decision held).
  > **STATUS (2026-12): Phase 1 hands-free implemented.** `vad.py` (Silero VAD v6 ONNX +
  > endpointing: trailing silence 700 ms, min speech 250 ms, max utterance 15 s, 200 ms pre-roll)
  > server-side behind a `chunk` wire message; clients stream the mic (`client.py --mic` monitor,
  > `web/index.html` 👂 toggle), half-duplex gated; self-echo guard drops mic-heard assistant audio
  > (`deduped reason=echo`). `!`/🎤 PTT kept as fallback. Mic-free tests: `experiments/test_vad.py`,
  > `experiments/test_handsfree_e2e.py`. Barge-in (Phase 2) done; VAD params to re-tune by ear on
  > real mic audio.
  >
  > **STATUS (2026-12): wake word implemented — STT-based, not openWakeWord.** `wake.py` fuzzy-matches
  > the STT transcript for "hey <name>" (default *betty*; positional rule: name must start the
  > utterance or follow a lead-in — "hey"/"ok"/… — which is what keeps one-substitution-away words
  > like *petty* from firing). Hands-free (`chunk`) utterances only reach the LLM with a wake phrase
  > or inside a **per-client follow-up window** (default 10 s, re-armed per utterance, hard-capped
  > 60 s); the wake phrase is stripped before the LLM sees it. Wake-only ("hey betty") → "Yes?"
  > earcon + window opens; a targeted guard drops the earcon's own echo. Barge-in is gated too:
  > mid-turn, only wake/window speech cancels. Typed text and `!`/🎤 PTT bypass the gate. Flags:
  > `--wake-name`, `--wake-aliases` (known STT mis-hearings, e.g. `baddie`), `--followup-seconds`,
  > `--no-wake` (old always-on behavior). Ignored utterances → `{"type":"ignored"}` + server log
  > (`[wake] ignored`) for tuning. Mic-free test: `experiments/test_wake_gating.py`.
  > openWakeWord remains an optional always-on pre-filter if noise-induced false wakes appear.

Each stage is a checkpoint you can live with. Stage 1 alone already delivers "assistant on my phone."

---

## Key tech choices

| Area | Proposal | Why / alternatives |
|---|---|---|
| **Transport** | **WebSocket** | bidirectional, streaming, simple over LAN. WebRTC only if we need its built-in AEC / jitter buffer / NAT traversal (we have our own AEC plan; LAN has no NAT). Raw PCM 16 kHz on the wire; add Opus only if bandwidth/latency demands. |
| **Server** | **Python** (same venv), `websockets` or FastAPI+uvicorn | one ecosystem with STT/TTS/LLM. A Go/Rust audio gateway is an option if Python's GIL/event-loop ever shows up, but not needed on a LAN. |
| **Clients (near-term)** | **terminal client** (text, like current REPL) + **web client** (simple website, browser on phone/laptop) | both thin WebSocket clients; terminal runs on the server box, web is no-install. |
| **Wake word** | **STT-based fuzzy match** on "hey <name>" (`wake.py`), *not* a dedicated model | No new model/training; the name is just a string (trivially renameable); reuses the existing STT + dedup machinery. openWakeWord/Porcupine ship fixed phrases and would need custom training for "Betty"; kept as an optional always-on pre-filter if false wakes appear. Implemented 2026-12. |
| **Smart speaker** | **held** — OVOS / Home Assistant Voice (proven, heavy) **vs** thin custom speaker client | future client; decide when we get there. |
| **Auth / discovery** | **mDNS** (Zeroconf) + a **shared token** | LAN-only, not internet-facing; token stops random devices on the subnet. |

---

## What this changes in our *current* decisions

- **Streaming TTS → default.** Over the network, perceived latency is dominated by "time to first
  spoken word." Speak-while-generating (`--stream-tts`) becomes the norm, not the option.
- **VAD / barge-in** now run **server-side** on the client's audio stream. The reference-signal AEC
  plan still applies — the *server* owns the TTS reference, so it can subtract its own echo.
- **The `!` push-to-talk key** → an on-screen **button** (phone) or a **wake word** (speaker).
- **Unbounded context** (known issue) → now it's **one shared conversation** all clients see, so it's
  a single `messages` list to manage (simpler than per-session, but it's the *one* place memory grows
  unbounded — trimming applies once, for everyone).
- **Concurrency** is lighter than it first looks: **single-user**, so the LLM queue is short. The real
  wrinkle is the **multi-mic case** (a small house → several mics may catch the same utterance):
  process one turn at a time and dedup near-identical transcripts.
- ~~**The two-tier classifier** added an extra LLM round-trip per turn — a real cost in the
  latency-sensitive networked path.~~ **Resolved 2026-12: the HARD/EASY classifier was removed**
  (reasoning is always-on low-effort, server-side, on the `-call` model); the round-trip is gone.

---

## Latency budget (target: first spoken word ≲ 1.5–2 s)

Rough, single-user, LAN, server-side STT/TTS. Dominated by the two LLM hops + STT, not the network.

| Stage | Est. |
|---|---|
| Mic + VAD gate | 50–100 ms |
| LAN up | 5–15 ms |
| STT (parakeet tdt 0.6b v3 int8, CPU; ~0.14 s/utterance avg) | 100–250 ms |
| LLM time-to-first-token | 300–800 ms |
| TTS first chunk (streaming, first sentence) | 200–500 ms |
| LAN down + speaker | 30–70 ms |
| **Total to first word** | **~1–2.5 s** |

STT was faster-whisper (small.en in this table, turbo in practice — avg ~2.25 s/utterance on real
mic clips, beam 5) until the parakeet swap; parakeet is non-autoregressive and measures ~0.14 s avg
on the same 10 clips (16x faster). Override with `STT_MODEL=turbo` to fall back. Caveat: parakeet
hallucinated extra words on ~2 of 10 real clips in A/B — needs a listening test before it's trusted
(see TODO.md).

Lever: streaming TTS gets the first word out as soon as the first sentence is generated. (The
classifier row was removed from this budget in 2026-12 when the HARD/EASY routing was dropped —
it had cost 200–500 ms per turn.)

---

## Decisions (locked, 2026-12)

1. **Single-user, multi-device.** The house is small enough that several mics may catch the same
   speech, so it's effectively **one user** — not multi-user. The LLM queue stays light; the real
   concern is the multi-mic case (see *What this changes in our current decisions*).
2. **One shared conversation across devices.** All clients tap into the **same** conversation (the
   single `messages` list). Switch phone → laptop and the context is there. Trimming (the
   *unbounded context* issue) applies once, for everyone.
3. **Server box = this machine (has a GPU).** The always-on server runs here. STT/TTS are CPU today;
   the **GPU is the upgrade path** (move `faster-whisper` / Kokoro to CUDA if CPU-bound) — no
   client-side STT needed.
4. **STT runs server-side.** (Centralized; the GPU covers the speed case.)
5. **Near-term clients = terminal + web.** A **text-based terminal client** (like the current REPL)
   and a **simple website** (browser, for phone / laptop). Both thin WebSocket clients.
6. **Transport = WebSocket**, raw PCM 16 kHz, Python server (`websockets` / FastAPI+uvicorn),
   mDNS + token for discovery/auth.

## Held for later (future clients)

- **Polished phone UX** (native-feel, hands-free) — for now the phone just uses the **web client**.
- **Smart speaker** — OVOS / Home Assistant Voice vs a thin custom speaker client; decide when we get there.
- **Wake word** — done 2026-12, STT-based (`wake.py`); openWakeWord only as an optional
  always-on pre-filter if noise false-wakes appear. Not needed for a push-to-talk button.

---

## Non-goals (for now)

- Internet exposure / remote access (LAN only).
- Multi-tenant / many unrelated users.
- Video, multi-room audio, per-user profiles.
- Mobile *apps* (a browser tab is the client).

Keep it household-scale and LAN-only until that's actually good enough, then revisit.
