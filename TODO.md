# TODO / Cleanup & Bug-fix backlog

Documented from the 2026-07-09 code review. Grouped by priority. Nothing here is
fixed yet — this is the list to work through.

## Stage 1 — networked assistant (implemented 2026-12)

- [x] **`server.py`** — asyncio `websockets` server. `Brain` class holds one shared conversation
      (system prompt, message history, `Synthesizer`). STT + TTS run server-side.
      Streams text deltas (`on_token`) + TTS audio to the client. Every turn ends with `done`.
      Handles `text` / `audio` / `cmd` / `stop` from clients.
- [x] **`client.py`** — terminal thin client. Type a message or hold `!` (push-to-talk → STT).
      Plays streamed TTS (queue-based `Player`), shows streamed text. `/reset`
      `/prompt` `/voices`.
- [x] **`web/index.html`** — browser client. Text input + hold-to-talk button (Web Audio capture
      at 16 kHz), streamed transcript, TTS playback. `?host=&port=` to target the server.
- [x] **Web client served over HTTPS (same port as the WS)** — `server.py` has a `process_request`
      hook: plain HTTP (no `Upgrade: websocket` header) is served from `web/` (path-traversal-safe,
      correct `Content-Type`/`Content-Length`); WebSocket handshakes return `None` and proceed.
      One port, one process. Startup prints the LAN IP. (Gotcha: build clean `Response`s —
      `respond()`'s `reject()` leaves a stale `Content-Length: 0` that truncates the body.)
- [x] **TLS for the mic (secure context)** — browsers only expose `getUserMedia` in a secure
      context, so the mic was dead over `http://<lan-ip>/` (`navigator.mediaDevices` undefined).
      Fix: server serves over TLS by default with a **self-signed cert auto-generated** in `certs/`
      via `openssl` (SAN includes localhost + 127.0.0.1 + current LAN IP; delete `certs/` if the IP
      changes). `--no-tls` for plain ws://http (mic then only works from localhost). `client.py`
      connects `wss://` (permissive ssl) by default; `web/index.html` picks `wss`/`ws` from
      `location.protocol`. Phone flow: open `https://<server-ip>:8765/`, accept the self-signed
      cert once, mic works.
- [x] **`chat.py`** — `run_turn()` / `stream_reply()` gained an optional `on_token` callback
      (backward-compatible) so the server can stream text deltas.
- [x] **`tts.py`** — added a synthesis-only `Synthesizer` (no local playback) for the server.
- [x] **Wire protocol** — JSON over WebSocket. Client→server: `text`, `audio` (b64 float32 16 kHz),
      `cmd`, `stop`. Server→client: `text` (delta), `audio` (b64 float32 24 kHz + sample_rate),
      `heard`, `tool`, `cmd_reply`, `error`, `done`. `max_size` = 16 MB on both ends (default 1 MB
      too small for long TTS replies).
- [x] **Bug found & fixed during e2e** — commands (`/think` etc.) sent `cmd_reply` but **no
      `done`**, so clients draining-until-`done` hung. Fixed: every command turn now ends with
      `done` (uniform protocol).
- [x] **Web-client mic STT garbling (sample-rate mismatch) — fixed.** Symptom: voice chat from a
      laptop/phone over the network recognized far worse than the local REPL. Root cause: the web
      client does `new AudioContext({sampleRate:16000})` but browsers (notably **Firefox**) often
      ignore that and run at the hardware rate (48 kHz). The client sent 48 kHz float32 that the
      server's `transcribe()` (ndarray path) assumes is 16 kHz → audio 3× too fast → garbled
      ("Leonardo da Vinci…" → "Liberal perfection is a quagot"). The local REPL was unaffected
      because `record_ptt()` captures at the device rate and resamples to 16 kHz itself. Fix:
      `web/index.html` now reports the context's **actual** `micCtx.sampleRate` in the `audio`
      message (and the min-length threshold is rate-aware); `server.py` resamples to 16 kHz via
      `_resample_to_16k()` (scipy `resample_poly`) before STT when `sample_rate != 16000`.
      Protocol: `audio` now carries an optional `sample_rate` (default 16000). Verified: a 48 kHz
      clip transcribes identically to the 16 kHz baseline when `sample_rate` is sent.
- [x] **Web client `/` commands** — the browser client sent everything as `text`, so `/reset`
      etc. went to the LLM (and polluted history). Now `sendText()` routes `/`-prefixed input as
      a `cmd` message (first token = command, rest = args, mirroring `client.py`), and
      `ws.onmessage` handles the `cmd_reply` response (styled `.sys`). Supports `/reset`,
      `/voices [name]`, `/prompt`. Verified e2e: `/reset` → `cmd_reply "(history
      cleared)"` → `done`.
- [x] **Stage 2** — multi-client shared conversation, LLM request queue, multi-mic dedup,
      token auth. ~~mDNS discovery~~ — dropped (bookmark the URL instead). See DESIGN.md for the
      full STATUS note. Highlights: client registry + broadcast (audio to origin only), FIFO turn
      worker with `MAX_PENDING=3` → `busy`, fuzzy transcript dedup (10 s window, ratio ≥ 0.85),
      `peer` presence, `welcome`/`history` late-join sync, and **optional** `?token=` handshake
      auth (401 on mismatch) — off by default, enable with `--token`/`VOICE_TOKEN`.

## Classifier removed (2026-12) — HARD/EASY routing is gone

- [x] **Removed the per-message HARD/EASY classifier** from the hot path (`chat.classify()`
      and all its plumbing: `ENABLE_THINKING` / `ENABLE_THINKING_MODELS` / `THINK_PHRASE` /
      `_thinking_payload()` / `CLASSIFY_PROMPT*` in `chat.py`; the classify call, bridge
      phrase, `self.think` and the `/think` command in `server.py` + REPL + web hint).
      Reasoning is now **always on, low effort, server-side** on the `-call` variant
      (`--reasoning-effort low --reasoning-budget 1024 --reasoning-preserve`) — no per-request
      thinking knob exists on qwen4 anyway (its template rejects `enable_thinking`), so the
      classifier only ever decided whether a bridge phrase was spoken.
      Savings: ~80 ms/turn classifier round-trip + one less LLM dependency in the turn path.
      The retired prompt is inlined in `experiments/classify_ab.py` (the standalone
      `classifier_prompt.txt` file was removed 2026-12).
      Consequence: **no spoken bridge before the reply** (silence while the model thinks a
      little); `TOOL_PHRASE` for tool rounds is unchanged. Live check:
      `experiments/live_call_check.py`.

## High priority (affect correctness or UX in normal use)

- [x] **TTS race condition** (`tts.py`) — ~~concurrent `generate` calls~~ **Verified not a
      bug on re-read:** the real design is queue-based — `say()` only enqueues, and a single
      background thread (`_run`) does all `self._pipe(...)` synthesis sequentially, so it's
      already serialized. No code change needed. (The `set_voice` → `_voice` write is a benign
      CPython-atomic string assignment.)

- [x] **No audio feedback during tool execution** (`chat.py`) — FIXED: added `TOOL_PHRASE =
      "Let me look that up."` and an `on_tool` callback to `run_turn`, called exactly once
      before the first tool of a turn. Spoken (voice on) and printed (text log) so the silence
      during search/crawl is filled. Works in both whole-response and `--stream-tts` modes.

- [x] **Silence BETWEEN multi-step tool calls** (prompt + `chat.py`/`server.py`) — FIXED:
      prompt v14 (`#Working out loud#`) has the model say a short line before each tool round
      (what it's doing, no justification needed; parallel/batched calls fine, one line covers
      the batch; nothing for a single quick call; don't restate the plan in the answer). The
      canned `TOOL_PHRASE` is now suppressed when the model already narrated the round:
      `run_turn` calls `on_tool(spoke)` and both `chat.py`/`server.py` skip the bridge on
      `spoke=True`. `experiments/test_tool_narration.py` (mocked LLM, no GPU) passes;
      live-verified on `qwen3.8-27b-gguf` — per-round narration + parallel calls + no plan
      restatement, canned phrase never fired.
      v16 (2026-12-16): the pending question answered by live use — the `-call` model does
      NOT reliably narrate (`content: ""` + tool_calls even on v15; the MoE loses the buried
      prose rule). So: (a) prompt v16 rewrote `#Working out loud#` as short imperatives and
      added the rule to the closing "Remember:" line (recency slot); (b) the canned bridge
      now fires on EVERY non-narrated tool round, not just the first — `on_tool(spoke, phrase)`
      with rotating `TOOL_PHRASES` — so model narration is a bonus and the bridge is the
      backstop. Mocked cases 0–6 pass. Live result: bridge phrases only — the model
      narrates in `reasoning_content` (invisible) and its `content` stays empty; the
      `-call` server runs `--reasoning-budget 1024 --reasoning-effort low --reasoning-preserve`.
      v17 (2026-12-16, from the model's own meta-diagnosis): the working line is now
      explicitly IN THE REPLY ("the user can only hear your reply — a line that lives
      only in your thinking is silent to them"), unconditional ("including calls batched
      together"), and EXEMPT from the brevity rules ("does not count against the length
      limit; the brevity rules apply to your final answer"). We do NOT try to change how
      it reasons (best practice) — only where the spoken line must land.

- [x] **Silence after an EMPTY tool result** (prompt v15 + `chat.py`) — FIXED: live chat
      (2026-12-15) on `qwen4-35b-a3b-gguf-call` repro'd it: the model narrated before the
      crawl, the crawl came back empty, and the model ended the turn with no content → total
      silence (user had to ask "what was your last response?"). The model's own diagnosis,
      adopted as the fix: make narration an explicit check before EVERY call, say empty
      results out loud, and cap it so it doesn't become running commentary. Two layers:
      (1) prompt v15 (`#Working out loud#`): one short line before any tool call (the v14
      "single quick call" exception is gone); an empty/error result is stated in one line,
      then another source or an answer with what's on hand; a turn never ends without a line
      for the user. (2) `chat.py` safety net: if `run_turn` ends with no text (empty final
      round, or cap reached with an empty last round) it speaks `EMPTY_REPLY` ("I couldn't
      get anything from that.") through the same on_token/on_sentence path — silence is
      never returned to the caller. `experiments/test_tool_narration.py` cases 4–5 (mocked)
      cover both paths; cases 0–3 unchanged.

- [ ] **Unbounded context** (`chat.py`) — `messages` has no context-window management. A long
      session will exceed the model's window; llama-swap will truncate or error.
      *Fix:* track token count (approx `len(text)//4` or from `usage`); when over a threshold
      (~80% of window), summarize or drop the oldest turns.

- [x] **`faster-whisper` missing from requirements.txt** — FIXED: added
      `faster-whisper==1.2.1` (version pinned from the working `.venv`) to the Voice section.

## Weather tool (added 2026-12)

- [x] **`get_weather` implemented** (`tools.py`) — Open-Meteo, hardcoded Rochester MN,
      natural-language date resolution (ISO / relative / weekday), 16-day range support,
      WMO-code → spoken-phrase mapping, graceful error dict. `system_prompt.txt` updated
      to 3 tools. All paths verified through `dispatch()`.
- [x] **Forecast accuracy vs Google/NWS** — **Verified accurate.** The tool now requests
      `models=ncep_nbm_conus` (the NOAA National Blend of Models = the same blend NWS/Google
      serve in the US), with a fallback to the auto best-match model if NBM is unavailable
      (it's CONUS-only). Temps match NWS daytime highs within 1-3°F; precip tracks NWS
      (Dec 12: 14% = 14% exact). The earlier "10-15° off + spurious precip" report was a
      bug in the *reference data*: NWS `periods` returns day + night entries, and the
      "highs" I'd compared against were actually the **nighttime lows** (29/31/26/35/26/24/23),
      creating a phantom gap vs Open-Meteo's **highs**. Not a location or model issue.

      *Open-Meteo model naming (for reference):* `ncep_nbm_conus`, `ncep_rrfs_conus` (84h only),
      `ncep_hrrr_conus`, `ncep_gfs_seamless`. NAM (`nam_seamless`) is discontinued (end of
      Nov 2026) — that's why the earlier `nam_seamless`/`hrrr_seamless` guesses failed.
- [x] **Beyond-horizon dates crashed / misreported** (`tools.py`) — NBM CONUS returns `null`
      for days beyond ~10 days out, and `round(None)` crashed → the tool errored → the model
      told the user the date was "out of range" (it wasn't a model bug; gemma called the tool
      correctly, it just got handed an error). Fixes: (1) handle nulls per-day and report the
      *actual* data horizon (e.g. "the model's data currently ends 2026-12-19"); (2) the
      forecast-horizon clamp was measured from `start_date` instead of today — fixed. Tool
      description now says "~10 days ahead (model-dependent)" instead of "16 days." Verified
      through `chat.run_turn()`: a follow-up "Dec 21st" now answers "the data only goes as far
      as December 19th right now." Also caught a latent decorator-placement bug: helpers
      inserted between `@tool(...)` and `def get_weather` re-targeted the decorator onto the
      first helper (so `dispatch` called the helper, not `get_weather`) — helpers now sit
      *above* the decorator.

## Morning briefing (added 2026-12)

- [x] **`morning_briefing` composite tool** (`tools.py`) — one call returns today's +
      tomorrow's weather (reuses `get_weather("today", "tomorrow")`) and top news
      (`fetch_news()`), fetched in parallel via `ThreadPoolExecutor`. For "briefing /
      what's up / what's going on today" — saves an LLM round-trip + a bridge phrase vs
      two separate calls. No new data sources; the tool description tells the model to
      summarize into a spoken pattern (weather first, then the biggest stories, one line
      each). Live-verified on `qwen3.8-27b-gguf` (resident model, no swap): "what's up
      this morning?" and "give me a quick morning briefing" both fire it (5–6 s
      end-to-end, clean spoken summaries); negative control "what time is it?" →
      `get_time` (no over-triggering). Dispatch-level: 0.3 s wall, both sides populated.
      **Pending:** listening test on `qwen4-35b-a3b-gguf-call` (summary length there is
      unvalidated — same caveat as tool narration). Extensible: calendar/reminders are
      the natural next sections to fold in.
- [x] **Google News RSS intermittently returns empty** (user-reported: `"google": []`
      in briefing output). Root cause: `_rss_headlines` made one attempt and a 200-with-
      zero-`<item>`s (a known Google flake), 429, or timeout silently became `[]` —
      no retry, and the empty case never even added the failure `note`. Fixed in
      `tools.py`: a failed *or empty* fetch is retried once (1 s delay, 10 s timeout per
      attempt; parallelism unchanged), and a still-failing source raises so `fetch_news`
      degrades it to a note ("google feed failed: feed returned no items") instead of a
      silent `[]` — the model can now say what's missing. Healthy path unchanged (0.34 s,
      5+5 items); mocked tests cover empty→success, always-empty→raise, timeout→success,
      429→raise, and per-source degradation. **Server restart needed** to pick up the fix.

## Found during live testing (2026-12)

- [x] **Crash after `/voices`: `'list' object has no attribute 'stream_tts'`** (`chat.py`) —
      the `/voices` handler did `args = user.split(maxsplit=1)`, clobbering the argparse
      Namespace `args` with a list. The next turn then hit `args.stream_tts` / `args.mic` and
      crashed. **FIXED:** renamed the local to `parts`. Only one `args =` remains (the
      `parse_args()`).

## VAD + barge-in (hands-free voice input)

- [x] **VAD landscape researched** (README: *Voice activity detection (VAD landscape, 2026)*).
      Silero VAD v6 picked (MIT, ~2 MB, clean `pip install silero-vad` — venv already has
      `torch` + `onnxruntime`, no compile; AUC 0.97 vs WebRTC 0.73). Barge-in reframed as the
      three hard sub-problems (AEC / turn-taking / stop-fast); self-echo is the real risk,
      not VAD accuracy. Endpointing params + AEC options documented.
- [x] **Phase 1 — hands-free capture (keep `!` as fallback, still half-duplex).** Done (2026-12):
      `vad.py` (Silero VAD v6 ONNX + endpointing state machine: trailing-silence 700 ms,
      min-speech 250 ms, max-utterance 15 s, 200 ms pre-roll) behind a new `chunk` wire
      message; the server runs one lazy `VadGate` per connection. Clients stream the mic
      (`client.py --mic` continuous monitor; `web/index.html` 👂 toggle), gated half-duplex
      while own TTS plays / own turn is in flight. Self-echo guard drops mic-heard assistant
      audio (`deduped reason=echo`, word containment vs last spoken turn). Verified mic-free:
      `experiments/test_vad.py` (4/4) + `experiments/test_handsfree_e2e.py` (streamed TTS
      speech → STT → tool → reply; echo of the assistant's own utterance dropped).
      **Remaining: re-tune params by ear on real mic audio.**
- [x] **Phase 2 — barge-in (full-duplex).** Done (2026-12): cancel path is live —
      `chat.run_turn()`/`stream_reply()` poll a zero-arg `cancel` predicate (between SSE
      deltas and between tool dispatches) and return the PARTIAL text instead of raising;
      `server.py` `tts_worker` drops unsent sentences (checked before and after synthesis);
      `{"type":"stop"}` cancels the in-flight turn and `{"type":"interrupted"}` tells clients
      to flush queued audio (followed by `done`); web client gained a ⏹ stop button;
      any genuine (non-echo) utterance during a turn auto-barges-in. **AEC is browser-based**
      (`getUserMedia` `echoCancellation` on the mic) rather than the planned Option B
      (reference-signal subtraction) / Option C (WebRTC APM) — the mic stays live during
      generation + playback and the server's self-echo guard does the rest. Verified:
      `experiments/test_bargein_e2e.py` (voice barge-in + explicit stop + recovery turn).
      **Client-side barge-in (2026-12):** the server-side turn can end while the client is
      still playing (TTS sends faster than realtime), so a follow-up turn starts with no
      `interrupted` — both clients now flush queued audio on a `user` echo for their own new
      turn (`web/index.html` `stopPlayback()`, `client.py` `player.flush()`); tests:
      `experiments/test_web_bargein.js` + `experiments/test_client_bargein.py`.
      **Remaining: re-tune endpointing params by ear on real mic audio** — especially the
      barge-in false-trigger rate with AEC on (the self-echo diagnostic note above still
      stands if double-talk proves rough).
      **Deferred (2026-12, deliberate): backchannel/interruption classifier.** A barge-in
      gate (heuristic backchannel list, or cancel-then-classify on the transcript) was
      designed but NOT built — decision: run as-is and measure first. Observation path:
      `grep '\[barge-in\]'` the server log after real use; false triggers show up as the
      transcript that cancelled the turn (backchannels / TV / room speech). Build the gate
      only if that log shows real false-trigger frequency. Constraint if it's ever built:
      the classifier can't gate the cancel itself — an LLM classifier would hit the same
      single-slot llama-swap model that's busy streaming the in-flight turn, so it must
      run AFTER the cancel (or be a non-LLM heuristic).

## Wake word (added 2026-12)

- [x] **Wake-word gating for hands-free mode — implemented (STT-based, `wake.py`).**
      "hey <name>" (default *betty*) fuzzy-matched against the STT transcript; positional rule
      (name must start the utterance or follow a lead-in) is the false-positive guard — fuzzy
      ratio alone can't tell *petty* from *bedty*. Hands-free utterances only reach the LLM with
      a wake phrase or inside a per-client follow-up window (default 10 s, re-armed per
      utterance, hard-capped 60 s); wake phrase stripped before the LLM. Wake-only → "Yes?"
      earcon + window opens (+ echo guard). Barge-in gated: mid-turn, only wake/window speech
      cancels. Typed text + `!`/🎤 PTT bypass. Flags: `--wake-name`, `--wake-aliases`,
      `--followup-seconds`, `--no-wake`. Web client renders `(ignored, no wake phrase: …)`.
      Mic-free test: `experiments/test_wake_gating.py` (14 scenarios, mocked STT/TTS/LLM).
- [x] **E2E verified against a live server (2026-12).** `test_handsfree_e2e.py` (non-addressed →
      `ignored`; wake-prefixed → full turn with phrase stripped; self-echo still dropped; client
      playback_start/playback_done keep the gate open and re-anchor the window) and
      `test_bargein_e2e.py` (wake-prefixed A; bare B barges in via the follow-up window) both
      pass. Harnesses updated for the wake default + made TLS-aware (server.py defaults to
      `wss://` self-signed; they try `wss://` unverified, fall back to `ws://`).
- [x] **Playback-anchored follow-up window (2026-12).** The window used to open when the
      server finished SENDING the reply — but TTS sends faster than realtime, so on long
      replies the window expired while the user was still listening. Now the gate is open
      while (a) the client reports `playback_start`…`playback_done` (`client.playing`),
      (b) the client's own turn is in flight (LLM/TTS running), or (c) the timed window is
      open; `playback_done` re-opens a FRESH window (60 s hard cap still applies), so a
      follow-up right after the last chunk is heard gets through. Server: `Client.playing`,
      `Brain.on_playback()`, `_turn_in_flight_for()`; clients: web `sendMsg({type:
      "playback_start"|"playback_done"})` on first-source-start / queue-drain (incl. barge-in
      flush), terminal `Player.on_start`/`on_idle` callbacks. Tests: `test_wake_gating.py`
      scenarios 12–14, `test_playback_ws.py` (real `handle_client` + fake socket),
      `test_web_bargein.js` scenario 5, `test_client_bargein.py` Player callbacks, and a new
      section in `test_handsfree_e2e.py` (live, not yet run — needs VRAM headroom for TTS).
- [ ] **Real-mic validation of the wake path.** Parakeet heard clean TTS "Hey Betty" as
      "Hey **Baddie**" (wake-only case) — alias `baddie` covers it, but real-mic mis-hearings
      are unmeasured. Run with the server log on (`grep '\[wake\]'`) during normal use; add
      frequent mis-hearings to `--wake-aliases`. Pairs with the pending parakeet listening test
      (STT section above).
- [ ] **Tune `--followup-seconds` / `WAKE_HARD_CAP` by use.** 10 s default is a guess; too
      short → users repeat "hey betty" constantly, too long → room speech leaks in. The
      `[wake] ignored` log lines are the tuning signal. (The window is now anchored to
      playback end, so this is the gap AFTER the audio stops sounding — the pre-playback
      part of the old window is gone.)
- [ ] **Optional: openWakeWord always-on pre-filter.** Only if noise-induced false wakes show
      up in the log (would need custom training for "Betty" — openWakeWord/Porcupine ship
      fixed phrases). Decision deliberately deferred; STT gating is the cheap 80%.
- [ ] **Optional: `{"type":"wake"}` event** for a web UI "listening" indicator (earcon currently
      has no distinct event type; client just hears "Yes?").

## Research backlog (from Reddit survey, 2026-12 — see RESEARCH.md)

- [x] **Parakeet TDT 0.6B v3 STT backend** — done 2026-12 via **onnx-asr** (ONNX int8, CPU),
      *not* NeMo. The old caveat ("NeMo on CPU int8 is slower than faster-whisper — only worth it
      on GPU") does **not** apply to the ONNX runtime: on this box parakeet measures ~0.14 s per
      utterance vs faster-whisper turbo ~2.25 s on the same 10 real mic clips (**16x faster**),
      ~0.67 GB, loads in ~1 s, zero VRAM. `stt.py` default is now `STT_MODEL=parakeet`;
      `STT_MODEL=turbo` falls back to whisper. `onnx-asr==0.13.0` added to requirements.txt.
      See the quality caveat below before trusting it in production.
- [x] **Parakeet quality validation (listening test)** — done 2026-12: listened to the 10
      `stt_dump/` clips; the "hallucinations" tracked the cutoffs — those recordings were made
      before the `record_ptt` trailing-silence fix (1.5 s trim + ~300 ms tail pad), so the model
      was guessing clipped words. Parakeet has since been the daily default with no issues.
      **Decision: parakeet stays (and is now the only backend — faster-whisper removed 2026-12).**
      The `stt_dump/` corpus is stale (cut-off recordings); re-record fresh if a future STT A/B
      needs a real-mic baseline.
- [x] ~~**Small-model classifier offload**~~ — **moot (2026-12): the HARD/EASY classifier was
      removed entirely** (reasoning is always-on low-effort on the `-call` model; there is no
      per-message routing left to offload).
- [ ] **Dynamic tool scoping** — 4 tools always in schema; expose only the relevant 1–2 per turn
      (community: helps small models most). A small routing model could pick the subset.
- [ ] **Gemma 4 E4B native-audio probe** — E4B accepts audio input directly; could replace
      VAD→Whisper→LLM for short commands. Probe as an experiment (style of `gemma_ab.py`),
      not a rewrite.
- [ ] **Omnivoice TTS** — only if voice cloning is wanted; additive behind the `Synthesizer`
      interface. (Breeze TTS 2 backend added 2026-12 already covers cloning + voice design —
      see below; Omnivoice only if a specifically better cloned voice is wanted.)

## Breeze TTS 2 backend (added 2026-12)

- [x] **Integration** — `tts.py` `BreezeSynthesizer`/`BreezeSpeaker` (HTTP clients for
      breeze-server, same interface as the Kokoro classes); `--tts-backend breeze` on
      `server.py` + `chat.py`; `run-breeze-server.sh` (q4_k-dd2, Vulkan, port 8137).
      Model + runtime live in `~/models/breeze-tts-2/` (HoppouAI/Breeze-TTS-2.cpp
      q4_k-dd2 GGUF + v0.1.7 prebuilt binaries; q8_0 kept as the quality reference —
      A/B'd 2026-12, no audible difference, q4 saves ~1.3GB VRAM). The bundled reference clip auto-registers as
      saved voice `default` (persisted in `~/models/breeze-tts-2/voices/`). Smoke-tested
      end-to-end on CPU 2026-12-14: health, registration, clone synth, voice-design
      synth, server boot. Test audio: `experiments/data/breeze/`.
- [ ] **Listening test** — A/B Breeze vs Kokoro on real assistant replies, then pick the
      default backend. Samples in `experiments/data/breeze/`; ad-hoc CLI: `~/models/breeze-tts-2/bin/breeze-cli`.
      Also: `experiments/breeze_direction.py --instruction "..." --text "..."` for A/B'ing
      stage/delivery instructions (the `instruction` field = delivery direction when sent with
      `voice_id`; `--cfg-scale` >1 pushes harder toward it, harsh past ~2; outputs to
      `experiments/data/breeze/`).
- [ ] **Cross-sentence prosody consistency** — per-sentence HTTP requests are independent
      generations, so tone/volume drifted between sentences (open-cascade sounded more
      consistent: its `BANDS` prompt shaping keeps turns to 1–2 short sentences, and it
      runs the maker's bf16 PyTorch runtime, not the cpp port). Implemented
      `server.py --tts-mode {auto,sentence,turn}` (2026-12), then the WS session API
      (`~/models/breeze-tts-2/bin/docs/websocket.md`) became `--tts-mode stream` and the
      default — feed the LLM stream as it arrives, session keeps continuity. `auto`/`turn`
      removed in the 2026-12 simplification (stream + sentence remain). **Pending:** live
      listening test with breeze-server up (needs LLM evicted). Also worth measuring:
      per-sentence RMS/pitch drift (extend `experiments/`).
- [ ] **VRAM coexistence** — q4_k-dd2 needs ~3GB (q8_0 was ~4.3GB) and stays resident
      (v0.1.7 has no idle-unload); the voice LLM holds ~12–14GB of the 16GB GPU. Options: run breeze
      with `--cpu` (~0.35× realtime, works now), evict the LLM before speaking
      (llama-swap globalTTL / manual stop), or wrap requests in an eviction hook.
      Decide + document; `--te-cpu` saves ~1GB video memory if it ever gets close.
- [ ] **Audio cues (vocal-event tags)** — system prompt v18 (2026-12) tells the model to
      emit Breeze's English audio tags (9 curated: laughs/chuckles/sighs/gasps/snorts/yawns/
      whispers/pause/clears throat) with a "at most one per reply, never on factual answers"
      policy; `tts.py strip_audio_tags()` strips them on the Kokoro paths only. Smoke-tested
      on qwen3.8-27b-gguf (correct tag choice, clean factual answers, no model swap). **Pending:**
      listening test with breeze-server up — does Breeze actually vocalize them at mika, and do
      they sound natural mid-stream? Tags only render on the Breeze backend.
- [ ] **GPU latency** — measure time-to-first-audio + realtime factor on the 5070 Ti
      (upstream claims ~2× realtime on a 3060, <150ms first audio); CPU numbers don't
      transfer. Needs the LLM evicted (see above).
- [ ] **Auto-start breeze-server** — `server.py --tts-backend breeze` currently hard-fails
      with a clear error if breeze-server isn't running (hit this in practice 2026-12-14).
      Option: spawn `run-breeze-server.sh` from `Brain.__init__` (or a small supervisor)
      when the port is closed — but only after the VRAM strategy above is decided, since
      auto-spawning a 4.3GB model process next to a resident LLM is exactly the contention
      case.

## Search tool (recency / recall)

- [x] **`web_search` only showed top 3 of ~91 results** (`tools.py`) — the good hits
      (CBS, FOX 7, BBC) were sitting at positions 5-12 and got dropped; the top 3 were often
      junk (Wikipedia "2026", NYT 2010). **FIXED:** `SEARCH_MAX_RESULTS = 10` (was a hardcoded
      `[:3]`). ~770 tokens for 10 results — small.
- [x] **No freshness control** — "recent"/"latest" queries returned stale "live" pages
      (e.g. Nov 3 "live" results when it was Dec 8). **FIXED:** added optional `time_range`
      param (day/week/month/year) passed to SearXNG. `time_range=month` on the Texas midterm
      query surfaces "The Texas Midterm Election Results are..." / "List of key winners"
      (final-results pages) instead of live pages. System prompt nudges the model to set it
      for recency questions. SearXNG also returns a per-result `publishedDate` if finer
      control is ever needed.

## Medium (edge cases, silent failures, minor UX)

- [x] ~~**`classify()` has no retry, 15s timeout**~~ — **moot (2026-12): `classify()` removed
      with the classifier.**

- [x] ~~**`/think` is one-way**~~ — **moot (2026-12): `/think` removed with the classifier.**

- [ ] **Date injected once at startup** (`chat.py`) — `build_system()` runs at startup; the
      injected date goes stale if the session crosses midnight.
      *Fix:* re-inject the date each turn, or check if it changed.

- [ ] **6-tool-call cap silently drops the 7th** (`chat.py`) — if the model makes 7+ tool
      calls in one turn, the 7th is lost with no signal.
      *Fix:* speak or print a note when the cap is hit.

- [x] ~~**`transcribe()` ignores its `sr` parameter**~~ — **moot: the `sr` parameter no
      longer exists** (`transcribe(audio, size, normalize)`; inputs are 16 kHz by convention,
      `load_wav` resamples files to `TARGET_SR`).

- [ ] **`--prompt` file missing → crash** (`chat.py`) — `open(args.prompt).read()` raises
      `FileNotFoundError` with no friendly message.
      *Fix:* catch and print a clear error.

- [ ] **TTS background thread is a daemon** (`tts.py`) — on Ctrl+C the thread is killed and
      queued sentences are lost; the last sentence of a turn can be cut off on exit.
      *Fix:* call `tts.stop()` (joins the thread) on clean exit.

- [ ] **`web_search` truncates to top-5 / 300 chars** (`tools.py`) — the model can't get more
      context from a search result without crawling; can force an unnecessary `web_crawl`.
      *Fix:* consider returning more chars or a `--max-results` knob.

- [ ] **`web_crawl` uses `only_main_content=True`** (`tools.py`) — sidebar/related content is
      dropped; some pages have the answer in a sidebar.
      *Fix:* make it a parameter, or default to False.

- [ ] **`!` PTT may record from the wrong device** (`chat.py`) — `record_ptt(None)` opens the
      system default, which may not be the headset. `--mic-device` fixes it, but the default
      can be wrong.
      *Fix:* document the default device clearly, or probe for the headset.

## Low (maintainability, consistency, latent bugs)

- [ ] **Duplicated streaming logic across ~8 scripts** — `bench.py`, `edge_cases.py`,
      `model_ab.py`, `prompt_ab.py`, `reasoning_ab.py`, `classify_ab.py`, `wobble_ab.py`,
      `gemma_ab.py`, `tool_reliability.py` each have their own `chat_stream`/`ask`/`call`
      with slightly different signatures (some return ttft, some retry on 5xx, one uses
      `urllib`).
      *Fix:* extract a shared `llm_client.py` with a single `stream_chat()` + `ask()`.

- [ ] **Hardcoded `BASE` URL and model names in every script** — `http://localhost:8001/v1`
      and `gemma4-12b-gguf` appear in ~10 files.
      *Fix:* shared config (env var or `config.py`).

- [x] ~~**`classify_ab.py` duplicates `chat.py`'s `classify()` logic**~~ — **moot (2026-12):
      `chat.classify()` is gone; the harness keeps its own copy for history/re-runs.**

- [ ] **`verbosity_probe.py` uses `urllib.request`** while every other script uses `requests`;
      the `urllib` path doesn't handle 5xx retries.
      *Fix:* switch to `requests` for consistency.

- [ ] **`gemma_ab.py` imports from `model_ab.py` and `wobble_ab.py`** — fragile if those files
      are renamed/moved.
      *Fix:* move shared fixtures (KNOWLEDGE, QUESTIONS, markers) to a shared module.

- [ ] **`statistics.mean` on an empty list → `ZeroDivisionError`** — in `prompt_ab.py`,
      `model_ab.py`, etc., if a category has zero samples.
      *Fix:* guard with `if rs else 0` or a safe-mean helper.

- [ ] **`random.shuffle` without a seed** (`prosody_tune.py`, `judge_streaming.py`) — results
      are non-reproducible.
      *Fix:* accept a `--seed` argument.

- [ ] **`tool_reliability.py` 5-tool-call cap (vs chat.py's 6)** — inconsistent, silently drops
      the 6th.
      *Fix:* match chat.py's cap and announce when hit.

- [ ] **`model_ab.py` `correct()` false-negative risk** — marks an answer wrong if it contains
      both a `good` and a `bad` string (e.g. "not Paris, it's London").
      *Fix:* consider ordering or negation-aware matching.

- [ ] **No package structure** — all files are flat; `from model_ab import ...` only works
      because they're in the same directory. Fine now, but fragile for tests/reuse.
      *Fix:* optional — add `__init__.py` / package layout if tests are added.

- [ ] **requirements.txt comment slightly misleading** — `requests` is listed under "Core"
      (system python3) but `chat.py`/`tools.py` in the venv also use it. Not a bug, but the
      sectioning is confusing.
      *Fix:* clarify the comment or move `requests` to a shared section.
