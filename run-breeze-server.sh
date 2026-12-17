#!/usr/bin/env bash
# breeze-server for the voice assistant — Breeze TTS 2 (q4_k-dd2, Vulkan backend).
#
# The voice assistant talks to this over HTTP (tts.py BreezeSynthesizer,
# default http://127.0.0.1:8137). Start it before `server.py --tts-backend breeze`.
#
# VRAM note: the q4_k-dd2 model needs ~3GB of VRAM (q8_0 was ~4.3GB) and stays
# resident until the process exits (v0.1.7 has no idle-unload flag). The voice
# LLM (llama-swap) usually holds most of the 16GB, so on a busy GPU
# breeze-server may fail to load (503) — either pass --cpu, or evict the LLM
# first (llama-swap evicts idle models after globalTTL, or stop it manually).
# Quality: q4_k-dd2 was A/B'd against q8_0 (2026-12) — no audible difference on
# the mika voice; it's also the fastest quant on the CPU fallback path.
set -euo pipefail

DIR="${BREEZE_DIR:-$HOME/models/breeze-tts-2}"
BIN="$DIR/bin/breeze-server"
MODEL="$DIR/breeze-tts-2-q8_0.gguf"
VOICES="$DIR/voices"

if [[ ! -x "$BIN" ]]; then
  echo "breeze-server not found at $BIN — see voice-assistant/TODO.md (Breeze TTS 2)" >&2
  exit 1
fi

exec "$BIN" "$MODEL" \
  --host 127.0.0.1 --port "${BREEZE_PORT:-8137}" \
  --voices-dir "$VOICES" \
  "$@"
