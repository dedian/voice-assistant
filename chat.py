#!/usr/bin/env python3
"""Interactive chat REPL against the local LLM.

Multi-turn, streams tokens to stdout as they arrive.
Add --voice for Kokoro TTS. Default: whole-response synthesis (better cross-sentence
prosody, judged 15-0 over per-sentence streaming — see ab_streaming.py). Pass
--stream-tts to synthesize per sentence as the LLM streams instead.

Commands: /quit (exit), /reset (clear conversation), /prompt (show system prompt).
With --mic: type ! and Enter to speak a message instead of typing (push-to-talk).
Tools (see tools.py): the model can call registered functions mid-turn; results are
fed back so it phrases them for speech. Currently: get_time (date/time, any timezone).
"""
import argparse
import json
import sys
from datetime import date

import requests

import tools

BASE = "http://localhost:8001/v1"
MODEL = "qwen4-35b-a3b-gguf-voice"  # one model for everything; the -call variant reasons always
                                    # at low effort, set server-side (--reasoning-effort low)
# Canned bridge phrases, spoken (voice on) / printed (voice off) before a tool
# round the model didn't narrate — one per non-narrated round, rotating so a
# long tool turn doesn't sound like a stuck record. The model's own narration
# (prompt v15+) suppresses the bridge for that round; the bridge is the
# backstop, not the main voice.
TOOL_PHRASES = ["Let me look that up.", "One more check.", "Let me dig a bit deeper."]
TOOL_PHRASE = TOOL_PHRASES[0]  # back-compat name
EMPTY_REPLY = "I couldn't get anything from that."  # spoken when a turn ends with no text
SYSTEM_PROMPT_FILE = "system_prompt.txt"
MAX_TOOL_ROUNDS = 5  # tool-call loop cap: a model that keeps calling tools
                     # (or a tool that keeps failing) can't loop forever


def build_system(base: str) -> str:
    """Append the current date so the model can answer date questions."""
    today = date.today().strftime("%A, %B %d, %Y")
    return f"{base}\n\nToday is {today}."


def _post_chat(messages):
    payload = {"model": MODEL,
               "messages": messages, "temperature": 0.3}
    if tools.TOOLS:
        payload["tools"] = tools.tools_schema()
    return requests.post(f"{BASE}/chat/completions", json=payload, stream=True, timeout=120)


def _iter_deltas(r):
    """Yield (delta, finish_reason) per chunk.

    Handles BOTH SSE streaming (data: lines carrying delta) and the non-streaming
    JSON body llama-swap sometimes returns while swapping models (a single object
    carrying message). Either way we get tool_calls and/or content.
    """
    for line in r.iter_lines():
        if not line:
            continue
        line = line.decode()
        if line.startswith("data: "):
            line = line[6:]
        if line.strip() == "[DONE]":
            break
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            yield delta, choice.get("finish_reason")


_SENT_END = (". ", "! ", "? ", ".\n", "!\n", "?\n")


def _flush(buf, on_sentence):
    """Call on_sentence for each complete sentence in buf; return leftover partial."""
    if not on_sentence:
        return buf
    text = "".join(buf)
    while True:
        idx = -1
        for term in _SENT_END:
            i = text.find(term)
            if i != -1 and (idx == -1 or i < idx):
                idx = i
        if idx == -1:
            break
        sentence = text[: idx + 1].strip()
        buf = [text[idx + 2:]]
        text = "".join(buf)
        if sentence:
            on_sentence(sentence)
    return buf


def run_turn(messages, on_sentence=None, on_tool=None, on_token=None, cancel=None):
    """One user turn: model may call tools (looped), then speaks a final answer.

    on_token, if given, is called with each content delta as it arrives (the
    networked server uses this to stream text to a client; the REPL passes None).

    cancel, if given, is a zero-arg predicate polled between deltas / tool calls.
    When it returns True the turn is aborted (barge-in / stop): the in-flight SSE
    stream is closed and the reply text generated SO FAR is returned, so the caller
    can keep the partial as the assistant's turn. Returns None if nothing was
    generated yet.

    Returns the spoken reply text. Tool results are fed back to the model as tool
    messages so it can phrase them for speech; raw data is never shown to the user.
    on_tool, if given, is called once per tool round with (spoke, phrase): whether
    the model already spoke that round, and the canned bridge phrase to speak if
    it didn't. The bridge keeps the user from sitting in silence while a
    search/crawl takes several seconds.
    """
    def _cancelled():
        return cancel is not None and cancel()

    use_tools = bool(tools.TOOLS)
    last_content: list[str] = []   # content of the most recent round (cap fallback)
    for _round in range(MAX_TOOL_ROUNDS):
        if _cancelled():
            return None
        if not use_tools:
            return stream_reply(messages, on_sentence=on_sentence, on_token=on_token,
                                cancel=cancel)
        r = _post_chat(messages)
        r.raise_for_status()
        tool_calls, content, buf = [], [], []
        last_content = content
        try:
            for delta, _ in _iter_deltas(r):
                if _cancelled():
                    break
                for tc in delta.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    idx = tc.get("index")
                    if idx is not None:
                        # OpenAI streaming: the index identifies which tool call
                        # this fragment belongs to.
                        i = idx
                        while len(tool_calls) <= i:
                            tool_calls.append({"id": None, "type": "function",
                                               "function": {"name": "", "arguments": ""}})
                    elif tc.get("id"):
                        # A tool call carrying an id but no index is a NEW call, not
                        # a continuation. llama-swap's non-streaming body returns the
                        # whole tool_calls array at once with no index field; keying
                        # on index (defaulting to 0) would merge every parallel call
                        # into one slot and concatenate their names/arguments.
                        tool_calls.append({"id": None, "type": "function",
                                           "function": {"name": "", "arguments": ""}})
                        i = len(tool_calls) - 1
                    else:
                        # Streaming continuation fragment (arguments only, no
                        # id/index): append to the most recent slot.
                        if not tool_calls:
                            tool_calls.append({"id": None, "type": "function",
                                               "function": {"name": "", "arguments": ""}})
                        i = len(tool_calls) - 1
                    slot = tool_calls[i]
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    if fn.get("name"):
                        slot["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["function"]["arguments"] += fn["arguments"]
                c = delta.get("content")
                if c:
                    content.append(c)
                    print(c, end="", flush=True)
                    if on_token:
                        on_token(c)
                    buf.append(c)
                    buf = _flush(buf, on_sentence)
        finally:
            r.close()  # release the SSE connection (early exit or normal end)
        if _cancelled():
            # Barge-in / stop: keep whatever was generated so far.
            return "".join(content).strip() or None
        text = "".join(content).strip()
        real_calls = [tc for tc in tool_calls if tc["function"]["name"]]
        if not real_calls:
            tail = "".join(buf).strip()
            if on_sentence and tail:
                on_sentence(tail)
            if not text:
                # A turn that ends with no text is dead air (typically a tool
                # came back empty and the model had nothing left to say). Speak
                # the fallback instead of returning silence.
                if on_token:
                    on_token(EMPTY_REPLY)
                if on_sentence:
                    on_sentence(EMPTY_REPLY)
                print(EMPTY_REPLY, end="", flush=True)
                text = EMPTY_REPLY
            print()
            return text
        # Model wants to call a tool: record the assistant turn, run tools, feed
        # results back. First speak whatever narration is left in buf — a line
        # like "Let me check that." usually ends in "." with no trailing space,
        # so _flush never saw a sentence terminator and it would otherwise be
        # silently dropped. Then, if the model didn't narrate this round, speak
        # the canned bridge so the user isn't left in silence — every
        # non-narrated round, not just the first (a 5-round tool turn is mostly
        # silence otherwise).
        tail = "".join(buf).strip()
        if on_sentence and tail:
            on_sentence(tail)
        if on_tool:
            on_tool(bool(text), TOOL_PHRASES[_round % len(TOOL_PHRASES)])
        messages.append({"role": "assistant", "content": None, "tool_calls": real_calls})
        for n, tc in enumerate(real_calls):
            if _cancelled():
                # Keep history spec-valid: every tool_call needs a matching
                # tool response. Fill the un-run calls with a cancel marker
                # instead of leaving orphaned tool_calls in the message list.
                for pending in real_calls[n:]:
                    messages.append({"role": "tool",
                                     "tool_call_id": pending["id"],
                                     "content": json.dumps({"error": "cancelled"})})
                return "".join(content).strip() or None
            name = tc["function"]["name"]
            print(f"  [tool: {name} {tc['function']['arguments']}] ", end="", flush=True)
            result, err = tools.dispatch(tc)
            if err:
                out = json.dumps({"error": err})
                print("error")
            else:
                out = json.dumps(result)
                print(out)
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out})
        # Loop back: ask the model again with the tool result in context, so it can
        # phrase the answer for speech. (Parallel tool calls may arrive as one
        # non-streaming chunk with no index field; the accumulator above keeps
        # each id-bearing call in its own slot.)
    # Tool-round cap reached (a looping model kept calling tools): end the turn
    # with whatever was generated last rather than burning the GPU forever.
    print(f"[chat] tool-round cap ({MAX_TOOL_ROUNDS}) reached; ending turn", flush=True)
    text = "".join(last_content).strip()
    if not text:
        if on_token:
            on_token(EMPTY_REPLY)
        if on_sentence:
            on_sentence(EMPTY_REPLY)
        print(EMPTY_REPLY, end="", flush=True)
        text = EMPTY_REPLY
    return text


def stream_reply(messages, on_sentence=None, on_token=None, cancel=None):
    """Stream a reply. Prints tokens as they arrive; calls on_sentence(text) per sentence.
    on_token, if given, is called with each content delta (for networked streaming).
    cancel, if given, is a zero-arg predicate polled between deltas; when True the
    stream is closed early and the partial reply generated so far is returned."""
    def _cancelled():
        return cancel is not None and cancel()

    r = _post_chat(messages)
    r.raise_for_status()
    full, buf = [], []
    try:
        for delta, _ in _iter_deltas(r):
            if _cancelled():
                break
            content = delta.get("content")
            if content:
                full.append(content)
                print(content, end="", flush=True)
                if on_token:
                    on_token(content)
                buf = _flush([content] + buf, on_sentence)
    finally:
        r.close()  # release the SSE connection (early exit or normal end)
    if _cancelled():
        return "".join(full)  # partial reply on barge-in / stop
    tail = "".join(buf).strip()
    if on_sentence and tail:
        on_sentence(tail)
    print()
    return "".join(full)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", action="store_true", help="speak replies with Kokoro TTS")
    parser.add_argument("--tts-voice", default="af_heart")
    parser.add_argument("--tts-device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="TTS device: auto = GPU if >=4GB VRAM free, else CPU")
    parser.add_argument("--tts-backend", default="kokoro", choices=["kokoro", "breeze"],
                        help="Kokoro in-process, or Breeze TTS 2 via breeze-server")
    parser.add_argument("--breeze-url", default=None,
                        help="breeze-server base URL (default: tts.BREEZE_URL)")
    parser.add_argument("--stream-tts", action="store_true",
                        help="synthesize per sentence as the LLM streams (default: whole response, better prosody)")
    parser.add_argument("--mic", action="store_true",
                        help="push-to-talk: type ! to speak a message (faster-whisper STT)")
    parser.add_argument("--mic-device", type=int, default=13,
                        help="input device index (default 13 = pipewire default)")
    parser.add_argument("--model", default="qwen4-35b-a3b-gguf-voice",
                        help="model id at localhost:8001 (default: qwen4-35b-a3b-gguf-voice)")
    args = parser.parse_args()

    global MODEL
    MODEL = args.model

    if args.mic:
        import threading
        from stt import get_model

        threading.Thread(target=get_model, daemon=True).start()  # warm the model in the background

    system = build_system(open(SYSTEM_PROMPT_FILE).read().strip())
    messages = [{"role": "system", "content": system}]

    speaker = None
    if args.voice:
        if args.tts_backend == "breeze":
            from tts import BREEZE_URL, BreezeSpeaker

            # --tts-voice defaults to a Kokoro name; for Breeze that means
            # "use the default voice" unless a real id/description was given.
            v = None if args.tts_voice == "af_heart" else args.tts_voice
            speaker = BreezeSpeaker(voice=v, url=args.breeze_url or BREEZE_URL)
        else:
            from tts import Speaker

            speaker = Speaker(voice=args.tts_voice, device=args.tts_device)
        speaker.start()

    mic_hint = ", mic: on (type ! to speak)" if args.mic else ""
    print(f"Chat with {MODEL} (prompt: {SYSTEM_PROMPT_FILE}, voice: {'on' if args.voice else 'off'}{mic_hint})")
    print("Type /quit to exit, /reset to clear history.\n")

    while True:
        try:
            user = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        user = user.strip()
        if not user:
            continue
        if user == "/quit":
            break
        if user == "/reset":
            messages = [{"role": "system", "content": system}]
            print("(history cleared)\n")
            continue
        if user == "/prompt":
            print(system, "\n")
            continue
        if user == "!":
            if not args.mic:
                print("(mic is off — restart with --mic)")
                continue
            try:
                from stt import record_ptt, transcribe

                audio = record_ptt(args.mic_device)
            except (KeyboardInterrupt, EOFError):
                print("\n(cancelled)")
                continue
            heard, elapsed, _dur = transcribe(audio)
            heard = heard.strip()
            print(f"[heard] {heard}")
            if not heard:
                print("(didn't catch that — try ! again)")
                continue
            user = heard
        if user.startswith("/voices"):
            if not speaker:
                print("(voice is off — restart with --voice)")
                continue
            parts = user.split(maxsplit=1)
            if len(parts) > 1 and speaker.accepts_voice(parts[1]):
                speaker.set_voice(parts[1])
                speaker.say(f"Voice set to {parts[1]}. How do I sound now?")
                speaker.wait()
                continue
            print("Available voices (current marked with *):")
            for v in speaker.voices:
                mark = "*" if v == speaker.voice else " "
                print(f"  {mark} {v}")
            try:
                pick = input("pick a voice (or q to keep current): ").strip()
            except EOFError:
                pick = "q"
            if pick and pick != "q" and speaker.accepts_voice(pick):
                speaker.set_voice(pick)
                speaker.say(f"Voice set to {pick}. How do I sound now?")
                speaker.wait()
            continue
        messages.append({"role": "user", "content": user})
        print("assistant> ", end="", flush=True)
        def _on_tool(spoke=False, phrase=TOOL_PHRASE):
            if spoke:
                return  # the model narrated its own steps this round
            if speaker:
                speaker.say(phrase)
            print(f"{phrase} ", end="", flush=True)
        try:
            if speaker and args.stream_tts:
                reply = run_turn(messages, on_sentence=speaker.say, on_tool=_on_tool)
            else:
                reply = run_turn(messages, on_tool=_on_tool)
                if speaker:
                    speaker.say(reply)
        except Exception as e:
            print(f"\n[error] {e}")
            messages.pop()
            continue
        if speaker:
            speaker.wait()
        messages.append({"role": "assistant", "content": reply or ""})
        print()

    if speaker:
        speaker.stop()


if __name__ == "__main__":
    main()
