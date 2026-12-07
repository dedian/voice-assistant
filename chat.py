#!/usr/bin/env python3
"""Interactive chat REPL against the local LLM.

Multi-turn, streams tokens to stdout as they arrive.
Add --voice for Kokoro TTS. Default: whole-response synthesis (better cross-sentence
prosody, judged 15-0 over per-sentence streaming — see ab_streaming.py). Pass
--stream-tts to synthesize per sentence as the LLM streams instead.

Commands: /quit (exit), /reset (clear conversation), /prompt (show system prompt),
/think (force reasoning on every message; by default a per-message classifier
auto-routes, thinking only on the hard questions — no model swap, just a
per-request enable_thinking flag on the same model).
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
MODEL = "gemma4-12b-gguf"  # one model for everything; thinking toggled per-request via enable_thinking
THINK = False  # /think: force reasoning on every message (bypass the classifier)
ENABLE_THINKING = False  # set per-turn in main(): True if classifier says HARD (or /think forced)
THINK_PHRASE = "Let me think about that."  # spoken (voice on) / printed (voice off) while thinking
SYSTEM_PROMPT_FILE = "system_prompt.txt"
CLASSIFY_PROMPT_FILE = "classifier_prompt.txt"
CLASSIFY_PROMPT = open(CLASSIFY_PROMPT_FILE).read().strip()


def build_system(base: str) -> str:
    """Append the current date so the model can answer date questions."""
    today = date.today().strftime("%A, %B %d, %Y")
    return f"{base}\n\nToday is {today}."


def _post_chat(messages):
    payload = {"model": MODEL,
               "messages": messages, "temperature": 0.3,
               "chat_template_kwargs": {"enable_thinking": ENABLE_THINKING}}
    if tools.TOOLS:
        payload["tools"] = tools.tools_schema()
    return requests.post(f"{BASE}/chat/completions", json=payload, stream=True, timeout=120)


def classify(user_msg):
    """Route the user's message: HARD (needs reasoning) or EASY (direct answer).

    A fast non-streaming call to the same model with a dedicated routing prompt.
    Fails open (EASY) on error so a classifier hiccup never blocks the answer.
    """
    body = {"model": MODEL,
            "messages": [{"role": "system", "content": CLASSIFY_PROMPT},
                          {"role": "user", "content": user_msg}],
            "stream": False, "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 5}
    try:
        r = requests.post(f"{BASE}/chat/completions", json=body, timeout=15)
        out = (r.json()["choices"][0]["message"]["content"] or "").upper()
        return "HARD" if "HARD" in out else "EASY"
    except Exception:
        return "EASY"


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


def run_turn(messages, on_sentence=None):
    """One user turn: model may call tools (looped), then speaks a final answer.

    Returns the spoken reply text. Tool results are fed back to the model as tool
    messages so it can phrase them for speech; raw data is never shown to the user.
    """
    use_tools = bool(tools.TOOLS)
    while True:
        if not use_tools:
            return stream_reply(messages, on_sentence=on_sentence)
        r = _post_chat(messages)
        r.raise_for_status()
        tool_calls, content, buf = [], [], []
        for delta, _ in _iter_deltas(r):
            for tc in delta.get("tool_calls") or []:
                i = tc.get("index", 0)
                while len(tool_calls) <= i:
                    tool_calls.append({"id": None, "type": "function",
                                       "function": {"name": "", "arguments": ""}})
                slot = tool_calls[i]
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            c = delta.get("content")
            if c:
                content.append(c)
                print(c, end="", flush=True)
                buf.append(c)
                buf = _flush(buf, on_sentence)
        text = "".join(content).strip()
        real_calls = [tc for tc in tool_calls if tc["function"]["name"]]
        if not real_calls:
            tail = "".join(buf).strip()
            if on_sentence and tail:
                on_sentence(tail)
            print()
            return text
        # Model wants to call a tool: record the assistant turn, run tools, feed results back.
        messages.append({"role": "assistant", "content": None, "tool_calls": real_calls})
        for tc in real_calls:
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
        # phrase the answer for speech. (Tool calls arrive as one chunk with this
        # model + llama.cpp, so no incremental accumulation is needed.)


def stream_reply(messages, on_sentence=None):
    """Stream a reply. Prints tokens as they arrive; calls on_sentence(text) per sentence."""
    r = _post_chat(messages)
    r.raise_for_status()
    full, buf = [], []
    for delta, _ in _iter_deltas(r):
        content = delta.get("content")
        if content:
            full.append(content)
            print(content, end="", flush=True)
            buf = _flush([content] + buf, on_sentence)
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
    parser.add_argument("--stream-tts", action="store_true",
                        help="synthesize per sentence as the LLM streams (default: whole response, better prosody)")
    parser.add_argument("--mic", action="store_true",
                        help="push-to-talk: type ! to speak a message (faster-whisper STT)")
    parser.add_argument("--mic-device", type=int, default=13,
                        help="input device index (default 13 = pipewire default)")
    parser.add_argument("--model", default="gemma4-12b-gguf",
                        help="model id at localhost:8001 (default: gemma4-12b-gguf; thinking toggled per-request)")
    args = parser.parse_args()

    global MODEL, THINK, ENABLE_THINKING
    MODEL = args.model

    if args.mic:
        import threading
        from stt import get_model

        threading.Thread(target=get_model, daemon=True).start()  # warm the model in the background

    system = build_system(open(SYSTEM_PROMPT_FILE).read().strip())
    messages = [{"role": "system", "content": system}]

    speaker = None
    if args.voice:
        from tts import Speaker, VOICES

        speaker = Speaker(voice=args.tts_voice, device=args.tts_device)
        speaker.start()

    mic_hint = ", mic: on (type ! to speak)" if args.mic else ""
    print(f"Chat with {MODEL} (prompt: {SYSTEM_PROMPT_FILE}, voice: {'on' if args.voice else 'off'}{mic_hint})")
    print("Type /quit to exit, /reset to clear history, /think to force reasoning on every message.\n")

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
        if user == "/think":
            THINK = not THINK
            state = ("ON  (force reasoning on every message, ~4-5s to first word)"
                     if THINK else "off (auto-route: thinks only on hard questions)")
            print(f"thinking: {state}\n")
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
            args = user.split(maxsplit=1)
            if len(args) > 1 and args[1] in VOICES:
                speaker.set_voice(args[1])
                speaker.say(f"Voice set to {args[1]}. How do I sound now?")
                speaker.wait()
                continue
            print("Available voices (current marked with *):")
            for v in VOICES:
                mark = "*" if v == speaker._voice else " "
                print(f"  {mark} {v}")
            try:
                pick = input("pick a voice (or q to keep current): ").strip()
            except EOFError:
                pick = "q"
            if pick in VOICES:
                speaker.set_voice(pick)
                speaker.say(f"Voice set to {pick}. How do I sound now?")
                speaker.wait()
            continue
        messages.append({"role": "user", "content": user})
        print("assistant> ", end="", flush=True)
        # Route: /think forces reasoning; otherwise the classifier decides per message.
        if THINK:
            ENABLE_THINKING = True
        else:
            ENABLE_THINKING = (classify(user) == "HARD")
        if ENABLE_THINKING:
            if speaker:
                speaker.say(THINK_PHRASE)  # async: plays during the think, fills the silence
            else:
                print("thinking… ", end="", flush=True)  # non-voice fallback
        try:
            if speaker and args.stream_tts:
                reply = run_turn(messages, on_sentence=speaker.say)
            else:
                reply = run_turn(messages)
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
