#!/usr/bin/env python3
"""Mocked test of the tool-narration bridge in chat.run_turn (no LLM, no GPU).

Covers the "working out loud" behavior (system_prompt_v16):
  1. Model narrates before its tool call  -> on_tool(spoke=True, phrase)  (no canned phrase)
  2. Model goes straight to a tool call   -> on_tool(spoke=False, phrase) (canned bridge fires)
  3. Multi-round loop (search -> crawl -> answer): narration sentences flushed per
     round, history stays spec-valid, and the final reply text is returned.
  4. Empty tool result + empty final round (the silence repro): run_turn speaks
     the EMPTY_REPLY fallback instead of returning dead air.
  5. Same fallback on the tool-round cap path when the last round has no text.
  6. Per-round bridge: on_tool fires on EVERY tool round, with the canned phrase
     only on the non-narrated ones, rotating through chat.TOOL_PHRASES.

Run: .venv/bin/python experiments/test_tool_narration.py
"""
import contextlib
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chat
import tools


class FakeResponse:
    """Stands in for the streaming requests.Response returned by _post_chat."""

    def __init__(self, lines):
        self._lines = list(lines)

    def raise_for_status(self):
        pass

    def close(self):
        pass

    def iter_lines(self):
        # requests.Response.iter_lines() yields bytes
        for line in self._lines:
            yield line.encode()


def _sse(payload):
    return f"data: {json.dumps(payload)}"


def content_delta(text):
    return _sse({"choices": [{"delta": {"content": text}}]})


def tool_delta(name, args, call_id="call_1", index=0):
    return _sse({"choices": [{"delta": {"tool_calls": [{
        "index": index, "id": call_id, "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}}]})


def finished(finish_reason):
    return _sse({"choices": [{"delta": {}, "finish_reason": finish_reason}]})


DONE = "data: [DONE]"


class FakeLLM:
    """One queued line-list per round; each _post_chat call pops the next round."""

    def __init__(self, rounds):
        self.rounds = rounds
        self.calls = 0

    def __call__(self, messages):
        lines = self.rounds[min(self.calls, len(self.rounds) - 1)]
        self.calls += 1
        return FakeResponse(lines)


def run_case(rounds, dispatch_result=None):
    """Drive run_turn against the fake LLM; return (reply, on_tool args, sentences, fake)."""
    fake = FakeLLM(rounds)
    orig_post, orig_dispatch = chat._post_chat, tools.dispatch
    if dispatch_result is not None:
        tools.dispatch = lambda tc: (dispatch_result, None)
    chat._post_chat = fake
    on_tool_args, sentences = [], []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            reply = chat.run_turn(
                [{"role": "user", "content": "test"}],
                on_sentence=lambda s: sentences.append(s),
                on_tool=lambda spoke=False, phrase="": on_tool_args.append((spoke, phrase)),
            )
    finally:
        chat._post_chat = orig_post
        tools.dispatch = orig_dispatch
    return reply, on_tool_args, sentences, fake


def check(label, cond):
    status = "ok" if cond else "FAIL"
    print(f"  [{status}] {label}")
    return cond


def main():
    ok = True

    # 0. Regression: narration ending in "." with NO trailing space (the real
    #    model's shape) — _flush never fires mid-stream, so the tail must be
    #    flushed to on_sentence in the tool branch or the line is never spoken.
    print("case 0: narration tail (no trailing space) is spoken before tools")
    rounds = [
        [content_delta("Let me find the top stories first."),
         tool_delta("web_search", {"query": "top news"}),
         finished("tool_calls"), DONE],
        [content_delta("Here's what's happening today. "),
         finished("stop"), DONE],
    ]
    reply, on_tool_args, sentences, fake = run_case(rounds, {"query": "top news", "results": []})
    ok &= check("narration tail reached on_sentence",
                any("top stories first" in s for s in sentences))
    ok &= check("on_tool called once with spoke=True",
                on_tool_args == [(True, chat.TOOL_PHRASES[0])])

    # 1. Model narrates before the tool call -> bridge suppressed.
    print("case 1: model narrates before tool call")
    rounds = [
        [content_delta("Let me find the top stories first. "),
         tool_delta("web_search", {"query": "top news"}),
         finished("tool_calls"), DONE],
        [content_delta("Here's what's happening today. "),
         finished("stop"), DONE],
    ]
    reply, on_tool_args, sentences, fake = run_case(rounds, {"query": "top news", "results": []})
    ok &= check("on_tool called once with spoke=True",
                on_tool_args == [(True, chat.TOOL_PHRASES[0])])
    ok &= check("final reply returned", reply == "Here's what's happening today.")

    # 2. Model goes straight to the tool call -> canned bridge fires.
    print("case 2: model goes straight to tool call")
    rounds = [
        [tool_delta("web_search", {"query": "top news"}),
         finished("tool_calls"), DONE],
        [content_delta("Here's what's happening today. "),
         finished("stop"), DONE],
    ]
    reply, on_tool_args, sentences, fake = run_case(rounds, {"query": "top news", "results": []})
    ok &= check("on_tool called once with spoke=False",
                on_tool_args == [(False, chat.TOOL_PHRASES[0])])
    ok &= check("final reply returned", reply == "Here's what's happening today.")

    # 3. Multi-round: search -> crawl -> answer (the user's news-story scenario).
    print("case 3: multi-round search -> crawl -> answer")
    rounds = [
        [content_delta("Let me find the top stories first. "),
         tool_delta("web_search", {"query": "top world news"}, call_id="call_1"),
         finished("tool_calls"), DONE],
        [content_delta("Now I'll read the biggest one in full. "),
         tool_delta("web_crawl", {"url": "https://example.com/a"}, call_id="call_2"),
         finished("tool_calls"), DONE],
        [content_delta("The top story is a major one. "),
         finished("stop"), DONE],
    ]
    msgs = [{"role": "user", "content": "summarize the top news"}]
    fake = FakeLLM(rounds)
    orig_post, orig_dispatch = chat._post_chat, tools.dispatch
    tools.dispatch = lambda tc: ({"ok": True, "tool": tc["function"]["name"]}, None)
    chat._post_chat = fake
    on_tool_args, sentences = [], []
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            reply = chat.run_turn(
                msgs,
                on_sentence=lambda s: sentences.append(s),
                on_tool=lambda spoke=False, phrase="": on_tool_args.append((spoke, phrase)),
            )
    finally:
        chat._post_chat = orig_post
        tools.dispatch = orig_dispatch
    ok &= check("3 LLM rounds", fake.calls == 3)
    ok &= check("on_tool per tool round (both narrated)",
                on_tool_args == [(True, chat.TOOL_PHRASES[0]),
                                 (True, chat.TOOL_PHRASES[1])])
    ok &= check("both narration lines flushed",
                any("top stories" in s for s in sentences)
                and any("read the biggest" in s for s in sentences))
    ok &= check("final reply returned", reply == "The top story is a major one.")
    # History must stay spec-valid: each assistant tool_calls row followed by its
    # tool row, in order. (The final assistant row is appended by the CALLER of
    # run_turn, so it's not expected here.)
    roles = [m["role"] for m in msgs]
    spec_ok = (roles == ["user", "assistant", "tool", "assistant", "tool"]
               and msgs[1]["tool_calls"][0]["function"]["name"] == "web_search"
               and msgs[3]["tool_calls"][0]["function"]["name"] == "web_crawl")
    ok &= check("history spec-valid (assistant/tool rows in order)", spec_ok)

    # 4. The user's news repro: narration -> crawl comes back empty -> the model
    #    ends the turn with NO content. run_turn must not return empty text
    #    (dead air) — it speaks the fallback instead.
    print("case 4: empty tool result + empty final round -> fallback, not silence")
    rounds = [
        [content_delta("Let me check what came out of that. "),
         tool_delta("web_crawl", {"url": "https://example.com/g20"}, call_id="call_1"),
         finished("tool_calls"), DONE],
        [finished("stop"), DONE],   # the model says nothing
    ]
    reply, on_tool_args, sentences, fake = run_case(
        rounds, {"url": "https://example.com/g20", "content": ""})
    ok &= check("reply is not empty", bool(reply and reply.strip()))
    ok &= check("fallback reached on_sentence",
                any("couldn't get anything" in s for s in sentences))
    ok &= check("fallback returned as the reply", reply == chat.EMPTY_REPLY)
    ok &= check("narrated round suppressed the bridge",
                on_tool_args == [(True, chat.TOOL_PHRASES[0])])

    # 5. Same dead-air check on the tool-round cap path: the model loops on
    #    tool calls and its last round carries no content.
    print("case 5: tool-round cap with empty last round -> fallback, not silence")
    rounds = [
        [tool_delta("web_crawl", {"url": f"https://example.com/{n}"}, call_id=f"call_{n}"),
         finished("tool_calls"), DONE]
        for n in range(5)
    ] + [[finished("stop"), DONE]]
    orig_cap = chat.MAX_TOOL_ROUNDS
    chat.MAX_TOOL_ROUNDS = 2
    try:
        reply, on_tool_args, sentences, fake = run_case(
            rounds, {"url": "x", "content": ""})
    finally:
        chat.MAX_TOOL_ROUNDS = orig_cap
    ok &= check("cap hit (2 rounds)", fake.calls == 2)
    ok &= check("fallback returned at the cap", reply == chat.EMPTY_REPLY)
    ok &= check("bridge fired every non-narrated round, rotating",
                on_tool_args == [(False, chat.TOOL_PHRASES[0]),
                                 (False, chat.TOOL_PHRASES[1])])

    # 6. Per-round bridge (v16): the model narrates round 1 but not round 2 —
    #    the bridge must fire only on round 2, with the next phrase in the rotation.
    print("case 6: per-round bridge fires only on non-narrated rounds")
    rounds = [
        [content_delta("Let me find the top stories first. "),
         tool_delta("web_search", {"query": "top news"}, call_id="call_1"),
         finished("tool_calls"), DONE],
        [tool_delta("web_crawl", {"url": "https://example.com/a"}, call_id="call_2"),
         finished("tool_calls"), DONE],
        [content_delta("The top story is a major one. "),
         finished("stop"), DONE],
    ]
    reply, on_tool_args, sentences, fake = run_case(
        rounds, {"ok": True, "tool": "web_crawl"})
    ok &= check("bridge only on the non-narrated round (rotated phrase)",
                on_tool_args == [(True, chat.TOOL_PHRASES[0]),
                                 (False, chat.TOOL_PHRASES[1])])
    ok &= check("final reply returned", reply == "The top story is a major one.")

    print()
    print("TOOL NARRATION OK" if ok else "TOOL NARRATION FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
