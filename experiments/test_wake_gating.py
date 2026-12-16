"""Test wake-word gating ("Hey Betty") by driving Brain directly.

No live server, no GPU, no network: STT/TTS/LLM are mocked, so this covers
the gating logic deterministically:

  1. hands-free utterance without the wake phrase -> ignored (no turn, no
     barge-in), and it must NOT pollute the dedup history;
  2. "hey betty <request>" -> wake phrase stripped, turn submitted;
  3. follow-up utterance inside the window -> submitted un-stripped;
  4. window expiry -> back to ignored;
  5. wake phrase alone -> earcon ("Yes?") audio, no turn;
  6. earcon echo ("yes" heard right after) -> dropped as echo;
  7. barge-in gating: with the window closed, non-wake speech mid-turn does
     NOT cancel; wake speech does;
  8. PTT audio (hands_free=False) bypasses the gate;
  9. windows are per-client (a second client still needs the wake phrase);
 10. a wake-initiated turn re-opens the window on completion;
 11. regression: a turn that runs LONGER than the hard cap still re-opens a
     fresh window on completion (real-world: "hey betty look up the news" ->
     long turn -> follow-up without a wake phrase must not be ignored);
 12. client-reported playback (playback_start): while the client is still
     PLAYING the reply, no wake phrase is needed;
 13. playback_done anchors the window to REAL playback end: follow-up right
     after the last chunk is heard needs no wake phrase; after the window,
     we're back to needing one;
 14. while the client's OWN turn is in flight (LLM/TTS still running), no
     wake phrase is needed either — and it barge-ins;
 15. regression: a long utterance that STARTS inside the window but whose STT
     completes after the window expired is still accepted (the gate is
     evaluated against the VAD speech-onset time, not the post-STT clock).
 16. regression (real-world 2026-12): a user utterance that repeats the
     assistant's own offer back ("look something up on the web" right after
     "...or look things up on the web") is NOT a self-echo — playback ended
     long before, so the turn goes through; the same words during playback
     (17) or within the post-playback grace (18) ARE mic echoes -> dropped.

Run:  .venv/bin/python experiments/test_wake_gating.py   (from voice-assistant/)
"""
import asyncio
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chat  # noqa: E402
import server  # noqa: E402

FOLLOWUP = 0.6   # short follow-up window so the test doesn't sleep long
AUDIO = np.zeros(1600, np.float32)


# --- mocks -----------------------------------------------------------------

class FakeSynth:
    """Drop-in for Synthesizer: returns silence, records what was spoken."""
    SAMPLE_RATE = 24000

    def __init__(self, *a, **k):
        self.spoken: list[str] = []

    def synthesize(self, text):
        self.spoken.append(text)
        return np.zeros(2400, np.float32)


class FakeWS:
    def __init__(self):
        self.sent: list[dict] = []

    async def send(self, payload):
        import json
        self.sent.append(json.loads(payload))


class FakeClient:
    def __init__(self, cid, name):
        self.id = cid
        self.name = name
        self.ws = FakeWS()
        self.playing = False
        self.last_playback_end = None

    def types(self):
        return [m["type"] for m in self.ws.sent]

    def events(self, t):
        return [m for m in self.ws.sent if m["type"] == t]


class ScriptedSTT:
    """Returns transcripts in order (last one repeats), thread-safe."""
    def __init__(self, scripts):
        self.scripts = list(scripts)
        self.calls = 0

    def __call__(self, audio):
        i = min(self.calls, len(self.scripts) - 1)
        self.calls += 1
        return (self.scripts[i], 0.05, 1.0)


def make_brain(scripts, wake=True, followup=FOLLOWUP):
    server.transcribe = ScriptedSTT(scripts)
    server.get_model = lambda *a, **k: None
    server.Synthesizer = FakeSynth
    brain = server.Brain(tts_backend="kokoro", wake_enabled=wake,
                         followup_seconds=followup)
    # No LLM: run_turn returns a canned reply.
    chat.run_turn = lambda *a, **k: "canned reply"
    return brain


async def utter(brain, client, loop, hands_free=True, speech_start=None):
    """One hands-free (or PTT) utterance through the full gate."""
    await brain.handle_utterance(client, AUDIO, loop, hands_free=hands_free,
                                 speech_start=speech_start)


async def main():
    loop = asyncio.get_running_loop()
    brain = make_brain([
        "what's the weather",           # 1: no wake, no window -> ignored
        "hey betty what's the weather",  # 2: wake -> stripped turn
        "and turn the lights on",        # 3: in window -> turn
        "what time is it",               # 4: window expired -> ignored
        "hey betty",                     # 5: wake alone -> earcon
        "yes",                           # 6: earcon echo -> dropped
        "stop talking",                  # 7a: window closed, mid-turn -> no barge-in
        "hey betty stop",                # 7b: wake mid-turn -> barge-in
        "did you hear that",             # 8: PTT bypass -> turn
        "what's the weather",            # 9: bob, no wake -> ignored
        "hey betty what time is it",     # 10: wake turn -> window renewed on done
        "hey betty tell me the news",    # 11: wake turn that outlives the cap
        "the sports section please",     # 11: follow-up, no wake phrase
        "that's the bit i meant",        # 12: mid-playback, no wake -> turn
        "great, thanks",                 # 13: right after playback_done -> turn
        "anything else?",                # 13: window expired -> ignored
        "actually skip that",            # 14: own turn in flight -> barge-in
        "hey betty tell me a story",     # 15: wake -> opens window
        "and keep going please dont stop",  # 15: starts in-window, STT lands after expiry
        "look something up on the web",  # 16: user repeats assistant's offer -> turn
        "or look things up on the web",  # 17: same words mid-playback -> echo
        "what can i help you with",      # 18: within post-playback grace -> echo
    ])
    a = FakeClient("aaa", "alice")
    b = FakeClient("bbb", "bob")
    brain.add_client(a)
    brain.add_client(b)

    # 1. no wake phrase, no window -> ignored, nothing submitted
    await utter(brain, a, loop)
    assert "ignored" in a.types() and "user" not in a.types(), a.types()
    assert brain.queue.empty(), "ignored utterance was queued"
    # dedup history must not contain the ignored noise transcript
    assert not brain.recent, f"dedup history polluted: {brain.recent}"

    # 2. wake phrase -> stripped, submitted as a turn; window opens
    await utter(brain, a, loop)
    jobs = [brain.queue.get_nowait() for _ in range(brain.queue.qsize())]
    assert len(jobs) == 1 and jobs[0].text == "what's the weather", jobs
    assert jobs[0].hands_free
    assert brain._wake_window_open(a), "window not opened by wake"

    # 3. follow-up inside the window -> submitted un-stripped
    await utter(brain, a, loop)
    job = brain.queue.get_nowait()
    assert job.text == "and turn the lights on", job.text

    # 4. window expires -> ignored again
    await asyncio.sleep(FOLLOWUP + 0.2)
    assert not brain._wake_window_open(a)
    await utter(brain, a, loop)
    assert "ignored" in a.types()

    # 5. wake phrase alone -> earcon audio, no turn; window opens
    await utter(brain, a, loop)
    assert brain.synth.spoken and brain.synth.spoken[-1] == "Yes?", brain.synth.spoken
    assert a.events("audio"), "no earcon audio sent"
    assert brain.queue.empty(), "wake-only utterance queued a turn"
    assert brain._wake_window_open(a), "wake-only did not open the window"

    # 6. earcon echo -> dropped as echo (not a turn)
    await utter(brain, a, loop)
    assert brain.queue.empty(), "earcon echo became a turn"
    assert a.events("deduped") and a.events("deduped")[-1]["reason"] == "echo"

    # 7. barge-in gating: window closed, mid-turn. Non-wake speech must NOT
    #    cancel; wake speech must.
    await asyncio.sleep(FOLLOWUP + 0.2)
    assert not brain._wake_window_open(a)
    brain.in_turn = True
    brain._cancel.clear()
    await utter(brain, a, loop)   # "stop talking" -> ignored
    assert "ignored" in a.types()
    assert not brain._cancel.is_set(), "non-wake speech triggered barge-in"
    await utter(brain, a, loop)   # "hey betty stop" -> wake, strips to "stop"
    assert brain._cancel.is_set(), "wake speech did not trigger barge-in"
    job = brain.queue.get_nowait()
    assert job.text == "stop", job.text
    brain.in_turn = False
    brain._cancel.clear()

    # 8. PTT bypasses the gate even with no window open
    await utter(brain, a, loop, hands_free=False)
    assert brain.queue.qsize() >= 1, "PTT utterance was gated"
    while not brain.queue.empty():
        brain.queue.get_nowait()

    # 9. windows are per-client: bob never had a wake, stays ignored
    await utter(brain, b, loop)
    assert "ignored" in b.types(), b.types()
    assert brain.queue.empty(), "bob's un-woken utterance was queued"

    # 10. wake-initiated turn re-opens the window on completion
    await utter(brain, a, loop)          # "hey betty what time is it" -> turn
    job = brain.queue.get_nowait()
    assert job.text == "what time is it", job.text
    await asyncio.sleep(FOLLOWUP + 0.2)  # let the wake-time window expire
    assert not brain._wake_window_open(a)
    await brain._turn(job)               # turn completes -> window re-opened
    assert brain._wake_window_open(a), "completed wake turn did not renew window"

    # 11. Regression (real-world failure): the news turn runs LONGER than the
    #     hard cap, so renew-on-completion used to be capped into the past and
    #     the follow-up was ignored. Completion must open a FRESH window.
    await asyncio.sleep(FOLLOWUP + 0.2)   # scenario 10's window expires
    assert not brain._wake_window_open(a)
    old_cap = server.Brain.WAKE_HARD_CAP
    server.Brain.WAKE_HARD_CAP = 1.0      # shrink the cap so we can outlive it
    try:
        await utter(brain, a, loop)       # "hey betty tell me the news"
        job = brain.queue.get_nowait()
        assert job.text == "tell me the news", job.text
        await asyncio.sleep(1.2)          # > cap: window long dead
        assert not brain._wake_window_open(a)
        await brain._turn(job)            # turn completes AFTER cap elapsed
        assert brain._wake_window_open(a), \
            "turn completion after hard cap did not re-open the window"
        await utter(brain, a, loop)       # follow-up, no wake phrase
        job2 = brain.queue.get_nowait()
        assert job2.text == "the sports section please", job2.text
    finally:
        server.Brain.WAKE_HARD_CAP = old_cap

    # 12. Client-reported playback: while the client is PLAYING the reply
    #     (server-side turn long over), no wake phrase is needed.
    await asyncio.sleep(FOLLOWUP + 0.2)   # expire any window
    assert not brain._wake_window_open(a)
    brain.on_playback(a, True)            # client reports playback_start
    await utter(brain, a, loop)
    job = brain.queue.get_nowait()
    assert job.text == "that's the bit i meant", job.text
    brain.on_playback(a, False)           # ...and the audio ends

    # 13. playback_done anchors the window to REAL playback end: a follow-up
    #     right after the last chunk is heard needs no wake phrase; after the
    #     window, we're back to needing one.
    assert brain._wake_window_open(a), "playback_done did not open the window"
    await utter(brain, a, loop)
    job = brain.queue.get_nowait()
    assert job.text == "great, thanks", job.text
    await asyncio.sleep(FOLLOWUP + 0.2)
    assert not brain._wake_window_open(a)
    await utter(brain, a, loop)
    assert "ignored" in a.types()

    # 14. While the client's OWN turn is in flight (LLM/TTS still running),
    #     no wake phrase is needed either — and it barge-ins the in-flight turn.
    await asyncio.sleep(FOLLOWUP + 0.2)
    assert not brain._wake_window_open(a)
    brain.in_turn = True
    brain._turn_client = a
    brain._cancel.clear()
    await utter(brain, a, loop)
    assert brain._cancel.is_set(), "in-flight-turn speech did not barge-in"
    job = brain.queue.get_nowait()
    assert job.text == "actually skip that", job.text
    brain.in_turn = False
    brain._turn_client = None
    brain._cancel.clear()

    # 15. Regression (real-world failure): a long utterance that STARTS inside
    #     the follow-up window, but whose STT completes after the window
    #     expired, must still be accepted — the user began talking while
    #     in-window, so the gate is checked against the speech-onset time.
    await asyncio.sleep(FOLLOWUP + 0.2)   # expire any window
    assert not brain._wake_window_open(a)
    await utter(brain, a, loop)           # "hey betty tell me a story" -> wake
    job = brain.queue.get_nowait()
    assert job.text == "tell me a story", job.text
    in_window_at = time.monotonic()       # "speech" begins while window is live
    await asyncio.sleep(FOLLOWUP + 0.2)   # ...window expires "mid-utterance"
    assert not brain._wake_window_open(a)
    await utter(brain, a, loop, speech_start=in_window_at)
    job = brain.queue.get_nowait()
    assert job.text == "and keep going please dont stop", job.text

    # 16-18. Regression (real-world 2026-12): the self-echo guard must not
    #     drop a user utterance that merely repeats the assistant's own offer
    #     back ("look something up on the web" right after "...or look things
    #     up on the web"). Word overlap alone matches (~0.85), so the guard
    #     now ALSO requires the echo to be physically plausible: the client is
    #     playing, its turn is in flight, or the utterance STARTED within
    #     PLAYBACK_ECHO_GRACE of the last playback_done. Seed _spoken with
    #     the assistant's greeting so the overlap branch is actually hit.
    brain._spoken = ["I'm Betty, your voice assistant. I can check the time, "
                     "weather, news, or look things up on the web. What can I "
                     "help you with?"]
    # 16. User repeats the offer, but playback ENDED long ago -> NOT an echo;
    #     the turn must go through. on_playback(False) opens the gate window
    #     and stamps last_playback_end; we then back-date it past the grace.
    brain.on_playback(a, False)
    a.last_playback_end = time.monotonic() - 5.0   # > PLAYBACK_ECHO_GRACE (3s)
    a.playing = False
    await utter(brain, a, loop, speech_start=time.monotonic())
    job = brain.queue.get_nowait()
    assert job.text == "look something up on the web", job.text

    # 17. Same words, but the client is PLAYING right now -> a genuine mic
    #     echo: the audio is reaching the mic, so it is dropped as an echo.
    brain.on_playback(a, True)            # playing -> gate open + echo plausible
    await utter(brain, a, loop, speech_start=time.monotonic())
    assert brain.queue.empty(), "mid-playback echo became a turn"
    assert a.events("deduped") and a.events("deduped")[-1]["reason"] == "echo"
    brain.on_playback(a, False)           # audio ends (stamps last_playback_end)

    # 18. Playback JUST ended (within the 3s grace) -> still a mic echo, even
    #     though the client is no longer playing. last_playback_end is fresh.
    await utter(brain, a, loop, speech_start=time.monotonic())
    assert brain.queue.empty(), "post-playback echo became a turn"
    assert a.events("deduped") and a.events("deduped")[-1]["reason"] == "echo"

    print("WAKE GATING OK")


if __name__ == "__main__":
    asyncio.run(main())
