#!/usr/bin/env node
// Barge-in test for the WEB client (web/index.html).
//
// Extracts the inline <script> from index.html and runs it in a node vm
// sandbox with a stubbed DOM and a fake AudioContext whose clock we control.
//
// Regression under test (2026-12): the server-side turn can END (all audio
// sent, `done` sent) while the client is still PLAYING the audio — TTS sends
// faster than realtime. A follow-up utterance then starts a NEW turn with no
// `interrupted` ever arriving, and its audio was appended to the Web Audio
// queue AFTER the still-playing old audio (the user heard the old reply play
// to completion, then the new reply). The fix: on a `user` echo for MY OWN
// new turn, the client calls stopPlayback() (client-side barge-in).
//
// Run:  node experiments/test_web_bargein.js
// Exits 0 on success, 1 on failure. No server needed.

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const html = fs.readFileSync(path.join(__dirname, "..", "web", "index.html"), "utf8");
const m = html.match(/<script>([\s\S]*)<\/script>/);
if (!m) { console.error("FAIL: could not extract inline <script> from index.html"); process.exit(1); }
const script = m[1];

// ---------- stubs ----------
function makeEl() {
  const el = {
    children: [], textContent: "", className: "", value: "", disabled: false,
    scrollTop: 0, scrollHeight: 0, dataset: {},
    classList: { add() {}, remove() {} },
    appendChild(c) { el.children.push(c); return c; },
    append(...cs) { el.children.push(...cs); },
    addEventListener() {},
  };
  return el;
}
const byId = {};
const document = {
  getElementById: (id) => byId[id] || (byId[id] = makeEl()),
  createElement: () => makeEl(),
};

class FakeAudioContext {
  constructor(opts) {
    this.currentTime = 0;
    this.state = "running";
    this.sampleRate = (opts && opts.sampleRate) || 48000;
    this.destination = {};
    this.sources = [];
  }
  createBuffer(ch, len, sr) {
    return { duration: len / sr, channels: ch, sampleRate: sr, copyToChannel() {} };
  }
  createBufferSource() {
    const src = {
      buffer: null, _start: null, stopped: false, onended: null,
      connect() {},
      start(t) { src._start = t; },
      stop() { if (!src.stopped) { src.stopped = true; if (src.onended) src.onended(); } },
    };
    this.sources.push(src);
    return src;
  }
}

class FakeWebSocket {
  static OPEN = 1;
  constructor(url) { this.url = url; this.readyState = 1; this.sent = []; }
  send(d) { this.sent.push(d); }
}

const sandbox = {
  console,
  location: { search: "", hostname: "localhost", protocol: "http:" },
  localStorage: { getItem: () => null, setItem() {} },
  document,
  AudioContext: FakeAudioContext,
  WebSocket: FakeWebSocket,
  URLSearchParams,
  btoa, atob,
  setInterval, clearInterval,
  navigator: { mediaDevices: { getUserMedia: async () => { throw new Error("no mic in test"); } } },
  __msg: null,
};
vm.createContext(sandbox);
vm.runInContext(script, sandbox, { filename: "index-inline.js" });

// ---------- helpers ----------
const ctx = sandbox;
const fire = (msg) => { sandbox.__msg = msg; vm.runInContext("onMessage({data: JSON.stringify(__msg)})", ctx); };
const state = () => vm.runInContext(
  "({ nextStart, currentTime: audioCtx.currentTime, " +
  "   sources: [...playing].map(s => ({ start: s._start, stopped: s.stopped })) })", ctx);
const audioMsg = (seconds) => {
  const f = new Float32Array(Math.round(seconds * 24000));
  return { type: "audio", data: Buffer.from(f.buffer).toString("base64"), sample_rate: 24000 };
};
let failures = 0;
function check(name, cond, detail) {
  if (cond) console.log(`  ok  ${name}`);
  else { failures++; console.error(`  FAIL ${name}${detail ? " — " + detail : ""}`); }
}

// ---------- scenario 1: barge-in while old audio still queued ----------
console.log("scenario 1: `user` echo for my new turn stops still-queued old audio");
fire({ type: "welcome", client_id: "me", name: "browser" });
// Old turn: 10 x 1s chunks scheduled gapless from t=0 → nextStart = 10.
for (let i = 0; i < 10; i++) fire(audioMsg(1));
let s = state();
check("old turn queued 10 chunks gapless", s.nextStart === 10 && s.sources.length === 10,
      JSON.stringify(s));
// 8s have played: 2s of old audio still queued (the user's "Thank you." case).
vm.runInContext("audioCtx.currentTime = 8", ctx);
// The follow-up passes the wake gate and starts a NEW turn (server-side old
// turn already ended → no `interrupted` will come).
fire({ type: "user", text: "Thank you.", origin: "me", name: "browser" });
s = state();
check("user echo stopped all old sources", s.sources.length === 0, JSON.stringify(s));
check("user echo reset nextStart", s.nextStart === 0, JSON.stringify(s));
// LLM thinks a bit, then the new reply's first chunk arrives.
vm.runInContext("audioCtx.currentTime = 8.2", ctx);
fire(audioMsg(1));
s = state();
check("new chunk starts now, not behind old audio",
      s.sources.length === 1 && s.sources[0].start === 8.2, JSON.stringify(s));
// ...and subsequent chunks continue gapless from there.
fire(audioMsg(1));
s = state();
check("second chunk gapless after first", s.nextStart === 10.2, JSON.stringify(s));

// ---------- scenario 2: no barge-in → normal gapless scheduling ----------
console.log("scenario 2: chunks without a new turn stay gapless (no regression)");
vm.runInContext("playing.clear(); nextStart = 0; audioCtx.currentTime = 0", ctx);
fire(audioMsg(1));
fire(audioMsg(1));
s = state();
check("two chunks gapless", s.nextStart === 2 && s.sources.length === 2, JSON.stringify(s));

// ---------- scenario 3: `interrupted` still stops playback ----------
console.log("scenario 3: `interrupted` (server-side barge-in) still works");
vm.runInContext("playing.clear(); nextStart = 0; audioCtx.currentTime = 0", ctx);
fire(audioMsg(1));
fire({ type: "interrupted", origin: "me" });
s = state();
check("interrupted stopped playback", s.sources.length === 0 && s.nextStart === 0, JSON.stringify(s));

// ---------- scenario 4: peer's `user` echo must NOT stop my playback ----------
console.log("scenario 4: a PEER's new turn does not cut my audio");
vm.runInContext("playing.clear(); nextStart = 0; audioCtx.currentTime = 0", ctx);
fire(audioMsg(1));
fire({ type: "user", text: "peer question", origin: "someone-else", name: "phone" });
s = state();
check("peer user echo left my audio alone", s.sources.length === 1 && s.nextStart === 1, JSON.stringify(s));

// ---------- scenario 5: playback state is reported to the server ----------
console.log("scenario 5: playback_start / playback_done are reported");
vm.runInContext("playing.clear(); nextStart = 0; audioCtx.currentTime = 0", ctx);
let sentFrom = vm.runInContext("ws.sent.length", ctx);
const sentSince = () => vm.runInContext(
  "ws.sent.slice(" + sentFrom + ").map(d => JSON.parse(d))", ctx);
fire(audioMsg(1));   // first chunk from idle -> playback_start
fire(audioMsg(1));   // second chunk: no new start
let sent = sentSince();
check("first chunk from idle sent playback_start",
      sent.filter(m => m.type === "playback_start").length === 1, JSON.stringify(sent));
check("second chunk did not re-send playback_start",
      sent.filter(m => m.type === "playback_start").length === 1, JSON.stringify(sent));
// All sources end -> exactly one playback_done.
vm.runInContext("[...playing].forEach(s => s.onended && s.onended())", ctx);
sent = sentSince();
check("drain sent exactly one playback_done",
      sent.filter(m => m.type === "playback_done").length === 1, JSON.stringify(sent));
// Barge-in flush: exactly one more playback_done (no onended double-fire).
fire(audioMsg(1));
fire(audioMsg(1));
fire({ type: "user", text: "hi", origin: "me", name: "browser" });
sent = sentSince();
check("flush sent exactly one playback_done",
      sent.filter(m => m.type === "playback_done").length === 2, JSON.stringify(sent));

console.log(failures ? `\n${failures} FAILURE(S)` : "WEB BARGE-IN OK");
process.exit(failures ? 1 : 0);
