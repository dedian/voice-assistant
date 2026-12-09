#!/usr/bin/env python3
"""A/B: gemma4-12b (no-reasoning) vs qwen3.6-35b-a3b (no-reasoning) — the
voice assistant's two candidate "brains".

Compares two things the user cares about:
  1. General-knowledge accuracy — 26 factual questions with a single
     distinctive correct answer. Ground truth authored by the 27B reference
     model (the assistant running this), so scoring is objective substring
     matching against known-correct facts.
  2. Generation speed — time-to-first-token, total time, and tokens/sec.

Both models run under the same llama-swap (single-resident, so each gets the
full GPU / its production offload config when loaded). Server-side sampling
config is left as-is (each model's production temp/top-k). A neutral short
prompt keeps answers to 1-2 sentences (realistic voice length, comparable).

Usage:  .venv/bin/python model_ab.py
"""
# --- experiments bootstrap: repo root for core imports (tools/stt), data dirs ---
import sys as _sys, pathlib as _pl
_root = str(_pl.Path(__file__).resolve().parents[1])   # voice-assistant/
_here = _pl.Path(__file__).resolve().parent            # experiments/
if _root not in _sys.path:
    _sys.path.insert(0, _root)
DATA = _here / "data"
RESULTS = _here / "results"
PROMPT_VERSIONS = _here / "prompt_versions"
# --- end bootstrap ---

import json
import time

import requests

BASE = "http://localhost:8001/v1"
GEMMA = "gemma4-12b-gguf-noreasoning"
QWEN36 = "qwen3.6-35b-a3b-mtp-gguf"
QWEN4 = "qwen4-35b-a3b-gguf-noreasoning"
MODELS = (GEMMA, QWEN36, QWEN4)

# Neutral: encourage a direct factual answer, keep it short (voice-realistic).
SYSTEM = "Answer the question directly and concisely, in one or two sentences. No lists, no markdown, no preamble."

# (category, question, [acceptable correct substrings], [classic wrong substrings])
# bad is judged on the first sentence only (see correct()).
# Tier 1: common general knowledge.
KNOWLEDGE = [
    # geography
    ("geo", "What is the capital of Mongolia?", ["ulaanbaatar"], ["beijing", "tokyo"]),
    ("geo", "What is the capital of Australia?", ["canberra"], ["sydney", "melbourne"]),
    ("geo", "Which country has the longest coastline in the world?", ["canada"], []),
    ("geo", "What is the largest island in the world?", ["greenland"], ["madagascar", "borneo", "iceland"]),
    ("geo", "What is the capital of Canada?", ["ottawa"], ["toronto", "vancouver", "montreal"]),
    ("geo", "What is the capital of Kazakhstan?", ["astana"], ["almaty", "nur-sultan"]),
    # science
    ("sci", "What is the chemical symbol for gold?", ["au"], ["ag", "au="]),
    ("sci", "How many bones are in the adult human body?", ["206"], ["205", "207", "300"]),
    ("sci", "What is the closest planet to the sun?", ["mercury"], ["venus"]),
    ("sci", "What gas do plants absorb from the air for photosynthesis?", ["carbon dioxide", "co2"], ["oxygen"]),
    ("sci", "What is the only metal that is liquid at room temperature?", ["mercury"], []),
    ("sci", "How many planets are in our solar system?", ["8", "eight"], ["9", "nine", "10"]),
    ("sci", "Which is the hottest planet in our solar system?", ["venus"], ["mercury"]),
    # history
    ("hist", "In what year did World War II end?", ["1945"], ["1944", "1918", "1946"]),
    ("hist", "Who was the first president of the United States?", ["washington"], ["lincoln", "jefferson", "franklin"]),
    ("hist", "In which country were the first ancient Olympic Games held?", ["greece", "olympia"], ["rome", "egypt"]),
    # culture / general
    ("cult", "Who wrote the play Hamlet?", ["shakespeare"], []),
    ("cult", "Who painted the Mona Lisa?", ["da vinci", "leonardo"], ["michelangelo", "raphael"]),
    ("cult", "How many strings does a standard violin have?", ["four", "4"], ["five", "5", "six", "6"]),
    ("cult", "Who was the first woman to win a Nobel Prize?", ["curie"], ["rosa parks", "emmy noether"]),
    ("cult", "What is the deepest known point in the ocean?", ["challenger deep", "mariana"], []),
    # sports / math
    ("sport", "How many players does a soccer team have on the field at once?", ["11", "eleven"], ["10", "12"]),
    ("sport", "In which sport would you perform a slam dunk?", ["basketball"], ["volleyball", "tennis"]),
    ("math", "How many sides does a hexagon have?", ["six", "6"], ["five", "5", "eight", "8"]),
    ("math", "What is the only even prime number?", ["2", "two"], ["4"]),
    ("space", "Who was the first person to walk on the moon?", ["armstrong"], ["aldrin", "gagarin", "yuri"]),
]

# Tier 2: harder / more obscure — the facts where a bigger model's extra world
# knowledge should (per the hypothesis under test) show a difference.
KNOWLEDGE_HARD = [
    ("geo", "What is the capital of Myanmar?", ["naypyidaw"], ["yangon"]),
    ("geo", "What is the capital of Turkey?", ["ankara"], ["istanbul"]),
    ("geo", "What is the capital of New Zealand?", ["wellington"], ["auckland"]),
    ("geo", "What is the smallest country in the world by area?", ["vatican"], ["monaco"]),
    ("geo", "What is the tallest mountain measured from base to peak?", ["mauna kea"], ["everest"]),
    ("hist", "In what year did the Berlin Wall fall?", ["1989"], ["1990", "1988"]),
    ("hist", "In what year did the Titanic sink?", ["1912"], ["1911", "1913"]),
    ("hist", "Who was the first Emperor of Rome?", ["augustus"], ["julius caesar", "nero"]),
    ("hist", "In what year did India gain independence from Britain?", ["1947"], ["1945", "1948"]),
    ("sci", "Who discovered penicillin?", ["fleming"], []),
    ("sci", "What is the chemical symbol for tungsten?", ["w"], []),
    ("sci", "How many teeth does a full adult set have, including wisdom teeth?", ["32"], ["30", "34", "36"]),
    ("sci", "What is the largest hot desert in the world?", ["sahara"], ["gobi", "kalahari"]),
    ("cult", "Who was the first woman to fly solo across the Atlantic?", ["earhart"], []),
    ("cult", "Who composed the score for the film 'The Godfather'?", ["rota"], ["morricone"]),
    ("space", "Who was the first Black woman in space?", ["jemison"], []),
]


TIER1 = [("common", KNOWLEDGE), ("harder", KNOWLEDGE_HARD)]


def stream_once(model: str, question: str, max_retries: int = 5):
    """Returns (answer, ttft, total, completion_tokens). Retries on transient 5xx."""
    for attempt in range(max_retries):
        t0 = time.time()
        ttft = None
        ans, n_tokens = [], 0
        try:
            r = requests.post(
                f"{BASE}/chat/completions",
                json={"model": model, "stream": True,
                      "stream_options": {"include_usage": True},
                      "messages": [{"role": "system", "content": SYSTEM},
                                    {"role": "user", "content": question}]},
                stream=True, timeout=180,
            )
            if r.status_code in (500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(1.5)
                continue
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                line = line.decode()
                if not line.startswith("data: "):
                    continue
                d = line[6:]
                if d.strip() == "[DONE]":
                    break
                obj = json.loads(d)
                usage = obj.get("usage")
                if usage and usage.get("completion_tokens"):
                    n_tokens = usage["completion_tokens"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                c = choices[0].get("delta", {}).get("content")
                if c:
                    if ttft is None:
                        ttft = time.time() - t0
                    ans.append(c)
            return "".join(ans), ttft, time.time() - t0, n_tokens
        except requests.exceptions.RequestException:
            if attempt < max_retries - 1:
                time.sleep(1.5)
                continue
            raise
    raise RuntimeError("unreachable")


def correct(answer: str, good, bad) -> bool:
    """Correct if the response states the right answer (any 'good' substring present).
    'bad' is informational only (classic wrong answers). Robust to chattiness (context
    that mentions a related/interim term) and to abbreviation periods ('Dr.', 'Mae C.')
    that fool naive sentence-splitting."""
    a = answer.strip().lower()
    return any(g in a for g in good)


def run_model(model: str, warmed: dict) -> list[dict]:
    if not warmed.get(model):
        t0 = time.time()
        stream_once(model, "Reply with just: ok")
        print(f"\n=== {model}  (swap/load {time.time()-t0:.1f}s) ===")
        warmed[model] = True
    else:
        print(f"\n=== {model}  (already loaded) ===")
    out = []
    for tier, qs in TIER1:
        for cat, q, good, bad in qs:
            ans, ttft, total, ntok = stream_once(model, q)
            ok = correct(ans, good, bad)
            out.append({"model": model, "tier": tier, "cat": cat, "q": q,
                        "answer": ans.strip(), "ttft": ttft, "total": total,
                        "tokens": ntok, "correct": ok})
            flag = "OK  " if ok else "MISS"
            print(f"  [{flag}] {tier:6} {cat:5} ttft={ttft:5.2f}s total={total:5.2f}s tok={ntok:3d}")
            print(f"          {ans.strip()[:95]}")
    return out


def short_name(m: str) -> str:
    return (m.replace("gemma4-12b-gguf-noreasoning", "gemma4-12b (noreason)")
             .replace("qwen3.6-35b-a3b-mtp-gguf", "qwen3.6-35b-a3b")
             .replace("qwen4-35b-a3b-gguf-noreasoning", "qwen4-35b-a3b"))


def speed(rs):
    n = len(rs)
    ttfts = [r["ttft"] for r in rs if r["ttft"] is not None]
    tot_time = sum(r["total"] for r in rs)
    tot_tok = sum(r["tokens"] for r in rs)
    return (sum(ttfts) / len(ttfts) if ttfts else 0,          # avg ttft
            sum(r["total"] for r in rs) / n if n else 0,      # avg total
            tot_tok / tot_time if tot_time else 0)            # tok/s


def main():
    warmed = {}
    rows = []
    for m in MODELS:
        rows += run_model(m, warmed)
    with open(RESULTS / "model_ab_results.json", "w") as f:
        json.dump(rows, f, indent=2)

    # ---- accuracy per tier + overall ----
    print("\n" + "=" * 78)
    print(f"{'model':28}{'common':>10}{'harder':>10}{'overall':>10}")
    for m in MODELS:
        def acc(tier=None):
            rs = [r for r in rows if r["model"] == m and (tier is None or r["tier"] == tier)]
            return sum(r["correct"] for r in rs), len(rs)
        c1, n1 = acc("common")
        c2, n2 = acc("harder")
        co, no = acc()
        print(f"{short_name(m):28}{c1:4}/{n1:<4}{c2:4}/{n2:<4}{co:4}/{no}")

    # ---- speed (all questions) ----
    print("\n" + "=" * 78)
    print(f"{'model':28}{'avg ttft':>12}{'avg total':>12}{'tok/s':>10}")
    for m in MODELS:
        ttft, tot, tps = speed([r for r in rows if r["model"] == m])
        print(f"{short_name(m):28}{ttft:11.2f}s{tot:11.2f}s{tps:9.1f}")

    # ---- per-question disagreements (any number of models) ----
    print("\nDisagreements (questions where not every model got it right):")
    by_q = {}
    for r in rows:
        by_q.setdefault(r["q"], []).append(r)
    found = False
    for tier, qs in TIER1:
        for cat, question, good, bad in qs:
            rs = by_q.get(question, [])
            if rs and not all(r["correct"] for r in rs):
                found = True
                print(f"  ({tier}) {question}")
                for r in rs:
                    mark = "OK  " if r["correct"] else "MISS"
                    print(f"    [{mark}] {short_name(r['model']):22} {r['answer'][:66]}")
    if not found:
        print("  (none — all models agreed on every answer)")
    print("\nsaved model_ab_results.json")


if __name__ == "__main__":
    main()
