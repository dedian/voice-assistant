# Prompt self-critique loop — convergence log

Model: `qwen4-35b-a3b-gguf-call` (reasoning on), temp 0.3, via llama-swap :8001
Harness: `experiments/prompt_selfcritique.py` (mirrors `server.py`: prompt + "Today is …" + 5 tool schemas)
Scope: `system_prompt.txt` + tool descriptions in `tools.py` only. Backups: `*.bak-20261216`.
Stop rule: stop when findings are restatements/trivialities (not literal "all clear").

## Round 1 — findings (all verified real against code)
1. "No URLs" rule vs web_search/web_crawl returning URLs — no strip instruction.
2. `(pause)` mixed into sentiment-tag list; conflicted with "never on plain factual answers".
3. 1–3 sentence cap vs multi-part answers (news, forecasts).
4. `get_time` empty timezone = "assistant's local time" — undefined (it's machine TZ).
5. `get_weather` hardcoded Rochester, MN — no guidance for other-location questions.
6. "Numbers the way they're said" didn't cover dates, phone numbers, IDs.
7. Gaps: no locale/units profile; no search-vs-crawl precedence; no identity-disclosure rule.
Plus a typo the model missed: line 1 "…asks for depth**. or narrating tool-use.**"

## Round 1 edits
Prompt: full rewrite — typo fixed; URL-strip rule added; (pause) split into its own pacing bullet;
cap raised to ~5 for multi-item; Rochester-only guidance; date/phone/ID speech rules;
identity line ("you're Betty… don't volunteer model details"); household conventions line (F/mi/12h);
narration exempt from cap; empty-result guidance.
tools.py: `get_time` default TZ → "household timezone (America/Chicago)"; `get_weather` →
"(the household's local weather). If they ask about a different city, say you only cover Rochester
and offer a web search instead."; date wording → "provided in the context".

## Round 2 — findings
Cap still fuzzy ("what to do in between"); (pause) still read as conflicting; "This prompt states
today's date" wording; "recent" → day-or-week tiebreaker; fetch_news duplicated output-style rules;
no year/range convention; no currency.
Edits: cap rephrased; "(pause) … unlike the sentiment tags, it's fine even in factual answers";
fetch_news "Speak the stories plainly; no URLs." removed (global rules cover it);
time_range → "'today' -> day; 'recent'/'latest' -> week"; "US dollars" added;
dates: month name + "the 14th through the 16th" ranges.

## Round 3 — findings
web_search main description missed "this year"; "five" per-item vs total + no bound for depth;
URL rule "stated twice" (model: redundant but consistent); no empty-tool-result guidance;
Chicago/Rochester coupling (model: "fine in practice" — not a defect).
Edits: web_search recency list now "'today'/'recent'/'latest'/'this week'/'this month'/'this year'";
cap → "…up to about five short sentences total …, and a bit longer only when the user asks for depth";
"If a tool fails **or comes back empty** …".

## Round 4 — findings (all minor)
Cap "three overlapping rules, pick one ladder"; (pause) "sits inside the sentiment paragraph"
(misread — it's a separate bullet); date-assumption note; "~10 days + tool reports range" circularity;
time_range missing past-date case; "two gigabytes" example odd.
Edits: cap consolidated to one ladder sentence; weather horizon line simplified to
"The tool reports the actual available range (about ten days ahead); a date beyond the data
horizon is reported as such rather than failing."

## Round 5 — findings
10-day forecast doesn't fit the 5-sentence cap (root: long ranges shouldn't be read item-by-item);
get_weather "pass ISO dates" vs parameter accepting today/tomorrow; currency; "genuinely ambiguous"
doing a lot of work; (pause) misread again.
Edits: new rule — "Long tool results (like a multi-day forecast) get summarized into the pattern —
'highs in the 40s all week, rain Wednesday' — not read item by item."; get_weather:
"(YYYY-MM-DD; 'today' and 'tomorrow' also work)".

## Round 6 — findings
"how much longer" (intentionally open); "add the year when it matters" subjective; timezone only
implicit; identity-if-asked-directly (design call, left to user); weather "worth stating explicitly"
(already stated).
Edits: "add the year if it isn't the current year"; conventions line → "…, US dollars, America/Chicago time."

## Round 7 — findings: none actionable (STOP)
- "10-day forecast vs cap" — restatement of the Round-5 item; the summarize-patterns rule exists,
  model missed it.
- "Date hardcoded, could drift past midnight" — harness-level (server.py injects the date at
  startup), not prompt text; flagged for the user, no change.
- "No fetch_news vs web_search vs web_crawl precedence" — precedence is in the tool descriptions
  (fetch_news: "instead of web-searching for news"; web_crawl: "Use after web_search …").
- "About ten days is vague" — horizon genuinely varies; tool reports the actual range.
- Percentages/ratios/"zero fluff vs narration" — trivial/intentional.
Model's own verdict: "Nothing outright contradicts."

## Post-loop code review (same session)
- **Midnight date drift — fixed:** `server.py` built the system prompt once at startup; the
  "Today is …" suffix went stale for any session crossing midnight. `Brain._maybe_reload_system`
  (called per turn) now also rebuilds when `date.today()` != the date used at last build.
- **`get_time` default TZ — fixed:** was the machine's local TZ (description said
  America/Chicago — true only by host coincidence). Now defaults to `WEATHER_TZ`;
  `_local_tz()` removed.
- **Weather horizon — verified:** live Open-Meteo probe (ncep_nbm_conus, 16-day span) returned
  data for exactly 10 days, days 11–15 null. Description kept at "about ten days ahead";
  `WEATHER_MAX_DAYS = 16` is just the span cap, nulls are skipped by the tool.

## Outcome
7 runs, ~3.5 min of inference. Net: prompt rewritten once + 22 targeted edits across 6 rounds;
findings went from 7 substantive → 0 actionable. Final prompt MD5: see below.
Open items left for the user (not prompt-text): midnight date drift in server.py; identity answer
if the user presses past "don't volunteer model details"; fetch_news source/time control (tool
capability, not prompt).
