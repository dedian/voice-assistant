"""Tool registry for the voice assistant.

Each tool is a plain Python function decorated with @tool(name, description, params).
The decorator attaches an OpenAI-style JSON schema; TOOLS holds every registered tool.

To add a tool: write a function that returns a dict (structured data), decorate it,
and it's immediately available to the model. To send schemas to the API: tools_schema().
To execute a call from the model: dispatch(tool_call) -> result string.

Tool results are dicts so the LLM can phrase them for speech; raw data is never spoken.
"""
import json
import re
import html
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import requests
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

SEARXNG_URL = "http://localhost:8888"
CRAWL4AI_URL = "http://localhost:11235"
SEARCH_MAX_RESULTS = 10  # search hits handed to the model (was 3; more = better recall, small token cost)

TOOLS = []       # OpenAI-format schema dicts (sent to the API)
_FUNCS = {}      # name -> python function (used for dispatch)


def tool(name, description, parameters):
    """Register a function as an OpenAI-style callable tool."""
    def deco(fn):
        _FUNCS[name] = fn
        TOOLS.append({
            "type": "function",
            "function": {
                "name": name,
                "description": description,
                "parameters": parameters,
            },
        })
        return fn
    return deco


def tools_schema():
    """The tool list in OpenAI function-calling format."""
    return TOOLS


@tool(
    "get_time",
    "Get the current date and time. Call this whenever the user asks what time, day, or date it is.",
    {
        "type": "object",
        "properties": {
            "timezone": {
                "type": "string",
                "description": (
                    "IANA timezone name, e.g. 'America/Chicago' or 'Europe/London'. "
                    "Leave empty to use the household timezone (America/Chicago)."
                ),
            }
        },
        "required": [],
    },
)
def get_time(timezone=""):
    tz_name = (timezone or "").strip() or WEATHER_TZ  # household timezone, not the machine's
    try:
        now = datetime.now(ZoneInfo(tz_name))
    except Exception:
        # Unknown timezone name -> fall back to local so the tool never hard-fails.
        now = datetime.now().astimezone()
        tz_name = f"{tz_name} (unknown, used local)"
    return {
        "time": now.strftime("%I:%M %p").lstrip("0"),
        "date": now.strftime("%A, %B %-d, %Y"),
        "timezone": str(now.tzinfo),
    }



def _searx_search(params):
    r = requests.get(f"{SEARXNG_URL}/search", params=params, timeout=15)
    return r.json()


@tool(
    "web_search",
    "Search the web. Use this for current events, recent news, or any fact you're not confident about or that may have changed. Returns the top results with titles and short snippets. For 'today'/'recent'/'latest'/'this week'/'this month'/'this year' questions, set time_range so the results are fresh. When the answer depends on the year, include the current year in the query (e.g. 'box office gross 2026').",
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short search query — a few words, like a search-engine query.",
            },
            "time_range": {
                "type": "string",
                "enum": ["day", "week", "month", "year"],
                "description": (
                    "Optional. Restrict to results from this window. Use for recency: "
                    "'today' -> day; 'recent'/'latest' -> week; 'this week' -> week; "
                    "'this month' -> month; 'this year' -> year. Omit for general facts."
                ),
            },
        },
        "required": ["query"],
    },
)
def web_search(query="", time_range=""):
    q = (query or "").strip()
    if not q:
        return {"query": q, "results": []}
    params = {"q": q, "format": "json"}
    tr = (time_range or "").strip().lower()
    use_tr = tr in ("day", "week", "month", "year")
    if use_tr:
        params["time_range"] = tr
    data = _searx_search(params)
    # SearXNG's time_range is a recency filter (results published in the past
    # N days). It works for generic queries but can zero out specific or
    # long-tail ones — e.g. a query with an explicit date like "December 12
    # 2026" conflicts with the past-week filter and returns nothing. If the
    # filtered search came back empty, retry without it so we still hand the
    # model results instead of an empty list.
    if use_tr and not data.get("results"):
        params.pop("time_range")
        data = _searx_search(params)
    top = data.get("results", [])[:SEARCH_MAX_RESULTS]
    return {
        "query": q,
        "results": [
            {"title": x.get("title", ""), "url": x.get("url", ""), "snippet": x.get("content", "")[:300]}
            for x in top
        ],
    }


@tool(
    "web_crawl",
    "Read a web page in full (as markdown). Use this after web_search when a snippet isn't enough to answer — pass the URL to read. Returns the page text (truncated).",
    {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "The full URL to read, e.g. https://example.com/page.",
            }
        },
        "required": ["url"],
    },
)
def web_crawl(url=""):
    u = (url or "").strip()
    if not u:
        return {"url": u, "text": ""}
    r = requests.post(f"{CRAWL4AI_URL}/md", json={"url": u}, timeout=30)
    data = r.json()
    md = data.get("markdown", "") or ""
    return {"url": u, "text": md[:2500]}


# --- News (Google News + BBC top stories via RSS, no API keys) ---
# Fixed at the top 5 per provider on purpose: the result is read aloud, so a
# bigger list just costs tokens the model can't speak. No "give me more" knob.
NEWS_MAX_PER_SOURCE = 5
GOOGLE_NEWS_RSS = "https://news.google.com/rss?hl=en-US&gl=US&ceid=US:en"
BBC_NEWS_RSS = "https://feeds.bbci.co.uk/news/rss.xml"
# BBC marks publication with a Dublin-Core namespaced date; Google uses plain pubDate.
_BBC_DATE = "{http://purl.org/dc/elements/1.1/}date"


def _rss_headlines(url, timeout=10, retries=1, retry_delay=1.0):
    """Fetch one RSS feed; return up to NEWS_MAX_PER_SOURCE headline dicts.

    Google News RSS intermittently answers 200 with an empty channel (and
    occasional 429s/timeouts), so a failed or empty fetch is retried once.
    Raises if it still fails — the caller degrades that source to a note.
    """
    last_err = "feed returned no items"
    for attempt in range(retries + 1):
        try:
            r = requests.get(url, headers={"User-Agent": "Mozilla/5.0 (pi-assistant)"}, timeout=timeout)
            r.raise_for_status()
            items = ET.fromstring(r.content).findall(".//item")[:NEWS_MAX_PER_SOURCE]
            if not items:
                raise ValueError("feed returned no items")
            out = []
            for item in items:
                desc = html.unescape(re.sub(r"<[^>]+>", "", item.findtext("description") or "")).strip()
                out.append({
                    "title": (item.findtext("title") or "").strip() or "Untitled",
                    "url": (item.findtext("link") or "").strip(),
                    "summary": desc[:300] + ("..." if len(desc) > 300 else ""),
                    "published": (item.findtext("pubDate") or item.findtext(_BBC_DATE) or "").strip(),
                })
            return out
        except Exception as e:
            last_err = str(e) or type(e).__name__
        if attempt < retries:
            time.sleep(retry_delay)
    raise RuntimeError(last_err)


@tool(
    "fetch_news",
    "Fetch today's top news headlines from Google News and BBC News (top 5 from each). "
    "Use when the user asks what the news is, what's happening, or for top headlines — "
    "instead of web-searching for news. Returns headlines with titles, short summaries, "
    "source URLs, and publication times.",
    {
        "type": "object",
        "properties": {},
        "required": [],
    },
)
def fetch_news():
    # Fetch both feeds in parallel so a slow one doesn't double the wait; a
    # failing feed degrades to a note instead of failing the whole call.
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {"google": pool.submit(_rss_headlines, GOOGLE_NEWS_RSS),
                "bbc": pool.submit(_rss_headlines, BBC_NEWS_RSS)}
    out = {}
    notes = []
    for source, fut in futs.items():
        try:
            out[source] = fut.result()
        except Exception as e:
            out[source] = []
            notes.append(f"{source} feed failed: {e}")
    if notes:
        out["note"] = " ".join(notes)
    return out


# --- Weather (Open-Meteo: free, no API key, ~16-day forecast) ---
# Hardcoded location for now: Rochester, MN.
WEATHER_LAT, WEATHER_LON = 44.0216, -92.4699
WEATHER_TZ = "America/Chicago"
WEATHER_LABEL = "Rochester, MN"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_MAX_DAYS = 16  # forecast horizon; cap a span here so a wide range can't 400 the API
# NBM CONUS is the NOAA National Blend of Models -- the same blend NWS/Google serve
# in the US, so its temps and precip match theirs best. It's CONUS-only, so the
# request falls back to the automatic best-match model if it's unavailable.
WEATHER_MODELS = "ncep_nbm_conus"

# WMO weather interpretation code -> short spoken-friendly phrase.
_WMO = {
    0: "clear and sunny", 1: "mainly clear", 2: "partly cloudy", 3: "overcast",
    45: "foggy", 48: "foggy",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
    56: "freezing drizzle", 57: "freezing drizzle",
    61: "light rain", 63: "rain", 65: "heavy rain",
    66: "freezing rain", 67: "freezing rain",
    71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow",
    80: "rain showers", 81: "rain showers", 82: "heavy rain showers",
    85: "snow showers", 86: "heavy snow showers",
    95: "thunderstorms", 96: "thunderstorms with hail", 99: "thunderstorms with hail",
}
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")


def _resolve_date(s, today):
    """Resolve a model-supplied date to a YYYY-MM-DD string.

    Accepts ISO dates, common relative words, and weekday names; falls back to
    today on anything unparseable so the tool never hard-fails.
    """
    s = (s or "").strip().lower()
    if not s or s in ("today", "now", "tonight"):
        return today.isoformat()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    if s in ("tomorrow", "tom", "tmr"):
        return (today + timedelta(days=1)).isoformat()
    if s in ("day after tomorrow", "the day after tomorrow"):
        return (today + timedelta(days=2)).isoformat()
    if s == "yesterday":
        return (today - timedelta(days=1)).isoformat()
    if s == "this week":
        return today.isoformat()
    if s == "next week":
        return (today + timedelta(days=7)).isoformat()
    for i, name in enumerate(_WEEKDAYS):
        if name in s or name[:3] in s:
            return (today + timedelta(days=(i - today.weekday()) % 7)).isoformat()
    for fmt in ("%m/%d/%Y", "%m/%d", "%B %d, %Y", "%B %d", "%b %d"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return today.isoformat()


def _fetch_daily(params):
    """Query Open-Meteo, preferring the NWS NBM CONUS blend, falling back to the automatic
    best-match model. Returns the parsed JSON dict (or {} if unreachable/empty)."""
    for model in (WEATHER_MODELS, None):
        p = dict(params)
        if model:
            p["models"] = model
        try:
            r = requests.get(OPEN_METEO_URL, params=p, timeout=15)
            r.raise_for_status()
            data = r.json()
        except Exception:
            continue
        if (data.get("daily") or {}).get("time"):
            return data
    return {}


def _day_record(d, i):
    """One day's record, or None if that day is beyond the model's data horizon (nulls)."""
    hi = d["temperature_2m_max"][i]
    lo = d["temperature_2m_min"][i]
    if hi is None or lo is None:
        return None
    wind = d["windspeed_10m_max"][i]
    return {
        "date": d["time"][i],
        "weekday": datetime.strptime(d["time"][i], "%Y-%m-%d").strftime("%A"),
        "high_f": round(hi),
        "low_f": round(lo),
        "precip_chance_pct": d["precipitation_probability_max"][i],
        "condition": _WMO.get(d["weathercode"][i], "mixed"),
        "wind_mph": round(wind) if wind is not None else None,
    }


def _data_horizon(today, max_end):
    """Last calendar day with forecast data within today..max_end (for 'beyond horizon' notes)."""
    params = {
        "latitude": WEATHER_LAT, "longitude": WEATHER_LON,
        "daily": "temperature_2m_max", "timezone": WEATHER_TZ,
        "start_date": today.isoformat(), "end_date": max_end.isoformat(),
    }
    d = (_fetch_daily(params) or {}).get("daily")
    if not d:
        return "unknown"
    last = None
    for i in range(len(d["time"])):
        if d["temperature_2m_max"][i] is not None:
            last = d["time"][i]
    return last or "today"


@tool(
    "get_weather",
    "Weather forecast for Rochester, MN (no location argument needed). Use this whenever the "
    "user asks about the weather, temperature, rain or chance of rain, wind, or what to wear "
    "(the household's local weather). If they ask about a different city, say you only cover "
    "Rochester and offer a web search instead. "
    "Today's date is provided in the context; compute the target date(s) from it and pass ISO dates "
    "(YYYY-MM-DD; 'today' and 'tomorrow' also work). For one day, pass start_date only. For a span (e.g. 'this week'), pass both "
    "start_date and end_date (inclusive). With no arguments it returns today. The tool "
    "reports the actual available range (about ten days ahead); a date beyond the data "
    "horizon is reported as such rather than failing.",
    {
        "type": "object",
        "properties": {
            "start_date": {
                "type": "string",
                "description": "First day, YYYY-MM-DD. Default: today. 'today'/'tomorrow' also accepted.",
            },
            "end_date": {
                "type": "string",
                "description": "Last day, YYYY-MM-DD, inclusive. Default: start_date.",
            },
        },
        "required": [],
    },
)
def get_weather(start_date="", end_date=""):
    today = datetime.now(ZoneInfo(WEATHER_TZ)).date()
    start = _resolve_date(start_date, today)
    end = _resolve_date(end_date, today) if (end_date or "").strip() else start
    if end < start:  # ISO strings compare lexicographically
        start, end = end, start
    start_d = datetime.strptime(start, "%Y-%m-%d").date()
    end_d = datetime.strptime(end, "%Y-%m-%d").date()
    # The forecast horizon is measured from TODAY (a latent bug had it from start_date).
    max_end = today + timedelta(days=WEATHER_MAX_DAYS - 1)
    clamped = end_d > max_end
    if clamped:
        end_d = max_end
    if start_d > max_end:  # entirely beyond the hard cap
        horizon = _data_horizon(today, max_end)
        return {"location": WEATHER_LABEL, "days": [],
                "note": f"{start} is beyond the {WEATHER_MAX_DAYS}-day forecast cap; the model's "
                        f"data currently ends {horizon}. Ask again closer to the date."}
    params = {
        "latitude": WEATHER_LAT, "longitude": WEATHER_LON,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max,weathercode,windspeed_10m_max",
        "timezone": WEATHER_TZ,
        "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
        "start_date": start, "end_date": end_d.isoformat(),
    }
    data = _fetch_daily(params)
    d = data.get("daily")
    if not d or "time" not in d:
        reason = data.get("reason") or "couldn't reach the weather service"
        return {"location": WEATHER_LABEL, "error": reason}
    days = []
    last_with_data = None
    for i in range(len(d["time"])):
        rec = _day_record(d, i)
        if rec:  # skip days beyond the model's data horizon (nulls)
            days.append(rec)
            last_with_data = rec["date"]
    out = {"location": WEATHER_LABEL, "days": days}
    notes = []
    if clamped:
        notes.append(f"range capped at {WEATHER_MAX_DAYS} days (the forecast horizon)")
    if not days:
        horizon = _data_horizon(today, max_end)
        notes.append(f"no forecast data for {start} through {end_d.isoformat()}; the model's "
                     f"data currently ends {horizon}. Ask again once the date is within ~10 days.")
    elif last_with_data and last_with_data < end_d.isoformat():
        notes.append(f"forecast available through {last_with_data}; later requested dates had no data yet")
    if notes:
        out["note"] = " ".join(notes)
    return out


# --- Morning briefing (composite: today+tomorrow weather + top news) ---
# One call instead of two tool round-trips: the model gets weather + headlines
# in a single result and summarizes them in one spoken pass (weather first,
# then the biggest stories). Both sub-calls are existing tools, so this adds
# no new data sources — it just saves an LLM round-trip and a bridge phrase.

@tool(
    "morning_briefing",
    "Fetch a morning briefing in a single call: today's and tomorrow's weather plus today's top "
    "news headlines (Google News + BBC, top 5 each). Use this when the user asks for a briefing, "
    "'what's up', 'what's going on today', or a quick summary of the day — instead of calling "
    "get_weather and fetch_news separately. Summarize the result into a short spoken pattern: "
    "weather first (highs/lows, rain chance, anything worth planning around), then the biggest "
    "stories, one line each. Don't read the full lists item by item.",
    {
        "type": "object",
        "properties": {},
        "required": [],
    },
)
def morning_briefing():
    # Run both in parallel: weather is one Open-Meteo call, news is two RSS
    # fetches (already parallel inside fetch_news). A failing side degrades to
    # its own error dict, same as calling the tools directly.
    with ThreadPoolExecutor(max_workers=2) as pool:
        wf = pool.submit(get_weather, "today", "tomorrow")
        nf = pool.submit(fetch_news)
    return {"weather": wf.result(), "news": nf.result()}


def dispatch(tool_call):
    """Execute a tool call dict from the model. Returns (result_dict, error_str|None)."""
    name = tool_call["function"]["name"]
    fn = _FUNCS.get(name)
    if fn is None:
        return None, f"unknown tool: {name}"
    try:
        args = json.loads(tool_call["function"].get("arguments") or "{}")
    except json.JSONDecodeError as e:
        return None, f"bad arguments for {name}: {e}"
    try:
        result = fn(**args)
    except TypeError as e:
        return None, f"wrong arguments for {name}: {e}"
    except Exception as e:  # tool must never crash the chat loop
        return None, f"{name} failed: {e}"
    return result, None
