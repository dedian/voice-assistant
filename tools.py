"""Tool registry for the voice assistant.

Each tool is a plain Python function decorated with @tool(name, description, params).
The decorator attaches an OpenAI-style JSON schema; TOOLS holds every registered tool.

To add a tool: write a function that returns a dict (structured data), decorate it,
and it's immediately available to the model. To send schemas to the API: tools_schema().
To execute a call from the model: dispatch(tool_call) -> result string.

Tool results are dicts so the LLM can phrase them for speech; raw data is never spoken.
"""
import json
import requests
from datetime import datetime
from zoneinfo import ZoneInfo

SEARXNG_URL = "http://localhost:8888"
CRAWL4AI_URL = "http://localhost:11235"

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
                    "Leave empty to use the assistant's local time."
                ),
            }
        },
        "required": [],
    },
)
def get_time(timezone=""):
    tz_name = (timezone or "").strip() or _local_tz()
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


def _local_tz():
    try:
        return str(datetime.now().astimezone().tzinfo)
    except Exception:
        return "UTC"


@tool(
    "web_search",
    "Search the web. Use this for current events, recent news, or any fact you're not confident about or that may have changed. Returns the top results with titles and short snippets.",
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "A short search query — a few words, like a search-engine query.",
            }
        },
        "required": ["query"],
    },
)
def web_search(query=""):
    q = (query or "").strip()
    if not q:
        return {"query": q, "results": []}
    r = requests.get(f"{SEARXNG_URL}/search", params={"q": q, "format": "json"}, timeout=15)
    data = r.json()
    top = data.get("results", [])[:3]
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
