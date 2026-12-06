"""Tavily web search integration."""
from __future__ import annotations

import json
import logging
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

log = logging.getLogger("nexusiq.web_search")
TAVILY_SEARCH_URL = "https://api.tavily.com/search"


def tavily_search(query: str, api_key: str) -> dict:
    if not api_key:
        return {"error": "Web search is not configured. Set TAVILY_API_KEY in .env.", "results": []}
    if not query.strip():
        return {"error": "Web search needs a non-empty query.", "results": []}

    payload = {
        "api_key": api_key,
        "query": query[:500],
        "topic": "general",
        "search_depth": "basic",
        "max_results": 5,
        "include_answer": False,
        "include_raw_content": False,
    }
    request = Request(
        TAVILY_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Accept": "application/json", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        log.warning("Tavily search returned HTTP %s", exc.code)
        return {"error": f"Web search provider returned HTTP {exc.code}.", "results": []}
    except (URLError, TimeoutError) as exc:
        log.warning("Could not connect to Tavily: %s", exc)
        return {"error": "Could not connect to Tavily web search.", "results": []}
    except (UnicodeDecodeError, json.JSONDecodeError):
        log.warning("Tavily returned an invalid response")
        return {"error": "Tavily returned an invalid response.", "results": []}

    if not isinstance(data, dict):
        return {"error": "Tavily returned an invalid response.", "results": []}
    if data.get("error"):
        log.warning("Tavily reported a search error")
        return {"error": "Tavily could not complete the web search.", "results": []}

    results = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        try:
            parsed_url = urlsplit(url)
        except ValueError:
            continue
        if len(url) > 2048 or parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            continue
        results.append({
            "title": str(item.get("title") or url)[:300],
            "url": url,
            "content": str(item.get("content") or "")[:2000],
            "published_date": str(item.get("published_date") or ""),
        })
    return {"query": payload["query"], "results": results}
