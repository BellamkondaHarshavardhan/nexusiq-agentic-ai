"""Public web search agent backed by Tavily."""
from __future__ import annotations

from .context import AgentContext
from ..web_search import tavily_search


def web_agent(state: dict, ctx: AgentContext) -> dict:
    result = tavily_search(state["standalone_question"], ctx.settings.tavily_api_key)
    sources = []
    blocks = []
    for index, item in enumerate(result.get("results", []), start=1):
        source = {"id": f"W{index}", **item}
        sources.append(source)
        published = f"\nPublished: {source['published_date']}" if source.get("published_date") else ""
        blocks.append(
            f"[{source['id']}] {source['title']}{published}\n"
            f"URL: {source['url']}\n{source['content']}"
        )
    web = {
        "query": result.get("query", state["standalone_question"]),
        "results": sources,
        "context": "\n\n".join(blocks),
        "error": result.get("error", ""),
    }
    if web["error"]:
        detail = web["error"]
    else:
        detail = f"found {len(sources)} public web sources"
    return {"web": web, "_detail": detail}
