"""Real-web-search environment for the live-tools demo.

Exposes a single tool, `web_search`, backed by the ddgs (DuckDuckGo) library —
no API key, no auth. Web fetching is intentionally delegated to MCP's official
fetch server; this module only handles search so the live-tools suite has a
clean split: Local @tool for search, MCP servers for fetch + filesystem.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from src.environment.basic_env import BasicEnvironment, log_tool_call


class RealWebEnvironment(BasicEnvironment):
    """Minimal environment providing real DuckDuckGo web search."""

    def __init__(self):
        super().__init__(app_name="real_web")
        self._initialized = True

    @log_tool_call
    def web_search(self, query: str, max_results: int = 5) -> str:
        """Search the web via DuckDuckGo and return a list of results.

        Each result includes a title, URL, and short snippet. Use this to
        find relevant pages, then fetch their content with the `fetch` tool.

        Args:
            query: Natural-language search query.
            max_results: Maximum number of results to return (1 – 10).
        """
        try:
            from ddgs import DDGS
        except ImportError:  # pragma: no cover
            return "Error: ddgs package not installed."

        n = max(1, min(10, int(max_results)))
        try:
            results = list(DDGS().text(query, max_results=n))
        except Exception as e:
            return f"Search error: {e}"

        if not results:
            return "No results."

        lines = []
        for i, r in enumerate(results, 1):
            title = (r.get("title") or "").strip()
            url = r.get("href") or r.get("url") or ""
            body = (r.get("body") or r.get("description") or "").strip()
            body = body[:240] + ("…" if len(body) > 240 else "")
            lines.append(f"{i}. {title}\n   {url}\n   {body}")
        return "\n\n".join(lines)
