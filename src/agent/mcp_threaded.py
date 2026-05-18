"""Threaded MCP tool source with a persistent asyncio event loop.

The existing MCPToolSource in src.agent.react.agent wraps each call in
asyncio.run(), which creates and tears down a new event loop per call. That
breaks MCP session reuse because the session streams are bound to the loop
that created them.

ThreadedMCPToolSource fixes this by running a dedicated asyncio loop in a
background thread for the lifetime of the source. All MCP operations are
submitted via asyncio.run_coroutine_threadsafe() so they run on the same loop
that owns the streams.

Use cases: integrating real MCP servers (mcp-server-fetch, filesystem,
etc.) into the ReAct agent while keeping the ToolSource interface sync.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, Dict, List, Optional

from src.agent.react.agent import ToolSource


class ThreadedMCPToolSource(ToolSource):
    """An MCP stdio/sse tool source with a persistent asyncio loop.

    Usage:
        src = ThreadedMCPToolSource(
            transport="stdio",
            command="env/bin/python",
            args=["-m", "mcp_server_fetch"],
            label="fetch",
        )
        src.start()
        tools = src.discover()
        result = src.execute("fetch", {"url": "https://example.com"})
        src.close()
    """

    def __init__(
        self,
        transport: str = "stdio",
        label: Optional[str] = None,
        call_timeout: float = 60.0,
        **kwargs,
    ):
        self._transport = transport
        self._label = label or "mcp"
        self._kwargs = kwargs
        self._call_timeout = call_timeout

        self._tool_infos: List[Dict[str, Any]] = []
        self._session = None
        self._client_ctx = None
        self._session_ctx = None

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._ready = threading.Event()
        self._started = False

    # ---- lifecycle -------------------------------------------------------

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            loop.close()

    def _submit(self, coro, timeout: Optional[float] = None):
        if self._loop is None:
            raise RuntimeError("MCP loop not running; call start() first")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout if timeout is not None else self._call_timeout)

    def start(self) -> None:
        """Spawn the loop thread, connect to the MCP server, list its tools."""
        if self._started:
            return
        self._thread = threading.Thread(
            target=self._run_loop,
            daemon=True,
            name=f"mcp-{self._label}",
        )
        self._thread.start()
        self._ready.wait()
        self._submit(self._ainit(), timeout=30.0)
        self._started = True

    async def _ainit(self) -> None:
        from mcp import ClientSession
        from mcp.client.stdio import stdio_client

        if self._transport == "stdio":
            from mcp import StdioServerParameters
            params = StdioServerParameters(
                command=self._kwargs["command"],
                args=self._kwargs.get("args", []),
                env=self._kwargs.get("env"),
            )
            self._client_ctx = stdio_client(params)
        elif self._transport == "sse":
            from mcp.client.sse import sse_client
            self._client_ctx = sse_client(url=self._kwargs["url"])
        else:
            raise ValueError(f"Unsupported MCP transport: {self._transport!r}")

        read, write = await self._client_ctx.__aenter__()
        self._session_ctx = ClientSession(read, write)
        self._session = await self._session_ctx.__aenter__()
        await self._session.initialize()
        result = await self._session.list_tools()
        self._tool_infos = [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.inputSchema,
            }
            for t in result.tools
        ]

    def close(self) -> None:
        """Tear down the MCP session and stop the loop thread."""
        if self._loop is None:
            return

        async def _cleanup():
            if self._session_ctx is not None:
                try:
                    await self._session_ctx.__aexit__(None, None, None)
                except Exception:
                    pass
            if self._client_ctx is not None:
                try:
                    await self._client_ctx.__aexit__(None, None, None)
                except Exception:
                    pass

        try:
            asyncio.run_coroutine_threadsafe(_cleanup(), self._loop).result(timeout=10.0)
        except Exception:
            pass

        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        self._loop = None
        self._thread = None
        self._started = False

    # ---- ToolSource interface --------------------------------------------

    def discover(self) -> List[Dict[str, Any]]:
        if not self._started:
            self.start()
        return list(self._tool_infos)

    def execute(self, name: str, args: dict) -> Any:
        if not self._started:
            self.start()
        return self._submit(self._acall(name, args))

    async def _acall(self, name: str, args: dict) -> str:
        if self._session is None:
            raise RuntimeError("MCP session not initialized")
        result = await self._session.call_tool(name, arguments=args)
        parts: List[str] = []
        for block in result.content:
            text = getattr(block, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(block))
        return "\n".join(parts) if parts else ""
