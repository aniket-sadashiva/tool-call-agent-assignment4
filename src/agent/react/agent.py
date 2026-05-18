"""
ReAct Agent that dynamically discovers @tool-decorated methods on an Environment
and supports both Anthropic and OpenAI as LLM providers.
"""

import json
import inspect
from abc import ABC, abstractmethod
from typing import Any, Callable, get_type_hints

from pydantic import create_model, Field, ValidationError

from src.agent.providers.provider import LLMProvider, OpenAIProvider
from src.agent.react.prompts import get_prompt
from src.environment.basic_env import tool


# ---------------------------------------------------------------------------
# 1. Tool source abstraction
# ---------------------------------------------------------------------------

class ToolSource(ABC):
    """
    Abstract interface for anything that provides tools to the agent.
    Implementations: local @tool-decorated env, MCP server, or a composite.
    """

    @abstractmethod
    def discover(self) -> list[dict]:
        """Return a list of tool info dicts: {name, description, input_schema}."""

    @abstractmethod
    def execute(self, name: str, args: dict) -> Any:
        """Execute a tool by name with the given arguments. Returns the result."""


class LocalToolSource(ToolSource):
    """Discovers and executes @tool-decorated methods on a local Python object."""

    def __init__(self, env: object):
        self._tool_map: dict[str, Callable] = {}
        self._tool_validators: dict[str, Any] = {}
        self._tool_infos: list[dict] = []
        self._extract(env)

    def _extract(self, env: object):
        for name, method in inspect.getmembers(env, predicate=inspect.ismethod):
            if not getattr(method, "_is_tool", False):
                continue

            sig = inspect.signature(method)
            hints = get_type_hints(method)
            param_descriptions = getattr(method, "_param_descriptions", {})

            field_definitions: dict[str, Any] = {}
            for param_name, param in sig.parameters.items():
                if param_name == "self":
                    continue
                annotation = hints.get(param_name, str)
                desc = param_descriptions.get(param_name)
                if param.default is inspect.Parameter.empty:
                    field_definitions[param_name] = (
                        annotation,
                        Field(..., description=desc) if desc else ...,
                    )
                else:
                    field_definitions[param_name] = (
                        annotation,
                        Field(default=param.default, description=desc) if desc else param.default,
                    )

            dynamic_model = create_model(f"{name}_params", **field_definitions)
            input_schema = dynamic_model.model_json_schema()
            input_schema.pop("title", None)
            input_schema.pop("$defs", None)

            self._tool_infos.append({
                "name": name,
                "description": method._tool_description,
                "input_schema": input_schema,
            })
            self._tool_map[name] = method
            self._tool_validators[name] = dynamic_model

    def discover(self) -> list[dict]:
        return self._tool_infos

    def execute(self, name: str, args: dict) -> Any:
        fn = self._tool_map.get(name)
        validator = self._tool_validators.get(name)
        if fn is None:
            raise KeyError(f"Unknown tool '{name}'")
        validated = validator.model_validate(args)
        return fn(**validated.model_dump())


class MCPToolSource(ToolSource):
    """
    Discovers and executes tools from an MCP server.

    Requires: `pip install mcp`

    Usage:
        # Stdio transport (e.g. a local MCP server binary)
        source = MCPToolSource(
            transport="stdio",
            command="npx",
            args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
        )

        # SSE transport (e.g. a remote MCP server)
        source = MCPToolSource(transport="sse", url="http://localhost:8080/sse")
    """

    def __init__(self, transport: str = "stdio", **kwargs):
        self._transport = transport
        self._kwargs = kwargs
        self._tool_infos: list[dict] = []
        # These are set up lazily when discover() or execute() are called
        self._session = None
        self._client_ctx = None
        self._session_ctx = None

    async def _ensure_session(self):
        """Lazily create the MCP client session."""
        if self._session is not None:
            return

        from mcp import ClientSession
        from mcp.client.stdio import stdio_client
        from mcp.client.sse import sse_client

        if self._transport == "stdio":
            from mcp import StdioServerParameters
            server_params = StdioServerParameters(
                command=self._kwargs["command"],
                args=self._kwargs.get("args", []),
                env=self._kwargs.get("env"),
            )
            self._client_ctx = stdio_client(server_params)
        elif self._transport == "sse":
            self._client_ctx = sse_client(url=self._kwargs["url"])
        else:
            raise ValueError(f"Unsupported transport: {self._transport}")

        read_stream, write_stream = await self._client_ctx.__aenter__()
        self._session_ctx = ClientSession(read_stream, write_stream)
        self._session = await self._session_ctx.__aenter__()
        await self._session.initialize()

    def discover(self) -> list[dict]:
        import asyncio
        return asyncio.run(self._async_discover())

    async def _async_discover(self) -> list[dict]:
        await self._ensure_session()
        result = await self._session.list_tools()
        self._tool_infos = [
            {
                "name": t.name,
                "description": t.description or "",
                "input_schema": t.inputSchema,
            }
            for t in result.tools
        ]
        return self._tool_infos

    def execute(self, name: str, args: dict) -> Any:
        import asyncio
        return asyncio.run(self._async_execute(name, args))

    async def _async_execute(self, name: str, args: dict) -> Any:
        await self._ensure_session()
        result = await self._session.call_tool(name, arguments=args)
        # MCP returns content blocks; extract text
        texts = [c.text for c in result.content if hasattr(c, "text")]
        return "\n".join(texts) if texts else str(result.content)

    async def close(self):
        if self._session_ctx:
            await self._session_ctx.__aexit__(None, None, None)
        if self._client_ctx:
            await self._client_ctx.__aexit__(None, None, None)


class CompositeToolSource(ToolSource):
    """
    Combines multiple ToolSources. Allows mixing local env tools
    with one or more MCP servers.

    Usage:
        source = CompositeToolSource([
            LocalToolSource(math_env),
            MCPToolSource(transport="stdio", command="npx", args=[...]),
        ])
    """

    def __init__(self, sources: list[ToolSource]):
        self._sources = sources
        self._dispatch: dict[str, ToolSource] = {}
        self._all_tools: list[dict] = []

    def discover(self) -> list[dict]:
        if self._all_tools:
            return self._all_tools
        for source in self._sources:
            tools = source.discover()
            for t in tools:
                if t["name"] in self._dispatch:
                    raise ValueError(
                        f"Tool name conflict: '{t['name']}' provided by multiple sources"
                    )
                self._dispatch[t["name"]] = source
            self._all_tools.extend(tools)
        return self._all_tools

    def execute(self, name: str, args: dict) -> Any:
        source = self._dispatch.get(name)
        if source is None:
            raise KeyError(f"Unknown tool '{name}'")
        return source.execute(name, args)


# ---------------------------------------------------------------------------
# 2. The ReAct Agent Loop (provider-agnostic)
# ---------------------------------------------------------------------------

def run_agent(
    user_query: str | None = None,
    env: object | None = None,
    tool_source: ToolSource | None = None,
    provider: LLMProvider = None,
    max_turns: int = 10,
    verbose: bool = False,
    on_event: Callable[[dict], None] | None = None,
    prompt_variant: str | None = None,
    system_prompt: str | None = None,
    prior_messages: list[dict] | None = None,
) -> str | None:
    """
    Run the ReAct agent.

    Tool sources (pick one):
        - env:         a local object with @tool-decorated methods (convenience shorthand)
        - tool_source: any ToolSource (LocalToolSource, MCPToolSource, CompositeToolSource)

    If `user_query` is provided, runs a single query and returns the answer.
    If `user_query` is None, enters an interactive REPL.

    on_event: optional callback that receives structured events for streaming UIs.
        Event types: start, turn, thought, tool_call, tool_result, final, max_turns.
    """
    # Build tool source
    if tool_source is None:
        if env is None:
            raise ValueError("Provide either `env` or `tool_source`")
        tool_source = LocalToolSource(env)

    tool_infos = tool_source.discover()
    tools = provider.format_tools(tool_infos)

    def _emit(event: dict) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass  # never let a UI callback break the agent

    if verbose:
        print(f"Provider: {provider.__class__.__name__}")
        print(f"Discovered tools: {[t['name'] for t in tool_infos]}\n")

    if system_prompt is None:
        system_prompt = get_prompt(prompt_variant)

    def _run_single_query(query: str, messages: list[dict]) -> str:
        messages.append({"role": "user", "content": query})
        _emit({
            "type": "start",
            "goal": query,
            "tools": [t["name"] for t in tool_infos],
            "max_turns": max_turns,
            "model": getattr(provider, "model", None),
        })

        for turn in range(max_turns):
            if verbose:
                print(f"--- Turn {turn + 1} ---")
            _emit({"type": "turn", "idx": turn + 1})

            response = provider.chat(messages, tools, system_prompt)

            if verbose and response["text"]:
                print(f"Thought: {response['text']}")
                print(f"Stop reason: {response['stop_reason']}")
            if response["text"]:
                _emit({"type": "thought", "text": response["text"]})

            if response["stop_reason"] == "end_turn":
                if verbose:
                    print(f"\nFinal answer:\n{response['text']}")
                messages.append(provider.build_assistant_message(response))
                _emit({"type": "final", "text": response["text"]})
                return response["text"]

            messages.append(provider.build_assistant_message(response))

            results = []
            for tc in response["tool_calls"]:
                if verbose:
                    print(f"Action: {tc['name']}({json.dumps(tc['input'])})")
                _emit({
                    "type": "tool_call",
                    "id": tc["id"],
                    "name": tc["name"],
                    "args": tc["input"],
                })

                ok = True
                try:
                    result = tool_source.execute(tc["name"], tc["input"])
                except (KeyError, ValidationError) as e:
                    result = f"Error: {e}"
                    ok = False
                except Exception as e:
                    result = f"Error: {e}"
                    ok = False

                if verbose:
                    print(f"Observation: {result}")
                _emit({
                    "type": "tool_result",
                    "id": tc["id"],
                    "name": tc["name"],
                    "content": str(result),
                    "ok": ok,
                })

                results.append({"tool_call_id": tc["id"], "content": str(result)})

            tool_msg = provider.build_tool_results_message(results)
            if isinstance(tool_msg, list):
                messages.extend(tool_msg)
            else:
                messages.append(tool_msg)

        _emit({"type": "max_turns", "text": "Agent exceeded max turns without finishing."})
        return "Agent exceeded max turns without finishing."

    # --- Single query mode (optionally continues a prior conversation) ---
    # If `prior_messages` is provided, it is MUTATED in place — after this
    # call returns, it contains the full conversation up through the new
    # assistant response, suitable for reuse in the next turn.
    if user_query is not None:
        messages = prior_messages if prior_messages is not None else []
        return _run_single_query(user_query, messages=messages)

    # --- Interactive REPL mode ---
    print("Interactive mode. Type 'quit' or 'exit' to stop.\n")
    messages: list[dict] = []

    while True:
        try:
            query = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query:
            continue
        if query.lower() in ("quit", "exit"):
            print("Bye!")
            break

        answer = _run_single_query(query, messages)
        print(f"\nAssistant: {answer}\n")


# ---------------------------------------------------------------------------
# 3. Run it
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from src.environment.math_env import MathEnvironment
    env = MathEnvironment()
    provider = OpenAIProvider()

    # --- Simple: just pass env (wraps in LocalToolSource automatically) ---
    # run_agent("What is (12 + 8) * 3 / 5?", env=env, provider=provider)

    # --- Or use MCP server as tool source ---
    # mcp_source = MCPToolSource(
    #     transport="stdio",
    #     command="npx",
    #     args=["-y", "@modelcontextprotocol/server-filesystem", "/tmp"],
    # )
    # run_agent("List the files in /tmp", tool_source=mcp_source, provider=provider)

    # --- Or combine local + MCP tools ---
    # combined = CompositeToolSource([
    #     LocalToolSource(env),
    #     MCPToolSource(transport="stdio", command="npx", args=[...]),
    # ])
    # run_agent(tool_source=combined, provider=provider)

    # --- Interactive REPL ---
    run_agent(env=env, provider=provider)