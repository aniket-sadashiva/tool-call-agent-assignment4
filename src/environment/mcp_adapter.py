from __future__ import annotations

import argparse
import importlib
import inspect
from typing import Any, Callable, Dict, Optional
from fastmcp import FastMCP


def _to_function(obj: Any) -> Any:
    """Return underlying function object for bound methods."""
    return getattr(obj, "__func__", obj)


def is_logged_tool_call(member: Any) -> bool:
    """True when member is decorated with @log_tool_call."""
    func = _to_function(member)
    return callable(member) and bool(getattr(func, "_is_logged_tool_call", False))


def discover_logged_tools(env: Any, include_private: bool = False) -> Dict[str, Callable[..., Any]]:
    """
    Discover callable members on an environment instance that are decorated with @log_tool_call.

    Returns:
        Dict of tool_name -> bound method.
    """
    tools: Dict[str, Callable[..., Any]] = {}
    for name in dir(env):
        if not include_private and name.startswith("_"):
            continue
        member = getattr(env, name)
        if is_logged_tool_call(member):
            tools[name] = member
    return tools


def build_fastmcp_server(
    env: Any,
    server_name: Optional[str] = None,
    include_private: bool = False,
):
    """
    Build a FastMCP server from one environment instance by auto-registering @log_tool_call methods.

    Example:
        from src.environment.slack.slack import Slack
        from src.environment.mcp_adapter import build_fastmcp_server
        env = Slack()
        env.load_default_preset()
        mcp = build_fastmcp_server(env)
        mcp.run(transport="stdio")
    """
    name = server_name or f"{getattr(env, 'app_name', env.__class__.__name__)}-mcp"
    mcp = FastMCP(name=name)

    for tool_name, method in discover_logged_tools(env, include_private=include_private).items():
        description = inspect.getdoc(method) or ""
    #     print(f"tool_name: {tool_name}, description: {description}")
        mcp.tool(name=tool_name, description=description)(method)
    # exit()

    return mcp


def build_fastmcp_server_multi(
    envs: Dict[str, Any],
    server_name: Optional[str] = None,
    include_private: bool = False,
):
    """
    Build a single FastMCP server from multiple environment instances.
    Tool names are prefixed with ``{app_name}__`` to avoid collisions.
    """
    name = server_name or "multi-env-mcp"
    mcp = FastMCP(name=name)
    for app_name, env in envs.items():
        for tool_name, method in discover_logged_tools(env, include_private=include_private).items():
            prefixed_name = f"{app_name}__{tool_name}"
            description = inspect.getdoc(method) or ""
            mcp.tool(name=prefixed_name, description=description)(method)
    return mcp


def run_fastmcp_stdio_server(
    env: Any,
    server_name: Optional[str] = None,
    include_private: bool = False,
) -> None:
    """Build and run FastMCP server over stdio."""
    server = build_fastmcp_server(
        env=env,
        server_name=server_name,
        include_private=include_private,
    )
    server.run(transport="stdio")


def _load_class(path: str) -> type:
    """
    Load class from a path like 'environment.slack.slack:Slack'.
    """
    if ":" not in path:
        raise ValueError("Class path must be in the form '<module>:<ClassName>'")
    module_name, class_name = path.split(":", 1)
    module = importlib.import_module(module_name)
    cls = getattr(module, class_name, None)
    if cls is None or not isinstance(cls, type):
        raise ValueError(f"Class '{class_name}' not found in module '{module_name}'")
    return cls


def _parse_kv(items: Optional[list[str]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"Invalid key=value item: {item}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def _build_env_from_args(args: argparse.Namespace) -> Any:
    cls = _load_class(args.env_class)
    init_kwargs = _parse_kv(args.init_arg)
    env = cls(**init_kwargs)

    if args.preset_file:
        if hasattr(env, "load_default_preset"):
            env.load_default_preset(args.preset_file)
        elif hasattr(env, "initialize"):
            env.initialize(args.preset_file)
        else:
            raise ValueError(
                f"{cls.__name__} has neither load_default_preset nor initialize to apply --preset-file."
            )
    else:
        if hasattr(env, "initialize"):
            env.initialize()
    return env


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run a dynamic FastMCP server from an environment instance."
    )
    p.add_argument(
        "--env-class",
        required=True,
        help="Environment class path, e.g. environment.slack.slack:Slack",
    )
    p.add_argument(
        "--init-arg",
        action="append",
        default=[],
        help="Environment constructor arg as key=value. Can be repeated.",
    )
    p.add_argument(
        "--preset-file",
        default=None,
        help="Optional preset file path. Uses env.load_default_preset(preset_file) when available.",
    )
    p.add_argument(
        "--server-name",
        default=None,
        help="Optional MCP server name. Default: '<app_name>-mcp'.",
    )
    p.add_argument(
        "--include-private",
        action="store_true",
        help="Also expose private methods (normally skipped).",
    )
    return p


def main() -> None:
    args = _build_arg_parser().parse_args()
    env = _build_env_from_args(args)
    run_fastmcp_stdio_server(
        env=env,
        server_name=args.server_name,
        include_private=args.include_private,
    )


if __name__ == "__main__":
    main()
