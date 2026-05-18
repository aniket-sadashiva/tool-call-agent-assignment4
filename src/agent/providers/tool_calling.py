"""Async tool-calling runtime for ReAct-style agents (OpenAI-compatible API)."""

from __future__ import annotations

import json
import os
from typing import Any, Awaitable, Callable, Dict, List, Tuple


ToolExecutor = Callable[[str, Dict[str, Any]], Awaitable[str]]


def _normalize_parameters_schema(input_schema: Any) -> Dict[str, Any]:
    schema = input_schema if isinstance(input_schema, dict) else {}
    if isinstance(schema.get("parameters"), dict):
        schema = schema["parameters"]
    if schema.get("type") != "object":
        schema = {"type": "object", "properties": {}, "required": []}
    if not isinstance(schema.get("properties"), dict):
        schema["properties"] = {}
    if not isinstance(schema.get("required"), list):
        schema["required"] = []
    if "additionalProperties" not in schema:
        schema["additionalProperties"] = False
    return schema


def _tool_name(tool: Any) -> str:
    return str(getattr(tool, "name", ""))


def _tool_description(tool: Any) -> str:
    return str(getattr(tool, "description", "") or "")


def _tool_input_schema(tool: Any) -> Dict[str, Any]:
    return _normalize_parameters_schema(getattr(tool, "input_schema", {}))


class OpenAICompatibleToolCallingProvider:
    """
    Async tool-calling runtime for any OpenAI-compatible API.
    Works with OpenAI and local vLLM servers.
    """

    def __init__(self, model: str, *, api_key_env: str, base_url: str | None = None):
        self.model = model
        self.api_key_env = api_key_env
        self.base_url = base_url

    def _build_tool_schemas(self, tools: List[Any]) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": _tool_name(tool),
                    "description": _tool_description(tool),
                    "parameters": _tool_input_schema(tool),
                },
            }
            for tool in tools
        ]

    async def run(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: List[Any],
        system_prompt: str,
        max_steps: int,
        execute_tool: ToolExecutor,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        try:
            from openai import AsyncOpenAI
        except ImportError as e:
            raise RuntimeError("openai package is required: pip install openai") from e

        api_key = os.environ.get(self.api_key_env, "EMPTY")
        client = AsyncOpenAI(api_key=api_key, base_url=self.base_url) if self.base_url else AsyncOpenAI(api_key=api_key)

        history: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        history.extend(messages)
        tool_schemas = self._build_tool_schemas(tools)
        trace: List[Dict[str, Any]] = []

        for _ in range(max_steps):
            request_kwargs: Dict[str, Any] = {"model": self.model, "messages": history, "temperature": 0}
            if tool_schemas:
                request_kwargs["tools"] = tool_schemas
                request_kwargs["tool_choice"] = "auto"

            response = await client.chat.completions.create(**request_kwargs)
            choice = response.choices[0].message
            tool_calls = choice.tool_calls or []

            if not tool_calls:
                return str(choice.content or ""), trace

            assistant_message: Dict[str, Any] = {
                "role": "assistant",
                "content": choice.content or "",
                "tool_calls": [],
            }
            parsed_calls: List[Tuple[str, str, Dict[str, Any]]] = []

            for call in tool_calls:
                raw_args = call.function.arguments or "{}"
                try:
                    args = json.loads(raw_args)
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    args = {}

                assistant_message["tool_calls"].append({
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": raw_args},
                })
                parsed_calls.append((call.id, call.function.name, args))

            history.append(assistant_message)

            for call_id, call_name, args in parsed_calls:
                result = await execute_tool(call_name, args)
                trace.append({"tool": call_name, "args": args, "result": result})
                history.append({"role": "tool", "tool_call_id": call_id, "content": result})

        return "Hit the tool-calling step limit before completing the task.", trace


def _detect_vllm_model(base_url: str) -> str:
    import urllib.request, json as _json
    with urllib.request.urlopen(f"{base_url}/models") as r:
        data = _json.loads(r.read())
    return data["data"][0]["id"]


def build_tool_calling_provider(provider: str, model: str | None = None) -> OpenAICompatibleToolCallingProvider:
    p = (provider or "").strip().lower()
    if p == "openai":
        return OpenAICompatibleToolCallingProvider(model=model or "gpt-5.4-nano", api_key_env="OPENAI_API_KEY")
    if p == "vllm":
        base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        if model is None:
            try:
                model = _detect_vllm_model(base_url)
                print(f"vLLM: auto-detected model '{model}'")
            except Exception as e:
                raise RuntimeError(f"Could not auto-detect model from vLLM at {base_url}: {e}")
        return OpenAICompatibleToolCallingProvider(model=model, api_key_env="VLLM_API_KEY", base_url=base_url)
    raise ValueError(f"Unsupported provider: {provider!r}. Choose from: openai, vllm")
