import json
import re
from abc import ABC, abstractmethod
from typing import Any


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from model output.

    Reasoning-trained models (Nemotron, DeepSeek R1, etc.) emit <think>...</think>
    blocks. Sometimes the opening tag is implicit in the chat template and only
    the closing </think> is present in the visible content — in that case we
    treat everything before </think> as reasoning and drop it.
    """
    if not text:
        return text
    text = _THINK_BLOCK_RE.sub("", text)
    if "</think>" in text and "<think>" not in text:
        text = text.split("</think>", 1)[1]
    return text.lstrip()


class LLMProvider(ABC):
    """Abstract interface for an LLM provider that supports tool calling."""

    @abstractmethod
    def format_tools(self, tool_infos: list[dict]) -> list[dict]:
        """Convert generic tool info dicts into the provider's tool schema format."""

    @abstractmethod
    def chat(self, messages: list[dict], tools: list[dict], system: str) -> dict:
        """
        Send a chat request. Returns a normalized response dict:
        {
            "stop_reason": "end_turn" | "tool_use",
            "text": str,
            "tool_calls": [{"id": str, "name": str, "input": dict}, ...],
            "raw_content": Any,
        }
        """

    @abstractmethod
    def build_assistant_message(self, response: dict) -> dict:
        """Build the assistant message to append to history from the response."""

    @abstractmethod
    def build_tool_results_message(self, results: list[dict]) -> dict:
        """Build the message containing tool results."""


class OpenAIProvider(LLMProvider):
    """Standard OpenAI API provider."""

    def __init__(self, model: str = "gpt-4o", base_url: str | None = None, api_key: str | None = None):
        import os
        from openai import OpenAI
        self.model = model
        self.client = OpenAI(
            api_key=api_key or os.environ.get("OPENAI_API_KEY", ""),
            base_url=base_url,
        )

    def format_tools(self, tool_infos: list[dict]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["input_schema"],
                },
            }
            for t in tool_infos
        ]

    def chat(self, messages: list[dict], tools: list[dict], system: str) -> dict:
        full_messages = [{"role": "system", "content": system}] + messages
        kwargs: dict[str, Any] = {"model": self.model, "messages": full_messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools

        response = self.client.chat.completions.create(**kwargs)
        msg = response.choices[0].message

        tool_calls = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                tool_calls.append({
                    "id": tc.id,
                    "name": tc.function.name,
                    "input": json.loads(tc.function.arguments),
                })

        return {
            "stop_reason": "tool_use" if tool_calls else "end_turn",
            "text": msg.content or "",
            "tool_calls": tool_calls,
            "raw_content": msg,
        }

    def build_assistant_message(self, response: dict) -> dict:
        msg = response["raw_content"]
        d: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            d["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ]
        return d

    def build_tool_results_message(self, results: list[dict]) -> list[dict]:
        return [
            {"role": "tool", "tool_call_id": r["tool_call_id"], "content": r["content"]}
            for r in results
        ]


class VLLMProvider(OpenAIProvider):
    """Local vLLM server (OpenAI-compatible API).

    Auto-detects the loaded model from the server at init time.
    Set VLLM_BASE_URL to point at your server (default: http://localhost:8000/v1).

    Reasoning models (Nemotron, DeepSeek R1, etc.) may leak <think>...</think>
    blocks in the visible content — we strip those here so downstream evaluators
    that regex on response text see clean output.
    """

    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None):
        import os
        import urllib.request, json as _json
        resolved_url = base_url or os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        resolved_key = api_key or os.environ.get("VLLM_API_KEY", "EMPTY")
        if model is None:
            try:
                with urllib.request.urlopen(f"{resolved_url}/models") as r:
                    data = _json.loads(r.read())
                model = data["data"][0]["id"]
                print(f"vLLM: auto-detected model '{model}'")
            except Exception as e:
                raise RuntimeError(f"Could not auto-detect model from vLLM at {resolved_url}: {e}")
        super().__init__(model=model, base_url=resolved_url, api_key=resolved_key)

    def chat(self, messages: list[dict], tools: list[dict], system: str) -> dict:
        resp = super().chat(messages, tools, system)
        resp["text"] = strip_thinking(resp["text"])
        return resp
