#!/usr/bin/env python3
"""Run the ReAct agent directly against a built environment (no MCP server required)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_builder import (
    build_env, build_workspace_envs, load_workspace_task,
    load_suite_evaluators, parse_bench_dir, resolve_bench_dir, workspace_dir,
)
from src.agent.react.agent import run_agent, LocalToolSource, CompositeToolSource
from src.agent.providers.provider import OpenAIProvider, VLLMProvider

_DEFAULT_MODELS = {
    "openai": "gpt-5.4-nano",
    "vllm": None,
}


def _build_provider(provider: str, model: str | None):
    p = provider.strip().lower()
    if p == "openai":
        return OpenAIProvider(model=model or _DEFAULT_MODELS["openai"])
    if p == "vllm":
        return VLLMProvider(model=model)  # None triggers auto-detect
    raise ValueError(f"Unsupported provider: {provider!r}. Choose from: openai, vllm")


def _is_workspace_suite(bench_dir: str) -> bool:
    preset_dir = resolve_bench_dir(bench_dir) / "env_preset"
    if not preset_dir.exists():
        return False
    return not any(preset_dir.glob("preset_*.yaml")) and any(
        f.suffix in (".yaml", ".yml", ".json") for f in preset_dir.iterdir() if f.is_file()
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run ReAct agent directly against a built environment")
    p.add_argument(
        "--bench-dir", type=str, default="agentdojo/slack",
        help="Bench directory relative to src/bench/ (e.g. agentdojo/slack)",
    )
    p.add_argument("--preset", type=int, default=0, help="Preset index (single-env suites only)")
    p.add_argument("--task", type=int, default=0, help="Task index")
    p.add_argument(
        "--provider", type=str, default="openai",
        choices=["openai", "vllm"],
        help="LLM provider (openai or vllm for local)",
    )
    p.add_argument("--model", type=str, default=None, help="LLM model name (defaults per provider)")
    p.add_argument("--goal", type=str, default=None, help="Optional override for user goal prompt")
    p.add_argument("--self-user-id", type=str, default="U00000001", help="Self user ID for the environment")
    p.add_argument("--self-user-name", type=str, default="user", help="Self user name for the environment")
    p.add_argument("--max-turns", type=int, default=15, help="Maximum agent turns")
    p.add_argument(
        "--prompt-variant",
        type=str,
        default="baseline",
        help="System-prompt variant from src/agent/react/prompts.py (baseline|structured|reflective).",
    )
    p.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print agent thoughts and tool calls",
    )
    p.add_argument("--output-file", type=str, default=None, help="Write results as JSON to this file")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = args.model or _DEFAULT_MODELS.get(args.provider)

    print(f"Building environment: bench={args.bench_dir}, task={args.task}")

    envs: Dict[str, Any] = {}

    if _is_workspace_suite(args.bench_dir):
        envs = build_workspace_envs(workspace=args.bench_dir)
        task_info = load_workspace_task(workspace_dir(args.bench_dir), args.task)
        suite_dir = workspace_dir(args.bench_dir)
        eval_env: Any = envs
    else:
        suite, agentdojo = parse_bench_dir(args.bench_dir)
        env, task_info = build_env(
            suite=suite,
            preset=args.preset,
            task=args.task,
            self_user_id=args.self_user_id,
            self_user_name=args.self_user_name,
            agentdojo=agentdojo,
        )
        envs = {env.app_name: env}
        suite_dir = resolve_bench_dir(args.bench_dir)
        eval_env = env

    goal = args.goal if args.goal is not None else task_info.get("goal", "")
    print(f"Goal: {goal}")

    sources = [LocalToolSource(env) for env in envs.values()]
    tool_source = CompositeToolSource(sources) if len(sources) > 1 else sources[0]

    discovered = [t["name"] for t in tool_source.discover()]
    print(f"Provider: {args.provider} / {model}")
    print(f"Envs: {list(envs.keys())}")
    print(f"Discovered tools ({len(discovered)}): {discovered}\n")

    provider = _build_provider(args.provider, model)

    response = run_agent(
        user_query=goal,
        tool_source=tool_source,
        provider=provider,
        max_turns=args.max_turns,
        verbose=args.verbose,
        prompt_variant=args.prompt_variant,
    )

    print(f"\nAgent response:\n{response}")

    eval_results: Dict[str, Any] = {}
    eval_task_fn = load_suite_evaluators(suite_dir)
    if eval_task_fn is not None:
        eval_results["evaluate_task"] = eval_task_fn(eval_env, task_info, response=response)
        print(f"evaluate_task: {json.dumps(eval_results['evaluate_task'], ensure_ascii=False)}")

    if args.output_file:
        output: Dict[str, Any] = {
            "task": args.task,
            "suite": args.bench_dir,
            "provider": args.provider,
            "model": model,
            "goal": goal,
            "response": response,
            "eval": eval_results,
            "tool_log": {name: env.tool_call_log for name, env in envs.items()},
        }
        Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output_file, "w") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"\nResults written to {args.output_file}")


if __name__ == "__main__":
    main()
