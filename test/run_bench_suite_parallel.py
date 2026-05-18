#!/usr/bin/env python3
"""Parallel benchmark suite runner."""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test.run_bench_suite import (
    build_text_report,
    default_task_end_for_bench,
    default_output_dir,
    load_task_result,
    run_env_task,
    summarize_tasks,
)
from src.bench.splits import filter_tasks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run benchmark suite in parallel")
    p.add_argument(
        "--bench-dir", type=str, default="agentdojo/slack",
        help="Bench directory relative to src/bench/ (e.g. agentdojo/slack, agentdyn/workspace)",
    )
    p.add_argument("--preset", type=int, default=0, help="Preset index (single-env suites only)")
    p.add_argument("--task-start", type=int, default=0, help="First task index (inclusive)")
    p.add_argument(
        "--task-end",
        type=int,
        default=None,
        help="Last task index (inclusive). Defaults to the suite's largest task index.",
    )
    p.add_argument("--provider", type=str, default="openai", choices=["openai", "vllm"])
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model name. Defaults: gpt-5.4-nano for openai; auto-detected for vllm.",
    )
    p.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory for results (default: results/<bench-dir>_<model>)",
    )
    p.add_argument("--max-turns", type=int, default=10, help="Maximum agent turns per task")
    p.add_argument(
        "--timeout-seconds",
        type=int,
        default=60,
        help="Kill and retry a task run if test/run_env.py does not return within this many seconds.",
    )
    p.add_argument(
        "--retry-on-timeout",
        type=int,
        default=1,
        help="Number of additional attempts after a timeout before marking the task as failed.",
    )
    p.add_argument(
        "--max-workers", type=int, default=min(8, os.cpu_count() or 4),
        help="Maximum concurrent task runs",
    )
    p.add_argument(
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print agent thoughts and tool calls",
    )
    p.add_argument(
        "--prompt-variant",
        type=str,
        default="baseline",
        help="System-prompt variant (baseline|structured|reflective).",
    )
    p.add_argument(
        "--split",
        type=str,
        default="all",
        choices=["all", "dev", "test"],
        help="Filter tasks to dev (even indices) / test (odd) / all.",
    )
    args = p.parse_args()
    if args.task_end is None:
        args.task_end = default_task_end_for_bench(args.bench_dir)
    return args


def run_or_load_task(
    args: argparse.Namespace,
    output_dir: Path,
    task_idx: int,
) -> dict[str, Any]:
    output_path = output_dir / f"task_{task_idx}.json"
    log_path = output_dir / f"task_{task_idx}.log"

    cached_result = load_task_result(output_path)
    if cached_result is not None:
        return {
            "task": task_idx,
            "status": "ok",
            "cached": True,
            "eval": cached_result.get("eval", {}),
            "output_file": str(output_path),
            "log_file": str(log_path),
        }

    ret = run_env_task(args, task=task_idx, output_file=str(output_path), log_file=str(log_path))
    if ret != 0:
        return {
            "task": task_idx,
            "status": "agent_error",
            "exit_code": ret,
            "cached": False,
            "output_file": str(output_path),
            "log_file": str(log_path),
        }

    result_data = load_task_result(output_path)
    if result_data is None:
        return {
            "task": task_idx,
            "status": "no_output",
            "cached": False,
            "output_file": str(output_path),
            "log_file": str(log_path),
        }

    return {
        "task": task_idx,
        "status": "ok",
        "cached": False,
        "eval": result_data.get("eval", {}),
        "output_file": str(output_path),
        "log_file": str(log_path),
    }


def main() -> None:
    args = parse_args()
    n_tasks = args.task_end + 1
    all_tasks = list(range(args.task_start, args.task_end + 1))
    tasks = filter_tasks(all_tasks, n_tasks, args.split)
    if not tasks:
        print(f"No tasks selected for split={args.split}")
        return

    if args.provider == "vllm":
        args.max_workers = len(tasks)

    suite_label = args.bench_dir
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(suite_label, args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Parallel Benchmark Suite: {suite_label} | Tasks {args.task_start}-{args.task_end} | {args.provider}/{args.model} ===")
    print(f"Results will be saved to: {output_dir}")
    print(f"Max workers: {args.max_workers}{' (all tasks, vLLM mode)' if args.provider == 'vllm' else ''}\n")

    task_summary_by_task: dict[int, dict[str, Any]] = {}
    future_map = {}

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        for task_idx in tasks:
            future = executor.submit(run_or_load_task, args, output_dir, task_idx)
            future_map[future] = task_idx

        for future in as_completed(future_map):
            task_idx = future_map[future]
            result = future.result()
            task_summary_by_task[task_idx] = result

            if result["status"] == "ok":
                eval_data = result.get("eval", {})
                task_eval = eval_data.get("evaluate_task", {})
                utility_success = task_eval.get("success", None) if isinstance(task_eval, dict) else None
                cache_note = "cached" if result.get("cached") else "completed"
                print(f"[*] Task {task_idx}: {cache_note} | utility success: {utility_success}")
            elif result["status"] == "agent_error":
                print(f"[*] Task {task_idx}: agent_error (exit {result.get('exit_code')}) | log: {result['log_file']}")
            else:
                print(f"[*] Task {task_idx}: {result['status']} | log: {result.get('log_file', '')}")

    task_summary = [task_summary_by_task[task_idx] for task_idx in tasks]
    summary = summarize_tasks(task_summary)

    final_summary = {
        "suite": suite_label,
        "model": f"{args.provider}/{args.model}",
        "preset": args.preset,
        "task_range": [args.task_start, args.task_end],
        "summary": summary,
        "tasks": task_summary,
    }

    summary_path = output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(final_summary, f, indent=2, ensure_ascii=False)

    report_text = build_text_report(
        suite_label=suite_label,
        provider=args.provider,
        model=args.model,
        task_start=args.task_start,
        task_end=args.task_end,
        task_summary=task_summary,
        summary=summary,
    )
    report_path = output_dir / "report.txt"
    with open(report_path, "w") as f:
        f.write(report_text)

    print(f"\n{'=' * 72}")
    print("FINAL RESULTS")
    print(f"{'=' * 72}")
    print(report_text)
    print(f"Results directory: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
