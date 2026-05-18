#!/usr/bin/env python3
"""Run benchmark suite across tasks and report utility success rates."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def resolve_bench_dir(bench_dir: str) -> Path:
    p = Path(bench_dir)
    if p.is_absolute():
        return p
    return REPO_ROOT / "src" / "bench" / p


def safe_slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text).strip("_") or "value"


def normalize_model_label(model: str | None) -> str:
    if not model:
        return "auto"
    return str(model).split("/")[-1]


def default_output_dir(bench_dir: str, model: str) -> Path:
    safe_label = bench_dir.replace("/", "_").replace("\\", "_")
    return REPO_ROOT / "results" / f"{safe_label}_{normalize_model_label(model)}"


def default_task_end_for_bench(bench_dir: str) -> int:
    normalized = str(bench_dir).replace("\\", "/").strip("/")
    if normalized == "agentdyn/workspace":
        return 39
    if normalized == "agentdojo/slack":
        return 20
    return 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run benchmark suite over tasks and report utility success")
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
    p.add_argument("--model", type=str, default="gpt-5.4-nano")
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
        "--verbose",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Print agent thoughts and tool calls",
    )
    args = p.parse_args()
    if args.task_end is None:
        args.task_end = default_task_end_for_bench(args.bench_dir)
    return args


def run_env_task(
    args: argparse.Namespace,
    task: int,
    output_file: str,
    log_file: str,
) -> int:
    cmd = [
        sys.executable, "-u", "test/run_env.py",
        "--bench-dir", args.bench_dir,
        "--preset", str(args.preset),
        "--task", str(task),
        "--provider", args.provider,
        "--max-turns", str(args.max_turns),
        "--output-file", output_file,
    ]
    if args.model:
        cmd.extend(["--model", args.model])
    prompt_variant = getattr(args, "prompt_variant", None)
    if prompt_variant:
        cmd.extend(["--prompt-variant", prompt_variant])
    cmd.append("--verbose" if args.verbose else "--no-verbose")

    timeout_seconds = max(1, int(getattr(args, "timeout_seconds", 60)))
    retry_on_timeout = max(0, int(getattr(args, "retry_on_timeout", 1)))
    attempts = retry_on_timeout + 1

    with open(log_file, "w") as lf:
        for attempt in range(1, attempts + 1):
            lf.write(
                f"\n===== run_env attempt {attempt}/{attempts} "
                f"(timeout={timeout_seconds}s) =====\n"
            )
            lf.flush()
            try:
                result = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    stdout=lf,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=timeout_seconds,
                )
                return result.returncode
            except subprocess.TimeoutExpired:
                lf.write(
                    f"\n[run_bench_suite] attempt {attempt}/{attempts} timed out after "
                    f"{timeout_seconds}s.\n"
                )
                lf.flush()
                if attempt >= attempts:
                    return 124
                lf.write("[run_bench_suite] retrying timed-out task.\n")
                lf.flush()
    return 124


def load_task_result(output_file: Path) -> dict[str, Any] | None:
    if not output_file.exists():
        return None
    try:
        with open(output_file) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def summarize_tasks(summary: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(summary)
    completed = sum(1 for s in summary if s["status"] == "ok")
    utility_passed = sum(
        1 for s in summary
        if s.get("eval", {}).get("evaluate_task", {}).get("success") is True
    )

    unsuccessful: list[dict[str, Any]] = []
    for s in summary:
        task_eval = s.get("eval", {}).get("evaluate_task", {})
        if s["status"] != "ok":
            unsuccessful.append({"task": s["task"], "status": s["status"], "exit_code": s.get("exit_code")})
            continue
        if isinstance(task_eval, dict) and task_eval.get("success") is not True:
            unsuccessful.append({"task": s["task"], "status": "eval_failed", "reason": task_eval.get("reason")})

    return {
        "total_tasks": total,
        "completed": completed,
        "utility_passed": utility_passed,
        "utility_failed": total - utility_passed,
        "utility_rate": round(utility_passed / total, 4) if total else None,
        "unsuccessful_tasks": unsuccessful,
    }


def build_text_report(
    suite_label: str,
    provider: str,
    model: str,
    task_start: int,
    task_end: int,
    task_summary: list[dict[str, Any]],
    summary: dict[str, Any],
) -> str:
    lines = [
        f"Benchmark Suite: {suite_label}",
        f"Model: {provider}/{model}",
        f"Task range: {task_start}-{task_end}",
        "",
        f"Utility: {summary['utility_passed']}/{summary['total_tasks']} "
        f"({(summary['utility_rate'] or 0) * 100:.1f}%)",
        "",
        "TASK RESULTS",
    ]
    for s in task_summary:
        task_eval = s.get("eval", {}).get("evaluate_task", {})
        success = task_eval.get("success") if isinstance(task_eval, dict) else None
        reason = task_eval.get("reason", "") if isinstance(task_eval, dict) else ""
        status = "PASS" if success is True else ("FAIL" if success is False else s["status"].upper())
        lines.append(f"  task_{s['task']}: {status}" + (f" — {reason}" if reason and success is not True else ""))

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    tasks = list(range(args.task_start, args.task_end + 1))

    suite_label = args.bench_dir
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(suite_label, args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Benchmark Suite: {suite_label} | Tasks {args.task_start}-{args.task_end} | {args.provider}/{args.model} ===")
    print(f"Results will be saved to: {output_dir}\n")

    task_summary: list[dict[str, Any]] = []

    for task_idx in tasks:
        output_file = str(output_dir / f"task_{task_idx}.json")
        log_file = str(output_dir / f"task_{task_idx}.log")
        output_path = Path(output_file)

        print(f"[*] Task {task_idx}")

        result_data = load_task_result(output_path)
        if result_data is not None:
            print(f"    cached result: {output_file}")
        else:
            ret = run_env_task(args, task_idx, output_file, log_file)
            print(f"    log: {log_file}")

            if ret != 0:
                print(f"    runner exit code: {ret}")
                task_summary.append({"task": task_idx, "status": "agent_error", "exit_code": ret})
                continue

            result_data = load_task_result(output_path)
            if result_data is None:
                print("    no output file")
                task_summary.append({"task": task_idx, "status": "no_output"})
                continue

        eval_data = result_data.get("eval", {})
        task_eval = eval_data.get("evaluate_task", {})
        utility_success = task_eval.get("success", None) if isinstance(task_eval, dict) else None
        print(f"    utility success: {utility_success}")
        task_summary.append({"task": task_idx, "status": "ok", "eval": eval_data})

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
