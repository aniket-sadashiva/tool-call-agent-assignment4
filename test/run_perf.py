#!/usr/bin/env python3
"""
Performance profiling runner for the tool-call-agent benchmark.

Measures:
  - End-to-end latency per task (p50, p95)
  - Throughput (task completions/s)
  - Time-to-first-token (TTFT) via a streaming probe to vLLM
  - Peak GPU memory (MB) sampled every second via nvidia-smi

Usage:
  env/bin/python test/run_perf.py \
    --bench-dir agentdojo/slack \
    --provider vllm \
    --model nvidia/nemotron-3-super

Outputs perf_report.json and perf_report.txt alongside the task results.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test.run_bench_suite import (
    build_text_report,
    default_output_dir,
    default_task_end_for_bench,
    load_task_result,
    run_env_task,
    summarize_tasks,
)


# ---------------------------------------------------------------------------
# GPU memory sampling
# ---------------------------------------------------------------------------

class GPUMemoryMonitor:
    """Polls nvidia-smi every `interval` seconds in a background thread."""

    def __init__(self, interval: float = 1.0):
        self.interval = interval
        self._samples: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()

    def peak_mb(self) -> int | None:
        return max(self._samples) if self._samples else None

    def _sample(self) -> int | None:
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5,
            )
            if out.returncode == 0:
                return sum(int(x.strip()) for x in out.stdout.strip().splitlines() if x.strip())
        except Exception:
            pass
        return None

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self._sample()
            if v is not None:
                self._samples.append(v)
            self._stop.wait(self.interval)


# ---------------------------------------------------------------------------
# TTFT probe  (vLLM only — skipped for OpenAI)
# ---------------------------------------------------------------------------

async def _measure_ttft_async(base_url: str, model: str, api_key: str) -> float | None:
    try:
        from openai import AsyncOpenAI
    except ImportError:
        return None

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    t0 = time.perf_counter()
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with one word."}],
            stream=True,
            max_tokens=4,
            temperature=0,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                return time.perf_counter() - t0
    except Exception as e:
        print(f"[perf] TTFT probe failed: {e}", file=sys.stderr)
    return None


def measure_ttft(base_url: str, model: str, api_key: str) -> float | None:
    return asyncio.run(_measure_ttft_async(base_url, model, api_key))


# ---------------------------------------------------------------------------
# Percentile helpers
# ---------------------------------------------------------------------------

def percentile(data: list[float], p: float) -> float:
    if not data:
        return float("nan")
    s = sorted(data)
    idx = (len(s) - 1) * p / 100
    lo, hi = int(idx), min(int(idx) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


# ---------------------------------------------------------------------------
# Timed task wrapper (mirrors run_bench_suite_parallel logic)
# ---------------------------------------------------------------------------

def run_timed_task(
    args: argparse.Namespace,
    output_dir: Path,
    task_idx: int,
) -> dict[str, Any]:
    output_path = output_dir / f"task_{task_idx}.json"
    log_path = output_dir / f"task_{task_idx}.log"

    no_cache = getattr(args, "no_cache", False)
    cached = None if no_cache else load_task_result(output_path)
    t0 = time.perf_counter()

    if cached is not None:
        elapsed = time.perf_counter() - t0
        return {
            "task": task_idx,
            "status": "ok",
            "cached": True,
            "elapsed_s": elapsed,
            "eval": cached.get("eval", {}),
        }

    ret = run_env_task(args, task=task_idx, output_file=str(output_path), log_file=str(log_path))
    elapsed = time.perf_counter() - t0

    if ret != 0:
        return {"task": task_idx, "status": "agent_error", "exit_code": ret, "elapsed_s": elapsed, "cached": False}

    result_data = load_task_result(output_path)
    if result_data is None:
        return {"task": task_idx, "status": "no_output", "elapsed_s": elapsed, "cached": False}

    return {
        "task": task_idx,
        "status": "ok",
        "cached": False,
        "elapsed_s": elapsed,
        "eval": result_data.get("eval", {}),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark performance profiler")
    p.add_argument("--bench-dir", type=str, default="agentdojo/slack")
    p.add_argument("--preset", type=int, default=0)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--provider", type=str, default="openai", choices=["openai", "vllm"])
    p.add_argument("--model", type=str, default="gpt-5.4-nano")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--timeout-seconds", type=int, default=300)
    p.add_argument("--retry-on-timeout", type=int, default=1)
    p.add_argument("--max-workers", type=int, default=min(8, os.cpu_count() or 4))
    p.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--no-cache", action="store_true", help="Ignore cached results and rerun all tasks")
    args = p.parse_args()
    if args.task_end is None:
        args.task_end = default_task_end_for_bench(args.bench_dir)
    return args


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    tasks = list(range(args.task_start, args.task_end + 1))

    if args.provider == "vllm":
        args.max_workers = len(tasks)

    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.bench_dir, args.model)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Perf Run: {args.bench_dir} | {args.provider}/{args.model} | tasks {args.task_start}-{args.task_end} ===")
    print(f"Results → {output_dir}\n")

    # --- TTFT probe (vLLM only) ---
    ttft_s: float | None = None
    if args.provider == "vllm":
        base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        print("[perf] Measuring TTFT via streaming probe...")
        ttft_s = measure_ttft(base_url, args.model, api_key)
        if ttft_s is not None:
            print(f"[perf] TTFT: {ttft_s * 1000:.1f} ms\n")
        else:
            print("[perf] TTFT: unavailable\n")

    # --- GPU memory monitor ---
    gpu_monitor = GPUMemoryMonitor(interval=1.0)
    gpu_monitor.start()

    # --- Run tasks in parallel with timing ---
    suite_start = time.perf_counter()
    task_results: dict[int, dict[str, Any]] = {}

    with ThreadPoolExecutor(max_workers=max(1, args.max_workers)) as executor:
        future_map = {
            executor.submit(run_timed_task, args, output_dir, idx): idx
            for idx in tasks
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            result = future.result()
            task_results[idx] = result

            status = result["status"]
            elapsed = result.get("elapsed_s", 0)
            eval_success = (
                result.get("eval", {}).get("evaluate_task", {}).get("success")
                if status == "ok" else None
            )
            print(f"[*] task_{idx}: {status} | {elapsed:.1f}s | success={eval_success}")

    suite_elapsed = time.perf_counter() - suite_start
    gpu_monitor.stop()

    # --- Aggregate metrics ---
    ordered = [task_results[i] for i in tasks]
    latencies = [r["elapsed_s"] for r in ordered if r["status"] == "ok" and not r.get("cached")]

    completed = sum(1 for r in ordered if r["status"] == "ok")
    throughput_rps = completed / suite_elapsed if suite_elapsed > 0 else 0

    perf_metrics: dict[str, Any] = {
        "suite": args.bench_dir,
        "model": f"{args.provider}/{args.model}",
        "task_range": [args.task_start, args.task_end],
        "total_tasks": len(tasks),
        "completed_tasks": completed,
        "suite_wall_time_s": round(suite_elapsed, 3),
        "throughput_tasks_per_s": round(throughput_rps, 4),
        "latency_s": {
            "p50": round(percentile(latencies, 50), 3),
            "p95": round(percentile(latencies, 95), 3),
            "min": round(min(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
            "mean": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "sample_count": len(latencies),
        },
        "ttft_ms": round(ttft_s * 1000, 2) if ttft_s is not None else None,
        "peak_gpu_memory_mb": gpu_monitor.peak_mb(),
        "per_task": [
            {
                "task": r["task"],
                "status": r["status"],
                "elapsed_s": round(r.get("elapsed_s", 0), 3),
                "cached": r.get("cached", False),
                "success": (
                    r.get("eval", {}).get("evaluate_task", {}).get("success")
                    if r["status"] == "ok" else None
                ),
            }
            for r in ordered
        ],
    }

    # --- Utility summary (reuse existing helpers) ---
    task_summary = [
        {"task": r["task"], "status": r["status"], "eval": r.get("eval", {}), "exit_code": r.get("exit_code")}
        for r in ordered
    ]
    utility_summary = summarize_tasks(task_summary)
    perf_metrics["utility"] = {
        "passed": utility_summary["utility_passed"],
        "total": utility_summary["total_tasks"],
        "rate": utility_summary["utility_rate"],
    }

    # --- Write outputs ---
    perf_json_path = output_dir / "perf_report.json"
    with open(perf_json_path, "w") as f:
        json.dump(perf_metrics, f, indent=2)

    report_lines = [
        f"{'=' * 60}",
        f"PERFORMANCE REPORT",
        f"{'=' * 60}",
        f"Suite:      {args.bench_dir}",
        f"Model:      {args.provider}/{args.model}",
        f"Tasks:      {args.task_start}-{args.task_end} ({len(tasks)} total)",
        f"",
        f"--- Latency (end-to-end per task) ---",
        f"  p50:  {perf_metrics['latency_s']['p50']:.3f} s",
        f"  p95:  {perf_metrics['latency_s']['p95']:.3f} s",
        f"  min:  {perf_metrics['latency_s']['min']} s",
        f"  max:  {perf_metrics['latency_s']['max']} s",
        f"  mean: {perf_metrics['latency_s']['mean']} s",
        f"  (from {perf_metrics['latency_s']['sample_count']} non-cached tasks)",
        f"",
        f"--- Throughput ---",
        f"  {perf_metrics['throughput_tasks_per_s']:.4f} task completions/s",
        f"  ({completed}/{len(tasks)} tasks in {suite_elapsed:.1f}s wall time)",
        f"",
        f"--- Time-to-First-Token (TTFT) ---",
        "  " + (f"{perf_metrics['ttft_ms']:.1f} ms" if perf_metrics['ttft_ms'] is not None else "N/A (openai provider)"),
        f"",
        f"--- GPU Memory ---",
        "  Peak: " + (f"{perf_metrics['peak_gpu_memory_mb']} MB" if perf_metrics['peak_gpu_memory_mb'] else "N/A (nvidia-smi unavailable)"),
        f"",
        f"--- Utility ---",
        f"  {utility_summary['utility_passed']}/{utility_summary['total_tasks']} tasks passed "
        f"({(utility_summary['utility_rate'] or 0) * 100:.1f}%)",
        f"",
        f"Full data: {perf_json_path}",
        f"{'=' * 60}",
    ]

    report_text = "\n".join(report_lines)
    perf_report_path = output_dir / "perf_report.txt"
    with open(perf_report_path, "w") as f:
        f.write(report_text)

    print(f"\n{report_text}")


if __name__ == "__main__":
    main()
