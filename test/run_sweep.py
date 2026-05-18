#!/usr/bin/env python3
"""
Workload sweep runner for vLLM performance analysis.

Two sweep modes:

  concurrency   -- runs the full agent benchmark at different concurrency levels,
                   measures p50/p95 latency and throughput at each level.

  output-length -- sends synthetic direct requests to vLLM at different max_tokens
                   values, measures TTFT and end-to-end latency at each level.
                   Does NOT run the agent benchmark — talks to vLLM directly.

Usage:
  # concurrency sweep (uses the agent benchmark tasks)
  python test/run_sweep.py --sweep concurrency \
    --values 1,2,4,8,16,21 \
    --bench-dir agentdojo/slack \
    --provider vllm \
    --model nvidia/nemotron-3-super

  # output-length sweep (synthetic requests, vLLM only)
  python test/run_sweep.py --sweep output-length \
    --values 64,128,256,512,1024 \
    --model nvidia/nemotron-3-super \
    --concurrency 4

Outputs sweep_report.json and sweep_report.txt in --output-dir.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from test.run_bench_suite import (
    default_output_dir,
    default_task_end_for_bench,
    load_task_result,
    run_env_task,
)
from test.run_perf import GPUMemoryMonitor, percentile


# ---------------------------------------------------------------------------
# Concurrency sweep helpers
# ---------------------------------------------------------------------------

def _run_timed_task(args: argparse.Namespace, output_dir: Path, task_idx: int) -> dict[str, Any]:
    output_path = output_dir / f"task_{task_idx}.json"
    log_path = output_dir / f"task_{task_idx}.log"
    t0 = time.perf_counter()
    ret = run_env_task(args, task=task_idx, output_file=str(output_path), log_file=str(log_path))
    elapsed = time.perf_counter() - t0
    if ret != 0:
        return {"task": task_idx, "status": "error", "elapsed_s": elapsed}
    result_data = load_task_result(output_path)
    if result_data is None:
        return {"task": task_idx, "status": "no_output", "elapsed_s": elapsed}
    return {"task": task_idx, "status": "ok", "elapsed_s": elapsed}


def run_concurrency_level(
    args: argparse.Namespace,
    tasks: list[int],
    concurrency: int,
    output_dir: Path,
) -> dict[str, Any]:
    level_dir = output_dir / f"concurrency_{concurrency}"
    level_dir.mkdir(parents=True, exist_ok=True)

    args_copy = argparse.Namespace(**vars(args))
    args_copy.max_workers = concurrency

    gpu = GPUMemoryMonitor(interval=1.0)
    gpu.start()
    t_start = time.perf_counter()

    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        future_map = {
            executor.submit(_run_timed_task, args_copy, level_dir, idx): idx
            for idx in tasks
        }
        for future in as_completed(future_map):
            results.append(future.result())

    wall_time = time.perf_counter() - t_start
    gpu.stop()

    latencies = [r["elapsed_s"] for r in results if r["status"] == "ok"]
    completed = len(latencies)

    return {
        "concurrency": concurrency,
        "completed": completed,
        "total": len(tasks),
        "wall_time_s": round(wall_time, 3),
        "throughput_tasks_per_s": round(completed / wall_time, 4) if wall_time > 0 else 0,
        "latency_p50_s": round(percentile(latencies, 50), 3),
        "latency_p95_s": round(percentile(latencies, 95), 3),
        "latency_mean_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "peak_gpu_mb": gpu.peak_mb(),
    }


# ---------------------------------------------------------------------------
# Output-length sweep helpers
# ---------------------------------------------------------------------------

def _build_counting_prompt(target_tokens: int) -> str:
    """Build a prompt that forces the model to generate ~target_tokens output tokens."""
    # Ask the model to count — each 'N.\n' is ~3-4 tokens, so divide accordingly
    count_to = max(20, target_tokens // 3)
    return (
        f"Count from 1 to {count_to}, writing each number on its own line. "
        f"Do not add any other text, just the numbers."
    )


async def _measure_single_async(
    client: Any,
    model: str,
    prompt: str,
    max_tokens: int,
) -> dict[str, float]:
    t0 = time.perf_counter()
    ttft: float | None = None

    stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        max_tokens=max_tokens,
        temperature=0,
    )

    output_tokens = 0
    async for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            if ttft is None:
                ttft = time.perf_counter() - t0
            output_tokens += 1  # rough token count by chunks

    total = time.perf_counter() - t0
    return {
        "ttft_s": ttft,
        "total_s": total,
        "approx_output_chunks": output_tokens,
    }


async def _run_output_length_level_async(
    base_url: str,
    api_key: str,
    model: str,
    max_tokens: int,
    concurrency: int,
    n_requests: int,
) -> dict[str, Any]:
    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    prompt = _build_counting_prompt(max_tokens)

    sem = asyncio.Semaphore(concurrency)

    async def bounded(i: int) -> dict[str, float]:
        async with sem:
            return await _measure_single_async(client, model, prompt, max_tokens)

    tasks = [bounded(i) for i in range(n_requests)]
    raw = await asyncio.gather(*tasks, return_exceptions=True)

    results = [r for r in raw if isinstance(r, dict)]
    ttfts = [r["ttft_s"] for r in results if r.get("ttft_s") is not None]
    totals = [r["total_s"] for r in results]

    return {
        "max_tokens": max_tokens,
        "n_requests": n_requests,
        "completed": len(results),
        "ttft_p50_ms": round(percentile(ttfts, 50) * 1000, 1) if ttfts else None,
        "ttft_p95_ms": round(percentile(ttfts, 95) * 1000, 1) if ttfts else None,
        "latency_p50_s": round(percentile(totals, 50), 3),
        "latency_p95_s": round(percentile(totals, 95), 3),
        "latency_mean_s": round(sum(totals) / len(totals), 3) if totals else None,
        "throughput_req_per_s": round(len(results) / sum(totals) * concurrency, 4) if totals else 0,
    }


def run_output_length_level(
    base_url: str, api_key: str, model: str,
    max_tokens: int, concurrency: int, n_requests: int,
) -> dict[str, Any]:
    return asyncio.run(
        _run_output_length_level_async(base_url, api_key, model, max_tokens, concurrency, n_requests)
    )


# ---------------------------------------------------------------------------
# Report helpers
# ---------------------------------------------------------------------------

def _concurrency_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'Concurrency':>12}  {'Completed':>9}  {'Throughput(t/s)':>15}  {'p50 lat(s)':>10}  {'p95 lat(s)':>10}  {'Peak GPU(MB)':>12}",
        "-" * 78,
    ]
    for r in rows:
        gpu = str(r["peak_gpu_mb"]) if r["peak_gpu_mb"] else "N/A"
        lines.append(
            f"{r['concurrency']:>12}  {r['completed']:>4}/{r['total']:<4}  "
            f"{r['throughput_tasks_per_s']:>15.4f}  {r['latency_p50_s']:>10.3f}  "
            f"{r['latency_p95_s']:>10.3f}  {gpu:>12}"
        )
    return "\n".join(lines)


def _output_length_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'max_tokens':>10}  {'TTFT p50(ms)':>12}  {'TTFT p95(ms)':>12}  {'lat p50(s)':>10}  {'lat p95(s)':>10}  {'throughput':>10}",
        "-" * 72,
    ]
    for r in rows:
        ttft50 = f"{r['ttft_p50_ms']:.1f}" if r["ttft_p50_ms"] is not None else "N/A"
        ttft95 = f"{r['ttft_p95_ms']:.1f}" if r["ttft_p95_ms"] is not None else "N/A"
        lines.append(
            f"{r['max_tokens']:>10}  {ttft50:>12}  {ttft95:>12}  "
            f"{r['latency_p50_s']:>10.3f}  {r['latency_p95_s']:>10.3f}  "
            f"{r['throughput_req_per_s']:>10.4f}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Workload sweep runner")
    p.add_argument("--sweep", required=True, choices=["concurrency", "output-length"])
    p.add_argument("--values", type=str, required=True,
                   help="Comma-separated sweep values, e.g. 1,2,4,8,16,21 or 64,128,256,512,1024")
    p.add_argument("--model", type=str, default="nvidia/nemotron-3-super")
    p.add_argument("--provider", type=str, default="vllm", choices=["openai", "vllm"])
    p.add_argument("--bench-dir", type=str, default="agentdojo/slack",
                   help="(concurrency sweep only)")
    p.add_argument("--preset", type=int, default=0)
    p.add_argument("--task-start", type=int, default=0)
    p.add_argument("--task-end", type=int, default=None)
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--timeout-seconds", type=int, default=300)
    p.add_argument("--retry-on-timeout", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=4,
                   help="(output-length sweep only) concurrent requests per level")
    p.add_argument("--n-requests", type=int, default=10,
                   help="(output-length sweep only) total requests per level")
    p.add_argument("--output-dir", type=str, default=None)
    p.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=False)
    args = p.parse_args()
    if args.task_end is None:
        args.task_end = default_task_end_for_bench(args.bench_dir)
    return args


def main() -> None:
    args = parse_args()
    values = [int(v.strip()) for v in args.values.split(",")]

    output_dir = Path(args.output_dir) if args.output_dir else (
        REPO_ROOT / "results" / f"sweep_{args.sweep}_{args.model.split('/')[-1]}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Sweep: {args.sweep} | model: {args.model} | values: {values} ===")
    print(f"Results → {output_dir}\n")

    rows: list[dict[str, Any]] = []

    if args.sweep == "concurrency":
        tasks = list(range(args.task_start, args.task_end + 1))
        for c in values:
            print(f"[sweep] concurrency={c} ...")
            row = run_concurrency_level(args, tasks, c, output_dir)
            rows.append(row)
            print(
                f"  → throughput={row['throughput_tasks_per_s']:.4f} t/s  "
                f"p50={row['latency_p50_s']:.3f}s  p95={row['latency_p95_s']:.3f}s"
            )

        report_body = _concurrency_table(rows)

    else:  # output-length
        base_url = os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1")
        api_key = os.environ.get("VLLM_API_KEY", "EMPTY")
        for mt in values:
            print(f"[sweep] max_tokens={mt} (concurrency={args.concurrency}, n={args.n_requests}) ...")
            row = run_output_length_level(
                base_url, api_key, args.model, mt, args.concurrency, args.n_requests
            )
            rows.append(row)
            print(
                f"  → TTFT p50={row['ttft_p50_ms']}ms  "
                f"lat p50={row['latency_p50_s']:.3f}s  p95={row['latency_p95_s']:.3f}s"
            )

        report_body = _output_length_table(rows)

    # --- Write outputs ---
    sweep_data = {
        "sweep": args.sweep,
        "model": args.model,
        "values": values,
        "rows": rows,
    }
    json_path = output_dir / "sweep_report.json"
    with open(json_path, "w") as f:
        json.dump(sweep_data, f, indent=2)

    report_lines = [
        f"{'=' * 78}",
        f"SWEEP REPORT: {args.sweep}",
        f"Model: {args.model}",
        f"{'=' * 78}",
        "",
        report_body,
        "",
        f"Full data: {json_path}",
    ]
    report_text = "\n".join(report_lines)
    txt_path = output_dir / "sweep_report.txt"
    with open(txt_path, "w") as f:
        f.write(report_text)

    print(f"\n{report_text}")


if __name__ == "__main__":
    main()
