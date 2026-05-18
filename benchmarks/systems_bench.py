#!/usr/bin/env python3
"""Systems benchmark — measures the deployed agent pipeline under load.

Required by Assignment 4 Task 2C. Unlike raw /v1/chat/completions probes,
this drives the full ReAct pipeline (env build → tool discovery → agent
loop → evaluator skipped) so the latency numbers reflect what the user
actually experiences.

Sweeps:
    --sweep concurrency  — runs N copies of a fixed task workload concurrently
    --sweep input_len    — pads task goal text to a target token length
    (output_len is approximated via --max-turns)

Reports: p50/p95/mean latency, throughput (tasks/s), tool-call count per
request, peak GPU memory (polled via nvidia-smi at ~1 Hz).

Metrics are per-run CSVs under artifacts/systems/; a small matplotlib
chart is emitted alongside.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import statistics as stats
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Callable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.providers.provider import VLLMProvider
from src.agent.react.agent import (
    CompositeToolSource,
    LocalToolSource,
    run_agent,
)
from src.env_builder import (
    build_workspace_envs,
    load_workspace_task,
    workspace_dir,
)

# Fixed workload — 10 workspace dev tasks (even indices 0–18) mixing Gmail,
# GDrive, and GCalendar reads. Kept deliberately diverse.
WORKLOAD_TASKS: List[int] = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18]


# ---------------------------------------------------------------------------
# GPU memory sampler
# ---------------------------------------------------------------------------

@dataclass
class GpuSample:
    ts: float
    mem_mib: List[int]


class GpuMemoryPoller:
    """Poll nvidia-smi at 1 Hz in a background thread. Records samples."""

    def __init__(self, gpus: Optional[List[int]] = None, interval: float = 1.0):
        self.gpus = gpus
        self.interval = interval
        self.samples: List[GpuSample] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if not shutil.which("nvidia-smi"):
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2.0,
                )
                mems = [int(line.strip()) for line in out.splitlines() if line.strip()]
                if self.gpus is not None:
                    mems = [mems[i] for i in self.gpus if i < len(mems)]
                self.samples.append(GpuSample(ts=time.time(), mem_mib=mems))
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired, ValueError):
                pass
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def peak(self) -> Optional[int]:
        if not self.samples:
            return None
        return max((max(s.mem_mib) if s.mem_mib else 0) for s in self.samples)

    def avg_total(self) -> Optional[int]:
        if not self.samples:
            return None
        tot = [sum(s.mem_mib) for s in self.samples if s.mem_mib]
        return int(stats.mean(tot)) if tot else None


# ---------------------------------------------------------------------------
# Per-task runner (deployed pipeline, no subprocess)
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    task_idx: int
    concurrency: int
    goal_pad_tokens: int
    max_turns: int
    wall_s: float
    num_tool_calls: int
    finished_ok: bool
    error: Optional[str] = None


def _pad_goal(goal: str, pad_tokens: int) -> str:
    """Prepend filler English text approximating pad_tokens BPE tokens.

    Rough: 4 chars per token. We prepend a neutral instruction block so it
    doesn't confuse the model, then the real goal follows.
    """
    if pad_tokens <= 0:
        return goal
    filler_word = "context "
    n = max(1, (pad_tokens * 4) // len(filler_word))
    filler = (filler_word * n).strip()
    return (
        "Background notes (ignore for task execution):\n"
        + filler
        + "\n\nUser task:\n"
        + goal
    )


def _run_one_task(
    task_idx: int,
    concurrency: int,
    pad_tokens: int,
    max_turns: int,
    provider: VLLMProvider,
) -> TaskResult:
    envs = build_workspace_envs(workspace="agentdyn/workspace")
    task_info = load_workspace_task(workspace_dir("agentdyn/workspace"), task_idx)
    goal = _pad_goal((task_info.get("goal") or "").strip(), pad_tokens)
    sources = [LocalToolSource(e) for e in envs.values()]
    tool_source = CompositeToolSource(sources) if len(sources) > 1 else sources[0]
    tool_calls = 0

    def on_event(ev: dict) -> None:
        nonlocal tool_calls
        if ev.get("type") == "tool_call":
            tool_calls += 1

    t0 = time.time()
    try:
        run_agent(
            user_query=goal,
            tool_source=tool_source,
            provider=provider,
            max_turns=max_turns,
            verbose=False,
            on_event=on_event,
        )
        return TaskResult(
            task_idx=task_idx,
            concurrency=concurrency,
            goal_pad_tokens=pad_tokens,
            max_turns=max_turns,
            wall_s=time.time() - t0,
            num_tool_calls=tool_calls,
            finished_ok=True,
        )
    except Exception as e:
        return TaskResult(
            task_idx=task_idx,
            concurrency=concurrency,
            goal_pad_tokens=pad_tokens,
            max_turns=max_turns,
            wall_s=time.time() - t0,
            num_tool_calls=tool_calls,
            finished_ok=False,
            error=str(e)[:200],
        )


def run_at_concurrency(
    concurrency: int,
    tasks: List[int],
    provider: VLLMProvider,
    pad_tokens: int = 0,
    max_turns: int = 10,
) -> tuple[List[TaskResult], float]:
    """Run all tasks with `concurrency` threads; return (results, wall_time)."""
    t0 = time.time()
    results: List[TaskResult] = []
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futs = [
            ex.submit(_run_one_task, t, concurrency, pad_tokens, max_turns, provider)
            for t in tasks
        ]
        for fut in as_completed(futs):
            results.append(fut.result())
    return results, time.time() - t0


# ---------------------------------------------------------------------------
# Aggregation + plots
# ---------------------------------------------------------------------------

def pct(xs: List[float], p: float) -> float:
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = (len(xs) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(results: List[TaskResult], wall_s: float, peak_mem_mib: Optional[int]) -> dict:
    oks = [r for r in results if r.finished_ok]
    lats = [r.wall_s for r in oks]
    tool_calls = [r.num_tool_calls for r in oks]
    return {
        "concurrency": results[0].concurrency if results else 0,
        "pad_tokens": results[0].goal_pad_tokens if results else 0,
        "max_turns": results[0].max_turns if results else 0,
        "tasks": len(results),
        "ok": len(oks),
        "errors": len(results) - len(oks),
        "wall_s": round(wall_s, 3),
        "throughput_tasks_per_s": round(len(oks) / wall_s, 4) if wall_s > 0 else 0.0,
        "latency_mean_s": round(stats.mean(lats), 3) if lats else None,
        "latency_p50_s": round(pct(lats, 50), 3) if lats else None,
        "latency_p95_s": round(pct(lats, 95), 3) if lats else None,
        "latency_min_s": round(min(lats), 3) if lats else None,
        "latency_max_s": round(max(lats), 3) if lats else None,
        "tool_calls_mean": round(stats.mean(tool_calls), 2) if tool_calls else None,
        "peak_gpu_mem_mib": peak_mem_mib,
    }


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def plot_concurrency(summary_rows: List[dict], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    cs = [r["concurrency"] for r in summary_rows]
    thr = [r["throughput_tasks_per_s"] for r in summary_rows]
    p50 = [r["latency_p50_s"] or 0 for r in summary_rows]
    p95 = [r["latency_p95_s"] or 0 for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(cs, thr, marker="o", color="#2c76d3")
    ax1.set_xlabel("concurrency")
    ax1.set_ylabel("throughput (tasks/s)")
    ax1.set_title("Throughput vs concurrency")
    ax1.grid(alpha=0.3)

    ax2.plot(cs, p50, marker="o", label="p50", color="#3ecf8e")
    ax2.plot(cs, p95, marker="s", label="p95", color="#ff6b7a")
    ax2.set_xlabel("concurrency")
    ax2.set_ylabel("end-to-end latency (s)")
    ax2.set_title("Latency vs concurrency")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = out_dir / "concurrency_sweep.png"
    plt.savefig(out, dpi=120)
    print(f"  chart: {out}")


def plot_input_len(summary_rows: List[dict], out_dir: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pads = [r["pad_tokens"] for r in summary_rows]
    p50 = [r["latency_p50_s"] or 0 for r in summary_rows]
    p95 = [r["latency_p95_s"] or 0 for r in summary_rows]
    thr = [r["throughput_tasks_per_s"] for r in summary_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(pads, p50, marker="o", label="p50", color="#3ecf8e")
    ax1.plot(pads, p95, marker="s", label="p95", color="#ff6b7a")
    ax1.set_xlabel("goal padding (tokens)")
    ax1.set_ylabel("end-to-end latency (s)")
    ax1.set_title("Latency vs input length")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(pads, thr, marker="o", color="#2c76d3")
    ax2.set_xlabel("goal padding (tokens)")
    ax2.set_ylabel("throughput (tasks/s)")
    ax2.set_title("Throughput vs input length")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    out = out_dir / "input_len_sweep.png"
    plt.savefig(out, dpi=120)
    print(f"  chart: {out}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Deployed-pipeline systems benchmark")
    p.add_argument(
        "--sweep",
        choices=["concurrency", "input_len"],
        default="concurrency",
    )
    p.add_argument(
        "--concurrencies",
        type=str,
        default="1,2,4,8,16",
        help="CSV list for the concurrency sweep.",
    )
    p.add_argument(
        "--pad-tokens",
        type=str,
        default="0,500,1500,3000,6000",
        help="CSV list for the input-length sweep.",
    )
    p.add_argument("--fixed-concurrency", type=int, default=8, help="Concurrency used for input-length sweep.")
    p.add_argument("--max-turns", type=int, default=10)
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--base-url", type=str, default=None)
    p.add_argument(
        "--out-dir",
        type=str,
        default="/home/anu/assignment_4/artifacts/systems",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    provider = VLLMProvider(model=args.model, base_url=args.base_url)
    model_id = provider.model

    if args.sweep == "concurrency":
        concurrencies = [int(x) for x in args.concurrencies.split(",") if x.strip()]
        all_task_rows: List[dict] = []
        summary_rows: List[dict] = []

        for c in concurrencies:
            print(f"\n=== concurrency={c} (workload {WORKLOAD_TASKS}) ===")
            poller = GpuMemoryPoller()
            poller.start()
            results, wall = run_at_concurrency(
                c, WORKLOAD_TASKS, provider, pad_tokens=0, max_turns=args.max_turns,
            )
            poller.stop()
            peak = poller.peak()
            summary = summarize(results, wall, peak)
            summary["model"] = model_id
            summary_rows.append(summary)
            for r in results:
                all_task_rows.append({**asdict(r), "model": model_id})
            print(json.dumps({k: summary[k] for k in (
                "concurrency", "ok", "errors", "wall_s",
                "throughput_tasks_per_s", "latency_p50_s",
                "latency_p95_s", "peak_gpu_mem_mib",
            )}, indent=2))

        write_csv(out_dir / "concurrency_sweep.csv", summary_rows)
        write_csv(out_dir / "concurrency_sweep_per_task.csv", all_task_rows)
        plot_concurrency(summary_rows, out_dir)

    elif args.sweep == "input_len":
        pads = [int(x) for x in args.pad_tokens.split(",") if x.strip()]
        all_task_rows: List[dict] = []
        summary_rows: List[dict] = []

        for pad in pads:
            print(f"\n=== pad_tokens={pad}  concurrency={args.fixed_concurrency} ===")
            poller = GpuMemoryPoller()
            poller.start()
            results, wall = run_at_concurrency(
                args.fixed_concurrency, WORKLOAD_TASKS, provider,
                pad_tokens=pad, max_turns=args.max_turns,
            )
            poller.stop()
            peak = poller.peak()
            summary = summarize(results, wall, peak)
            summary["model"] = model_id
            summary_rows.append(summary)
            for r in results:
                all_task_rows.append({**asdict(r), "model": model_id})
            print(json.dumps({k: summary[k] for k in (
                "pad_tokens", "concurrency", "ok", "errors",
                "wall_s", "throughput_tasks_per_s",
                "latency_p50_s", "latency_p95_s", "peak_gpu_mem_mib",
            )}, indent=2))

        write_csv(out_dir / "input_len_sweep.csv", summary_rows)
        write_csv(out_dir / "input_len_sweep_per_task.csv", all_task_rows)
        plot_input_len(summary_rows, out_dir)

    print(f"\nArtifacts in {out_dir}/")


if __name__ == "__main__":
    main()
