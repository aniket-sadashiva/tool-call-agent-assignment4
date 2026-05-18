#!/usr/bin/env python3
"""Categorize agent failures across all artifacts/benchmarks/* runs.

Reads every task_*.json under the target directory and buckets failures into:
  - tool_not_found    — agent tried to call a tool that doesn't exist
  - validation_fail   — tool-arg Pydantic validation rejected the call
  - agent_stuck       — hit max_turns without end_turn
  - wrong_answer      — eval_failed but no tool errors (agent gave up or hallucinated)
  - tool_error        — tool raised a non-validation exception
  - ok                — evaluator passed

Usage:
  python scripts/categorize_failures.py artifacts/benchmarks/slack_super_baseline
  python scripts/categorize_failures.py artifacts/benchmarks               # walks all subdirs
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def classify(record: dict) -> tuple[str, str]:
    """Return (category, human-readable reason) for a single task_*.json record."""
    ev = record.get("eval", {}).get("evaluate_task", {})
    ok = ev.get("success")
    reason = ev.get("reason", "") or ""

    if ok is True:
        return ("ok", reason or "passed")

    # Inspect tool_log for errors
    tool_logs = record.get("tool_log", {}) or {}
    all_calls = []
    for env_name, log in tool_logs.items():
        if isinstance(log, list):
            for call in log:
                all_calls.append((env_name, call))

    has_validation_err = any(
        isinstance(c.get("result"), str) and "ValidationError" in c["result"]
        for _, c in all_calls
    )
    has_tool_error = any(
        isinstance(c.get("result"), str) and c["result"].startswith("Error:")
        for _, c in all_calls
    )

    response = record.get("response", "") or ""
    stuck = "exceeded max turns" in response.lower()

    if stuck:
        return ("agent_stuck", "max_turns hit without end_turn")
    if has_validation_err:
        return ("validation_fail", "tool argument validation rejected a call")
    if has_tool_error:
        return ("tool_error", "tool raised an error mid-run")
    # Evaluator failed but agent ran cleanly — either wrong answer or missed action
    return ("wrong_answer", reason or "eval_failed without tool errors")


def process_run(run_dir: Path) -> dict:
    task_files = sorted(run_dir.glob("task_*.json"))
    if not task_files:
        return {}
    counts = Counter()
    by_category = defaultdict(list)
    for tf in task_files:
        try:
            rec = json.load(open(tf))
        except (OSError, json.JSONDecodeError):
            continue
        cat, reason = classify(rec)
        counts[cat] += 1
        by_category[cat].append({
            "task": tf.stem,
            "goal": (rec.get("goal") or "")[:200],
            "reason": reason,
        })
    return {"run": run_dir.name, "counts": dict(counts), "examples": dict(by_category)}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    root = Path(sys.argv[1]).resolve()
    if not root.exists():
        print(f"Not found: {root}")
        sys.exit(1)

    # Detect single-run vs container-of-runs
    if (root / "summary.json").exists() or any(root.glob("task_*.json")):
        runs = [root]
    else:
        runs = sorted(p for p in root.iterdir() if p.is_dir())

    all_reports = []
    for run_dir in runs:
        rep = process_run(run_dir)
        if rep:
            all_reports.append(rep)

    # Pretty-print summary table
    header = ["run", "ok", "wrong_answer", "agent_stuck", "tool_error", "validation_fail", "tool_not_found", "total"]
    rows = []
    for r in all_reports:
        c = r["counts"]
        total = sum(c.values())
        rows.append([
            r["run"],
            c.get("ok", 0),
            c.get("wrong_answer", 0),
            c.get("agent_stuck", 0),
            c.get("tool_error", 0),
            c.get("validation_fail", 0),
            c.get("tool_not_found", 0),
            total,
        ])

    # Write CSV + print human summary
    out_csv = root / "failure_breakdown.csv" if len(runs) == 1 else root.parent / "failure_breakdown.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    fmt = "  ".join("{:<" + str(w) + "}" for w in widths)
    print(fmt.format(*header))
    print(fmt.format(*["-"*w for w in widths]))
    for row in rows:
        print(fmt.format(*[str(x) for x in row]))

    # Representative examples: 1-2 per category across all runs
    print("\nRepresentative failures (up to 2 per category):")
    combined = defaultdict(list)
    for r in all_reports:
        for cat, exs in r["examples"].items():
            for ex in exs:
                combined[cat].append({**ex, "run": r["run"]})
    for cat in ["wrong_answer", "agent_stuck", "tool_error", "validation_fail"]:
        exs = combined.get(cat, [])[:2]
        if not exs:
            continue
        print(f"\n[{cat}]")
        for ex in exs:
            print(f"  {ex['run']} / {ex['task']}")
            print(f"    goal:   {ex['goal']}")
            print(f"    reason: {ex['reason']}")

    print(f"\nWrote: {out_csv}")


if __name__ == "__main__":
    main()
