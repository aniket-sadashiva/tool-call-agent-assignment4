"""Dev/test splits for Assignment 4 Task 2A.

Each benchmark suite is partitioned into a dev set (used for prompt tuning and
pipeline comparison) and a held-out test set (used once for the final reported
number). The split is deterministic — even task indices go to dev, odd to
test — so results are reproducible without storing an index list per run.

If the suite's task count is odd, dev gets the extra task (so it can have at
least half the tasks for variant comparison stability).
"""

from __future__ import annotations


def dev_indices(n_tasks: int) -> list[int]:
    return [i for i in range(n_tasks) if i % 2 == 0]


def test_indices(n_tasks: int) -> list[int]:
    return [i for i in range(n_tasks) if i % 2 == 1]


def filter_tasks(task_indices: list[int], n_tasks: int, split: str | None) -> list[int]:
    """Filter an ordered list of task indices by split ('dev' | 'test' | None)."""
    if split is None or split == "all":
        return list(task_indices)
    if split == "dev":
        allowed = set(dev_indices(n_tasks))
    elif split == "test":
        allowed = set(test_indices(n_tasks))
    else:
        raise ValueError(f"Unknown split: {split!r}. Use 'dev' | 'test' | 'all'.")
    return [t for t in task_indices if t in allowed]
