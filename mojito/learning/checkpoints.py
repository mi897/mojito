"""Which training steps to keep weights at, so a video can replay how the network improved.

Most of the visible change happens in the first few hundred steps, so the steps are spaced evenly on a log axis
(``per_decade`` per factor of ten), not evenly in time.
"""
import numpy as np


def checkpoint_steps(total_steps: int, per_decade: int) -> list:
    """Sorted training steps (1-based) at which to save weights: step 1, about ``per_decade`` per factor of ten, and the last step."""
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    if per_decade < 1:
        raise ValueError("per_decade must be at least 1")
    count = int(np.ceil(per_decade * np.log10(total_steps))) + 1
    steps = np.unique(np.round(np.logspace(0, np.log10(total_steps), count)).astype(int))
    return sorted(set(steps.tolist()) | {1, total_steps})


def checkpoint_name(step: int) -> str:
    """File name of the weights at ``step``; zero-padded so the files sort in training order."""
    return f"step_{step:06d}.npz"


def checkpoint_ladder(log: list, levels_mm: list) -> list:
    """For each median-error level (mm), the first checkpoint in a training log whose median tip error is at or below it.

    ``log`` is the ``log`` list of a training log: rows with ``step``, ``median_mm`` and, at checkpoints, ``checkpoint``.
    Each rung says the level, the step, the checkpoint file and its median, and ``exceeded_later``: whether any later
    checkpoint is above the level again (the error is noisy, so "first reached" is not always "stayed reached").
    A level never reached has ``step`` None. Levels are returned in the order given.
    """
    saved = [row for row in log if "checkpoint" in row]
    rungs = []
    for level in levels_mm:
        reached = next((index for index, row in enumerate(saved) if row["median_mm"] <= level), None)
        if reached is None:
            rungs.append(dict(level_mm=level, step=None, checkpoint=None, median_mm=None, exceeded_later=None))
            continue
        row = saved[reached]
        rungs.append(dict(level_mm=level, step=row["step"], checkpoint=row["checkpoint"], median_mm=row["median_mm"],
                          exceeded_later=any(later["median_mm"] > level for later in saved[reached + 1:])))
    return rungs
