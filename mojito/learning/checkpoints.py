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
