"""A one-line progress meter for training runs: bar, iteration, samples, return, falls and time left, rewritten in place.

Time left is the mean wall time of the last `window` iterations times the iterations still to run, so it covers training
only (not the evaluation that follows). On a terminal the line is redrawn with a carriage return; when the output is a
file or a pipe (a log), it prints one line every `every` iterations instead, so the log stays readable.
"""
from __future__ import annotations

import sys
import time
from collections import deque


def format_duration(seconds: float) -> str:
    seconds = max(int(round(seconds)), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


class ProgressMeter:
    def __init__(self, iterations: int, width: int = 30, window: int = 20, every: int = 25, stream=None, clock=time.perf_counter):
        self.iterations, self.width, self.every = iterations, width, every
        self.stream = stream if stream is not None else sys.stdout
        self.clock = clock
        self.started = self.last = clock()
        self.durations = deque(maxlen=window)
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())

    def seconds_left(self, done: int) -> float | None:
        if not self.durations:
            return None
        return (self.iterations - done) * sum(self.durations) / len(self.durations)

    def line(self, row: dict) -> str:
        done = row["iteration"] + 1
        fraction = done / self.iterations
        filled = int(fraction * self.width)
        left = self.seconds_left(done)
        shown = "-" if row.get("mean_return") is None else f"{row['mean_return']:.1f}"
        fell = "-" if row.get("fell_fraction") is None else f"{row['fell_fraction']:.3f}"
        return (f"[{'#' * filled}{'-' * (self.width - filled)}] {100 * fraction:5.1f}%  it {done}/{self.iterations}  "
                f"samples {row['samples'] / 1e6:.1f}M  return {shown}  fell {fell}  std {row['action_std']:.3f}  "
                f"elapsed {format_duration(self.clock() - self.started)}  left {'-' if left is None else format_duration(left)}")

    def __call__(self, row: dict) -> None:
        now = self.clock()
        self.durations.append(now - self.last)
        self.last = now
        done = row["iteration"] + 1
        if self.interactive:
            self.stream.write("\r" + self.line(row) + ("\n" if done >= self.iterations else ""))
        elif done % self.every == 0 or done == 1 or done >= self.iterations:
            self.stream.write(self.line(row) + "\n")
        self.stream.flush()

    def note(self, text: str) -> None:
        """A message on its own line (for example the evaluation starting), after the meter."""
        self.stream.write(text + "\n")
        self.stream.flush()
