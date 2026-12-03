"""Live progress of a training run, for every trainer: how much is done, how much is left, the current losses and behaviour,
and what the machine is doing. Watch it with `scripts/tracking/watch_training.py` (a local page, or `--once` in a terminal).

    with ProgressTracker("train_ik", total=40000, unit="steps", settings=vars(arguments)) as tracker:
        for step in range(1, 40001):
            loss = train_one_step()
            tracker.update(done=step, loss=loss)

`update` is meant to be called as often as the loop likes: it writes at most once per `interval` seconds (the first and last
calls always write). Between writes the latest value of every metric is kept, so a rarely reported one is not lost. A metric
may be a number, anything with `.item()` (a tensor) or a function returning either; it is read only when a write happens, so
reporting a GPU loss on every minibatch costs no synchronisation. A value of None means nothing to report: it is skipped.

A run is a folder under runs/ (not committed; results/ holds the results):
    status.json     the run's state now: running, finished, failed or stopped, settings and the latest record (replaced whole)
    metrics.jsonl   one record per write: time, elapsed, done, total, fraction, seconds_left, the phase's own, metrics, machine

Phases (`tracker.phase("fit", total=500, unit="updates")`, then `update(phase_done=...)`) are for work whose parts run at
different speeds. seconds_left is the work left divided by the rate over the last `window` seconds, so it is an estimate: it is
low when later work is slower (DAgger fits on a growing data set).

Standard library only.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import deque

from .results import repo_path

RUNS_FOLDER = "runs"
STALE_AFTER = 60.0  # s without a write after which a "running" run is shown as stale


def format_duration(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    seconds = max(int(round(seconds)), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{seconds:02d}s"


def _command_output(command) -> str | None:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=3, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def default_runs_folder() -> str:
    """$MOJITO_RUNS if set (tests use it), else runs/ in the repository."""
    return os.environ.get("MOJITO_RUNS") or repo_path(RUNS_FOLDER)


def sample_machine() -> dict:
    """What the machine is doing, with whatever can be read here: GPU use, memory, temperature and power (nvidia-smi, the first
    GPU), the 1-minute CPU load and this process's resident memory (Linux). Keys that cannot be read are left out."""
    sample = {}
    if shutil.which("nvidia-smi"):
        keys = ("gpu_utilisation_percent", "gpu_memory_used_mib", "gpu_temperature_c", "gpu_power_w")
        output = _command_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw",
                                  "--format=csv,noheader,nounits"])
        if output:
            for key, text in zip(keys, output.splitlines()[0].split(",")):
                try:
                    sample[key] = float(text)
                except ValueError:  # "[N/A]" on some boards
                    pass
    if hasattr(os, "getloadavg"):
        sample["cpu_load_1_minute"] = round(os.getloadavg()[0], 2)
    try:
        with open("/proc/self/status") as file:
            for line in file:
                if line.startswith("VmRSS:"):
                    sample["process_memory_mib"] = round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return sample


def _number(value):
    """The float behind a metric value: a number, a tensor (`.item()`) or a function returning one. None if it is neither."""
    if callable(value):
        value = value()
    if hasattr(value, "item"):
        value = value.item()
    return None if value is None else float(value)


class ProgressTracker:
    """One training run's progress. Use as a context manager: leaving it records finished, failed or stopped.

    name      what is being trained, for example "train_ppo_gpu_seed0"; part of the run's folder name
    total     work in the whole run, in `unit`; `done` counts towards it and may be fractional
    settings  anything JSON-serialisable describing the run (other values are written as text)"""

    def __init__(self, name: str, total: float, unit: str = "steps", settings: dict | None = None, runs_folder: str | None = None,
                 interval: float = 1.0, machine_interval: float = 5.0, line_interval: float = 10.0, window: float = 60.0,
                 stream=None, clock=time.time, sampler=sample_machine):
        if total <= 0:
            raise ValueError("total must be positive")
        self.name, self.total, self.unit = name, float(total), unit
        self.settings = settings or {}
        self.interval, self.machine_interval, self.line_interval, self.window = interval, machine_interval, line_interval, window
        self.stream = stream if stream is not None else sys.stdout
        self.interactive = bool(getattr(self.stream, "isatty", lambda: False)())
        self.clock, self.sampler = clock, sampler
        self.started = clock()
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(self.started))
        parent = runs_folder or default_runs_folder()
        self.run_id = f"{stamp}_{name}"
        number = 1
        while os.path.exists(os.path.join(parent, self.run_id)):
            number += 1
            self.run_id = f"{stamp}_{name}_{number}"
        self.folder = os.path.join(parent, self.run_id)
        os.makedirs(self.folder)
        self.done = 0.0
        self.phase_name, self.phase_done, self.phase_total, self.phase_unit = None, 0.0, None, None
        self._pending, self._metrics, self._machine = {}, {}, {}
        self._history, self._phase_history = deque([(self.started, 0.0)]), deque()
        self._last_write = self._last_machine = self._last_line = None
        self.state, self.error = "running", None
        self.latest = None
        self._write(self.started)

    # ----- reporting -----
    def phase(self, name: str, total: float | None = None, unit: str = "steps") -> None:
        """Start a part of the run with its own count (or none, for work that cannot report progress). Written at once."""
        now = self.clock()
        self.phase_name, self.phase_done, self.phase_total, self.phase_unit = name, 0.0, total, unit
        self._phase_history = deque([(now, 0.0)])
        self._write(now)

    def update(self, done: float | None = None, phase_done: float | None = None, force: bool = False, **metrics) -> None:
        was_complete = self.done >= self.total
        if done is not None:
            self.done = float(done)
        if phase_done is not None:
            self.phase_done = float(phase_done)
        self._pending.update(metrics)
        now = self.clock()
        just_completed = self.done >= self.total and not was_complete
        if force or just_completed or now - self._last_write >= self.interval:
            self._write(now)

    def note(self, text: str) -> None:
        """A message on its own line, after the progress line."""
        if self.interactive:
            self.stream.write("\n")
        self.stream.write(text + "\n")
        self.stream.flush()

    def close(self, state: str = "finished", error: str | None = None) -> None:
        if self.state != "running":
            return
        self.state, self.error = state, error
        self._write(self.clock(), final=True)

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if kind is None:
            self.close("finished")
        elif issubclass(kind, KeyboardInterrupt):
            self.close("stopped", "interrupted from the keyboard")
        else:
            self.close("failed", f"{kind.__name__}: {value}")
        return False  # never swallow the exception

    # ----- writing -----
    def _seconds_left(self, history: deque, now: float, done: float, total: float | None) -> float | None:
        """(total - done) / rate, the rate measured from the oldest sample still inside the window."""
        history.append((now, done))
        while len(history) > 2 and history[1][0] <= now - self.window:
            history.popleft()
        elapsed, progress = now - history[0][0], done - history[0][1]
        if total is None or elapsed <= 0 or progress <= 0:
            return None
        return max(total - done, 0.0) / (progress / elapsed)

    def record(self, now: float) -> dict:
        non_finite, new = [], {}
        for key, value in self._pending.items():
            number = _number(value)
            if number is None:
                continue
            if not math.isfinite(number):
                non_finite.append(key)  # JSON has no NaN; the page warns about these
                number = None
            self._metrics[key] = new[key] = number
        self._pending = {}
        record = {"time": now, "elapsed": now - self.started, "done": self.done, "total": self.total,
                  "fraction": min(self.done / self.total, 1.0),
                  "seconds_left": self._seconds_left(self._history, now, self.done, self.total),
                  "phase": self.phase_name, "metrics": new}
        if self.phase_name is not None:
            record.update(phase_done=self.phase_done, phase_total=self.phase_total, phase_unit=self.phase_unit,
                          phase_seconds_left=self._seconds_left(self._phase_history, now, self.phase_done, self.phase_total))
        if non_finite:
            record["non_finite"] = non_finite
        if self._last_machine is None or now - self._last_machine >= self.machine_interval:
            self._machine, self._last_machine = self.sampler(), now
            record["machine"] = self._machine
        return record

    def _write(self, now: float, final: bool = False) -> None:
        self._last_write = now
        self.latest = self.record(now)
        if self.state == "finished":
            self.latest["seconds_left"] = 0.0
        with open(os.path.join(self.folder, "metrics.jsonl"), "a") as file:
            file.write(json.dumps(self.latest) + "\n")
        status = {"run_id": self.run_id, "name": self.name, "unit": self.unit, "state": self.state, "error": self.error,
                  "process_id": os.getpid(), "started": self.started, "updated": now, "settings": self.settings,
                  "latest": {**self.latest, "metrics": dict(self._metrics), "machine": self._machine}}
        temporary = os.path.join(self.folder, "status.json.new")
        with open(temporary, "w") as file:
            json.dump(status, file, default=str)
        os.replace(temporary, os.path.join(self.folder, "status.json"))  # a reader never sees half a file
        if self.interactive:
            self.stream.write("\r\033[K" + self.line() + ("\n" if final else ""))
            self.stream.flush()
        elif final or self._last_line is None or now - self._last_line >= self.line_interval:
            self._last_line = now
            self.stream.write(self.line() + "\n")
            self.stream.flush()

    def line(self, width: int = 24) -> str:
        """The run in one line of text."""
        latest = self.latest
        filled = int(latest["fraction"] * width)
        parts = [f"[{'#' * filled}{'-' * (width - filled)}] {100 * latest['fraction']:5.1f}%",
                 f"{self.done:g}/{self.total:g} {self.unit}" if self.done == int(self.done) else f"{self.done:.1f}/{self.total:g} {self.unit}"]
        if self.phase_name is not None:
            count = "" if self.phase_total is None else f" {self.phase_done:g}/{self.phase_total:g}"
            parts.append(f"{self.phase_name}{count}")
        parts.append(f"elapsed {format_duration(latest['elapsed'])}  left {format_duration(latest['seconds_left'])}")
        shown = [f"{key} {value:.4g}" for key, value in list(self._metrics.items())[:4] if value is not None]
        if self.state != "running":
            parts.append(self.state)
        return "  ".join(parts + shown)


# ----- reading runs (the viewer) -----
def _is_alive(process_id: int) -> bool:
    try:
        os.kill(process_id, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def read_status(folder: str, now: float | None = None) -> dict | None:
    """status.json of a run folder, with `shown_state` and `seconds_since_update` added; None if there is none to read.

    A run that says "running" but whose process is gone was killed ("dead"); one that has not written for STALE_AFTER seconds
    is "stale" (a long step that reports nothing, or a hang)."""
    try:
        with open(os.path.join(folder, "status.json")) as file:
            status = json.load(file)
    except (OSError, ValueError):
        return None
    now = time.time() if now is None else now
    status["seconds_since_update"] = now - status["updated"]
    shown = status["state"]
    if shown == "running" and not _is_alive(status["process_id"]):
        shown = "dead"
    elif shown == "running" and status["seconds_since_update"] > STALE_AFTER:
        shown = "stale"
    status["shown_state"] = shown
    return status


def list_runs(runs_folder: str | None = None) -> list:
    """Every readable run's status, newest first."""
    parent = runs_folder or default_runs_folder()
    if not os.path.isdir(parent):
        return []
    statuses = (read_status(os.path.join(parent, name)) for name in os.listdir(parent))
    return sorted((status for status in statuses if status), key=lambda status: status["started"], reverse=True)


def read_records(folder: str, limit: int | None = None) -> list:
    """The records of metrics.jsonl (a half-written last line is skipped). With `limit`, thinned evenly to about that many,
    keeping the last; a metric or machine sample of a dropped record is carried into the next kept one."""
    records = []
    try:
        with open(os.path.join(folder, "metrics.jsonl")) as file:
            for line in file:
                try:
                    records.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        return []
    if limit is None or len(records) <= limit:
        return records
    every = -(-len(records) // limit)
    thinned, metrics, machine = [], {}, None
    for index, record in enumerate(records):
        metrics.update(record["metrics"])
        machine = record.get("machine", machine)
        if (index + 1) % every == 0 or index == len(records) - 1:
            kept = {**record, "metrics": metrics}
            if machine is not None:
                kept["machine"] = machine
            thinned.append(kept)
            metrics, machine = {}, None
    return thinned
