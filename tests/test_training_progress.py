"""The training progress tracker: throttling, time left, phases, final states, and reading runs back."""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

from mojito import training_progress
from mojito.results import repo_path
from mojito.training_progress import ProgressTracker, format_duration, list_runs, read_records, read_status


class FakeClock:
    def __init__(self):
        self.now = 1_000_000.0

    def __call__(self):
        return self.now


class Counted:
    """A tensor-like metric that counts how often it is read."""
    reads = 0

    def item(self):
        Counted.reads += 1
        return 2.5


class TestTracker(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.clock, self.stream = FakeClock(), io.StringIO()

    def tracker(self, **options):
        options = {"total": 100, "runs_folder": self.folder.name, "stream": self.stream, "clock": self.clock,
                   "sampler": lambda: {"gpu_utilisation_percent": 50.0}, **options}
        return ProgressTracker("test_run", **options)

    def test_writes_at_most_once_per_interval_and_reads_metrics_only_then(self):
        tracker = self.tracker()
        Counted.reads = 0
        for step in range(1, 51):  # 5 s of updates, 0.1 s apart
            self.clock.now += 0.1
            tracker.update(done=step, loss=Counted())
        records = read_records(tracker.folder)
        self.assertIn(len(records), (5, 6))  # the first write and one a second
        self.assertEqual(Counted.reads, len(records) - 1)

    def test_a_rare_metric_between_writes_is_kept(self):
        tracker = self.tracker()
        tracker.update(done=1, validation=7.0)
        self.clock.now += 0.1
        tracker.update(done=2, loss=1.0)
        self.clock.now += 2.0
        tracker.update(done=3, loss=0.5)
        self.assertEqual(read_records(tracker.folder)[-1]["metrics"], {"validation": 7.0, "loss": 0.5})

    def test_a_metric_with_nothing_to_report_is_skipped(self):
        tracker = self.tracker()
        self.clock.now += 2.0
        tracker.update(done=1, loss=lambda: None)
        self.assertEqual((tracker.latest["metrics"], "non_finite" in tracker.latest), ({}, False))

    def test_time_left_is_work_left_over_the_rate(self):
        tracker = self.tracker()
        for step in range(1, 21):  # 2 units a second
            self.clock.now += 1.0
            tracker.update(done=2 * step)
        self.assertAlmostEqual(tracker.latest["seconds_left"], (100 - 40) / 2.0)
        self.assertAlmostEqual(tracker.latest["fraction"], 0.4)

    def test_time_left_follows_the_recent_rate(self):
        tracker = self.tracker(total=1000, window=10.0)
        done = 0
        for rate in [10] * 30 + [1] * 30:
            self.clock.now += 1.0
            done += rate
            tracker.update(done=done)
        self.assertAlmostEqual(tracker.latest["seconds_left"], (1000 - done) / 1.0, delta=1.0)

    def test_phases_count_on_their_own(self):
        tracker = self.tracker()
        tracker.phase("fit", total=10, unit="updates")
        self.clock.now += 4.0
        tracker.update(done=1, phase_done=4)
        latest = tracker.latest
        self.assertEqual((latest["phase"], latest["phase_done"], latest["phase_total"]), ("fit", 4.0, 10))
        self.assertAlmostEqual(latest["phase_seconds_left"], 6.0)

    def test_states(self):
        with self.tracker() as finished:
            finished.update(done=100)
        self.assertEqual(read_status(finished.folder)["shown_state"], "finished")
        for error, state in ((ValueError("broken"), "failed"), (KeyboardInterrupt(), "stopped")):
            with self.assertRaises(type(error)):
                with self.tracker() as tracker:
                    raise error
            self.assertEqual(read_status(tracker.folder)["shown_state"], state)
        self.assertEqual(len({run["run_id"] for run in list_runs(self.folder.name)}), 3)

    def test_stale_and_dead_runs(self):
        tracker = self.tracker()
        self.assertEqual(read_status(tracker.folder, now=self.clock.now + 1)["shown_state"], "running")
        self.assertEqual(read_status(tracker.folder, now=self.clock.now + 600)["shown_state"], "stale")
        finished = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True, check=True)
        path = os.path.join(tracker.folder, "status.json")
        with open(path) as file:
            status = json.load(file)
        status["process_id"] = int(finished.stdout)  # a process that is gone
        with open(path, "w") as file:
            json.dump(status, file)
        self.assertEqual(read_status(tracker.folder, now=self.clock.now + 1)["shown_state"], "dead")

    def test_not_a_number_is_flagged_and_stays_valid_json(self):
        tracker = self.tracker()
        self.clock.now += 2.0
        tracker.update(done=1, loss=float("nan"))
        with open(os.path.join(tracker.folder, "metrics.jsonl")) as file:
            last = json.loads(file.read().splitlines()[-1], parse_constant=self.fail)
        self.assertEqual((last["metrics"]["loss"], last["non_finite"]), (None, ["loss"]))

    def test_thinning_keeps_the_end_and_every_metric(self):
        tracker = self.tracker(total=1000)
        for step in range(1, 301):
            self.clock.now += 1.0
            tracker.update(done=step, loss=1.0 / step, **({"rare": step} if step == 151 else {}))
        thinned = read_records(tracker.folder, limit=20)
        self.assertLessEqual(len(thinned), 21)
        self.assertEqual(thinned[-1]["done"], 300)
        self.assertTrue(any(record["metrics"].get("rare") == 151 for record in thinned))

    def test_log_output_is_not_a_line_per_write(self):
        tracker = self.tracker(total=100, line_interval=10.0)
        for step in range(1, 101):
            self.clock.now += 1.0
            tracker.update(done=step)
        self.assertLessEqual(len(self.stream.getvalue().splitlines()), 12)
        self.assertIn("100/100 steps", self.stream.getvalue())

    def test_format_duration(self):
        self.assertEqual((format_duration(59.6), format_duration(3725), format_duration(None)), ("1m00s", "1h02m", "-"))

    def test_machine_sample_never_raises(self):
        self.assertIsInstance(training_progress.sample_machine(), dict)


class TestTrainerReports(unittest.TestCase):
    def test_a_short_ik_training_leaves_a_finished_run(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = os.path.join(folder, "runs")
            subprocess.run([sys.executable, repo_path("scripts", "learning", "train.py"), "--steps", "20", "--batch", "64",
                            "--out", os.path.join(folder, "network.npz"), "--log", os.path.join(folder, "log.json")],
                           check=True, capture_output=True, env={**os.environ, "MOJITO_RUNS": runs, "MOJITO_BACKEND": "numpy"})
            run, = list_runs(runs)
        self.assertEqual((run["state"], run["latest"]["fraction"]), ("finished", 1.0))
        self.assertIn("loss", run["latest"]["metrics"])
        self.assertIn("validation_median_error_mm", run["latest"]["metrics"])


if __name__ == "__main__":
    unittest.main()
