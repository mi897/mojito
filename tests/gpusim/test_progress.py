"""The training progress meter: time left from the recent iteration times, one line per `every` iterations in a log."""
import io
import unittest

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON

if HAS_GPUSIM:  # importing mojito.gpusim configures Warp
    from mojito.gpusim.progress import ProgressMeter, format_duration


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def row(iteration):
    return {"iteration": iteration, "samples": 90_000 * (iteration + 1), "mean_return": 100.0 + iteration, "fell_fraction": 0.0,
            "action_std": 0.3}


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestProgress(unittest.TestCase):
    def test_time_left_is_recent_mean_times_remaining(self):
        clock, stream = FakeClock(), io.StringIO()
        meter = ProgressMeter(10, window=2, stream=stream, clock=clock)
        for iteration, duration in enumerate([10.0, 2.0, 4.0]):  # the window keeps the last two: mean 3 s
            clock.now += duration
            meter(row(iteration))
        self.assertAlmostEqual(meter.seconds_left(3), 7 * 3.0)
        self.assertIn("left 0m21s", meter.line(row(2)))
        self.assertIn("it 3/10", meter.line(row(2)))

    def test_log_output_is_one_line_per_every_iterations(self):
        stream = io.StringIO()  # not a terminal
        meter = ProgressMeter(100, every=25, stream=stream, clock=FakeClock())
        for iteration in range(100):
            meter(row(iteration))
        lines = stream.getvalue().splitlines()
        self.assertEqual([line.split("it ")[1].split()[0] for line in lines], ["1/100", "25/100", "50/100", "75/100", "100/100"])
        self.assertNotIn("\r", stream.getvalue())
        self.assertTrue(lines[-1].startswith("[" + "#" * 30 + "]"))

    def test_missing_return_is_shown_as_a_dash(self):
        meter = ProgressMeter(5, stream=io.StringIO(), clock=FakeClock())
        self.assertIn("return -", meter.line({**row(0), "mean_return": None, "fell_fraction": None}))

    def test_format_duration(self):
        self.assertEqual(format_duration(59.6), "1m00s")
        self.assertEqual(format_duration(3725), "1h02m")


if __name__ == "__main__":
    unittest.main()
