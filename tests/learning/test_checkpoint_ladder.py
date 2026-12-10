import unittest

from mojito.learning.checkpoints import checkpoint_ladder


def row(step, median_mm, checkpoint=True):
    entry = dict(step=step, median_mm=median_mm)
    if checkpoint:
        entry["checkpoint"] = f"step_{step:06d}.npz"
    return entry


class CheckpointLadderTest(unittest.TestCase):
    def test_first_checkpoint_at_or_below_each_level(self):
        log = [row(1, 120.0), row(2, 50.0), row(3, 9.0), row(4, 0.9), row(5, 0.2)]
        rungs = checkpoint_ladder(log, [100.0, 10.0, 1.0])
        self.assertEqual([rung["step"] for rung in rungs], [2, 3, 4])
        self.assertEqual(rungs[1]["checkpoint"], "step_000003.npz")

    def test_equal_to_level_counts(self):
        self.assertEqual(checkpoint_ladder([row(1, 10.0)], [10.0])[0]["step"], 1)

    def test_level_never_reached(self):
        rung = checkpoint_ladder([row(1, 5.0), row(2, 4.0)], [1.0])[0]
        self.assertIsNone(rung["step"])
        self.assertIsNone(rung["exceeded_later"])

    def test_rows_without_a_checkpoint_are_ignored(self):
        log = [row(1, 50.0), row(2, 0.5, checkpoint=False), row(3, 0.6)]
        self.assertEqual(checkpoint_ladder(log, [1.0])[0]["step"], 3)

    def test_noted_when_error_rises_above_the_level_again(self):
        log = [row(1, 8.0), row(2, 12.0), row(3, 7.0)]
        rung = checkpoint_ladder(log, [10.0])[0]
        self.assertEqual(rung["step"], 1)
        self.assertTrue(rung["exceeded_later"])


if __name__ == "__main__":
    unittest.main()
