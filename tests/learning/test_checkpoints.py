"""Checkpoint steps are sorted, include the first and last step, and are spaced evenly on a log axis; a short training run
with checkpoints writes loadable weights that reproduce the logged error."""
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from mojito import load_model
from mojito.learning.checkpoints import checkpoint_name, checkpoint_steps
from mojito.results import repo_path
from mojito.robot import leg


class TestCheckpointSteps(unittest.TestCase):
    def test_first_and_last_step_are_always_kept(self):
        steps = checkpoint_steps(40000, 8)
        self.assertEqual(steps[0], 1)
        self.assertEqual(steps[-1], 40000)
        self.assertEqual(steps, sorted(set(steps)))

    def test_spacing_is_even_on_a_log_axis(self):
        steps = np.array(checkpoint_steps(40000, 8))
        ratios = steps[1:] / steps[:-1]
        self.assertLess(ratios.max(), 1.0 * 10 ** (1 / 8) * 1.6)  # rounding at the small steps allows a little slack
        self.assertGreaterEqual(len(steps), 8 * 4)  # four decades

    def test_names_sort_in_training_order(self):
        names = [checkpoint_name(s) for s in checkpoint_steps(40000, 8)]
        self.assertEqual(names, sorted(names))

    def test_rejects_nonsense(self):
        with self.assertRaises(ValueError):
            checkpoint_steps(0, 8)
        with self.assertRaises(ValueError):
            checkpoint_steps(100, 0)


class TestCheckpointedTraining(unittest.TestCase):
    def test_saved_weights_reproduce_the_logged_error(self):
        import json

        with tempfile.TemporaryDirectory() as folder:
            log_path = os.path.join(folder, "log.json")
            subprocess.run(
                [sys.executable, repo_path("scripts", "learning", "train.py"), "--steps", "60", "--batch", "64", "--hidden", "16",
                 "--checkpoint-directory", os.path.join(folder, "checkpoints"), "--checkpoints-per-decade", "2",
                 "--out", os.path.join(folder, "final.npz"), "--log", log_path],
                check=True, capture_output=True)
            rows = [r for r in json.load(open(log_path))["log"] if "checkpoint" in r]
            self.assertEqual([r["step"] for r in rows], checkpoint_steps(60, 2))
            row = rows[-1]
            network = load_model(os.path.join(folder, "checkpoints", row["checkpoint"]), backend="numpy")
            config = network.config
            targets, lengths, _ = leg.sample_batch(np.random.default_rng(10_000), 20000, config)
            error = np.linalg.norm(config.forward(network.predict(targets, lengths), lengths) - targets, axis=1) * 1000
            self.assertAlmostEqual(float(np.median(error)), row["median_mm"], places=4)
            # the last checkpoint is the final network
            final = load_model(os.path.join(folder, "final.npz"), backend="numpy")
            for a, b in zip(network.W, final.W):
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
