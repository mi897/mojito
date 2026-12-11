"""The seed summary of the joint-target policies against NumPy on made-up evaluations (no physics run)."""
import importlib.util
import unittest

import numpy as np

from mojito.results import repo_path


def load():
    path = repo_path("scripts", "gpusim", "summarise_joint_policy_seeds.py")
    spec = importlib.util.spec_from_file_location("summarise_joint_policy_seeds", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSeedSummary(unittest.TestCase):
    def test_mean_and_spread_match_numpy(self):
        module = load()
        rng = np.random.default_rng(0)
        values = {seed: {measure: float(rng.random()) for measure in module.MEASURES} for seed in range(5)}
        gains = {gain: {joint: {"mean": float(rng.random())} for joint in ("abduction", "hip_pitch", "knee")} for gain in ("kp", "kd")}
        evaluations = {seed: {f"{experiment}_seed{seed}": {"nominal": {**values[seed], "learned_gain_multipliers": gains}}
                              for experiment in module.EXPERIMENTS} for seed in range(5)}
        summary = module.summarise(evaluations)
        for measure in module.MEASURES:
            expected = np.array([values[seed][measure] for seed in range(5)])
            got = summary["torque"]["nominal"][measure]
            self.assertAlmostEqual(got["mean"], expected.mean())
            self.assertAlmostEqual(got["standard_deviation"], expected.std(ddof=1))
            self.assertEqual((got["minimum"], got["maximum"]), (expected.min(), expected.max()))
        self.assertAlmostEqual(summary["joint_pd_learned"]["nominal"]["learned_gain_multipliers"]["kp"]["knee"]["mean"],
                               gains["kp"]["knee"]["mean"])


if __name__ == "__main__":
    unittest.main()
