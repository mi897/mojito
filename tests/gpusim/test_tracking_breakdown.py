"""scripts/gpusim/tracking_breakdown.py against rollout's own tracking error (CPU environment; needs mujoco only)."""
import importlib.util
import os
import sys
import unittest

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpusim"))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "needs mujoco")
class TrackingBreakdownTest(unittest.TestCase):
    def test_planar_error_is_rollouts_and_its_parts_bound_it(self):
        from tracking_breakdown import episode_errors

        from mojito.locomotion.env import LocomotionEnv
        from mojito.locomotion.rollout import rollout

        class Stand:  # a zero residual: the scripted trot
            def act(self, observation):
                return np.zeros(12)

        parts = episode_errors(LocomotionEnv(), Stand(), 10_000)
        self.assertAlmostEqual(parts["planar_error_m_s"], rollout(LocomotionEnv(), None, 10_000)["tracking_error_m_s"], places=12)
        # |(x, y)| lies between max(|x|, |y|) and |x| + |y|, and so do the means
        self.assertGreaterEqual(parts["planar_error_m_s"], max(parts["forward_error_m_s"], parts["lateral_error_m_s"]))
        self.assertLessEqual(parts["planar_error_m_s"], parts["forward_error_m_s"] + parts["lateral_error_m_s"])
        self.assertLessEqual(abs(parts["forward_error_signed_m_s"]), parts["forward_error_m_s"])


if __name__ == "__main__":
    unittest.main()
