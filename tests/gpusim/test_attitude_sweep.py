"""scripts/gpusim/attitude_sweep.py: the set points it asks for and how it adds episodes up (no simulation needed)."""
import importlib.util
import os
import sys
import unittest

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "scripts", "gpusim"))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "needs mujoco")
class AttitudeSweepTest(unittest.TestCase):
    def test_set_points_are_symmetric_on_both_axes(self):
        from attitude_sweep import set_points

        points = set_points(5.0, 5)
        self.assertEqual([value for axis, value in points if axis == "roll"], [-5.0, -2.5, 0.0, 2.5, 5.0])
        self.assertEqual([value for axis, value in points if axis == "pitch"], [-5.0, -2.5, 0.0, 2.5, 5.0])

    def test_a_point_is_the_mean_of_its_episodes_and_the_count_of_falls(self):
        from attitude_sweep import summarise_point

        run = {"mean_roll_deg": 1.0, "mean_pitch_deg": 2.0, "roll_error_deg": 0.5, "pitch_error_deg": 0.5,
               "tracking_error_m_s": 0.02, "share_of_steps_above_margin": 0.5, "unreachable_share": 0.0, "fell": False}
        row = summarise_point([run, {**run, "mean_pitch_deg": 4.0, "fell": True}], "pitch", 2.5)
        self.assertEqual((row["pitch_mean_deg"], row["episodes"], row["falls"], row["set_point_deg"]), (3.0, 2, 1, 2.5))


if __name__ == "__main__":
    unittest.main()
