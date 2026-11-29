"""The PyTorch ports of the closed-form IK and the scripted trot against their NumPy originals (float64 here, so the only
difference is the arithmetic order)."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON

if HAS_GPUSIM:
    import torch

    from mojito.gpusim import kinematics
    from mojito.locomotion.env import RAMP_TIME
    from mojito.robot import body, gaits, leg
    from mojito.sim.gait_replay import TROT_STANCE_HEIGHT, commanded_feet
    from mojito.sim.robot import SimRobot


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestKinematics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = SimRobot().kinematics
        cls.batched = kinematics.BatchedKinematics(cls.robot, "cpu", dtype=torch.float64)
        cls.home = cls.robot.stance(TROT_STANCE_HEIGHT)

    def test_analytic_ik_matches_numpy(self):
        rng = np.random.default_rng(0)
        lengths = np.array([0.03, 0.15, 0.15])
        joint_angles = rng.uniform(leg.JOINT_LIMITS[:, 0], leg.JOINT_LIMITS[:, 1], (500, 3))
        targets = leg.forward(joint_angles, lengths)
        expected = leg.analytic_ik(targets, lengths)
        got = kinematics.analytic_ik(torch.as_tensor(targets), torch.as_tensor(lengths)).numpy()
        np.testing.assert_allclose(got, expected, atol=1e-12)

    def test_solve_matches_body_robot(self):
        rng = np.random.default_rng(1)
        feet = self.home + rng.uniform(-0.02, 0.02, (64, 4, 3))
        np.testing.assert_allclose(self.batched.solve(torch.as_tensor(feet)).numpy(), self.robot.solve(feet), atol=1e-12)

    def test_commanded_feet_matches_gait_replay(self):
        """One time and command per world against gait_replay.commanded_feet called world by world (stand_time 0)."""
        rng = np.random.default_rng(2)
        n = 40
        times = rng.uniform(0.0, 4.0, n)
        times[:3] = [0.0, 0.01, RAMP_TIME]  # blend 0, inside the ramp, end of the ramp
        velocity = rng.uniform([0.05, -0.03], [0.25, 0.03], (n, 2))
        yaw_rate = rng.uniform(-0.3, 0.3, n)
        yaw_rate[3] = 0.0  # the straight-line branch
        got = kinematics.commanded_feet(gaits.TROT, torch.as_tensor(self.home), torch.as_tensor(times), RAMP_TIME,
                                        torch.as_tensor(velocity), torch.as_tensor(yaw_rate)).numpy()
        for world in range(n):
            expected = commanded_feet(gaits.TROT, self.home, [times[world]], 0.0, RAMP_TIME, tuple(velocity[world]), float(yaw_rate[world]))[0][0]
            np.testing.assert_allclose(got[world], expected, atol=1e-12, err_msg=f"world {world}")
        np.testing.assert_array_equal(got[0], self.home)

    def test_sway_gaits_are_refused(self):
        with self.assertRaises(NotImplementedError):
            kinematics.commanded_feet(gaits.CRAWL, torch.as_tensor(self.home), torch.zeros(1, dtype=torch.float64), RAMP_TIME,
                                      torch.zeros(1, 2, dtype=torch.float64), torch.zeros(1, dtype=torch.float64))

    def test_mirror_signs_are_the_body_modules(self):
        np.testing.assert_array_equal(self.batched.target_flip.numpy(), body._MIRROR)


if __name__ == "__main__":
    unittest.main()
