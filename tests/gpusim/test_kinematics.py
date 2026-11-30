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


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestNetworkKinematics(unittest.TestCase):
    """`NetworkKinematics` (the IK network on the GPU) against `body.Robot` with `ScaledNetworkSolver` (the same network in
    NumPy) and against the closed-form IK."""

    @classmethod
    def setUpClass(cls):
        from mojito.learning.scaled_solver import ScaledNetworkSolver
        from tests.gpusim.common import test_device
        simulation = SimRobot()
        robot, design = simulation.kinematics, simulation.design
        cls.numpy_robot = body.Robot(ScaledNetworkSolver.load(backend="numpy"), lengths=design.lengths,
                                     body_length=design.body_length, body_width=design.body_width)
        cls.analytic_robot = robot
        cls.device = test_device()
        double_network = ScaledNetworkSolver.load(backend="torch", device="cpu", dtype=torch.float64).network
        cls.double = kinematics.NetworkKinematics(robot, double_network, "cpu", dtype=torch.float64)
        single_network = ScaledNetworkSolver.load(backend="torch", device=cls.device).network
        cls.single = kinematics.NetworkKinematics(robot, single_network, cls.device)
        rng = np.random.default_rng(4)
        cls.feet = robot.stance(TROT_STANCE_HEIGHT) + rng.uniform(-0.03, 0.03, (256, 4, 3))

    def test_matches_numpy_network_in_float64(self):
        got = self.double.solve(torch.as_tensor(self.feet)).numpy()
        np.testing.assert_allclose(got, self.numpy_robot.solve(self.feet), atol=1e-9)

    def test_float32_on_the_test_device_matches_numpy_network(self):
        feet = torch.as_tensor(self.feet, dtype=torch.float32, device=self.device)
        np.testing.assert_allclose(self.single.solve(feet).cpu().numpy(), self.numpy_robot.solve(self.feet), atol=1e-4)

    def test_feet_land_near_the_closed_form_targets(self):
        # mm of foot error over all four legs (right legs through the mirror); Stage 0 bar 2 mm at the 95th percentile, x 1.25
        joint_angles = self.double.solve(torch.as_tensor(self.feet)).numpy()
        errors = np.linalg.norm(self.analytic_robot.feet(joint_angles) - self.feet, axis=-1) * 1000
        self.assertLess(np.percentile(errors, 95), 2.5)

    def test_needs_the_torch_backend(self):
        from mojito.learning.scaled_solver import ScaledNetworkSolver
        with self.assertRaises(TypeError):
            kinematics.NetworkKinematics(self.analytic_robot, ScaledNetworkSolver.load(backend="numpy").network, "cpu")


if __name__ == "__main__":
    unittest.main()
