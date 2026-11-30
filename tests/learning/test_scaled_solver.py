"""The scaled leg IK network (`mojito/learning/scaled_solver.py`): the scaling property it rests on, checked against
`leg.forward`, and the solver against the closed-form IK on the simulator's leg, which is outside the network's training
range unless scaled."""
import unittest

import numpy as np

from mojito.geometry.placeholders import NOMINAL_LENGTHS, SIM_QUADRUPED
from mojito.learning.scaled_solver import ScaledNetworkSolver, leg_scale
from mojito.robot import body, leg


def foot_errors_mm(joint_angles, targets, lengths):
    return np.linalg.norm(leg.forward(joint_angles, lengths) - targets, axis=-1) * 1000


class TestScaling(unittest.TestCase):
    def test_forward_kinematics_is_homogeneous_in_the_lengths(self):
        # forward(joint_angles, s lengths) = s forward(joint_angles, lengths): what makes the scaling exact
        rng = np.random.default_rng(0)
        joint_angles = rng.uniform(leg.JOINT_LIMITS[:, 0], leg.JOINT_LIMITS[:, 1], (200, 3))
        lengths = NOMINAL_LENGTHS * rng.uniform(0.8, 1.2, (200, 3))
        scale = rng.uniform(0.5, 2.0, (200, 1))
        np.testing.assert_allclose(leg.forward(joint_angles, scale * lengths), scale * leg.forward(joint_angles, lengths), atol=1e-12)

    def test_closed_form_ik_is_unchanged_by_scaling(self):
        rng = np.random.default_rng(1)
        joint_angles = rng.uniform(leg.JOINT_LIMITS[:, 0], leg.JOINT_LIMITS[:, 1], (200, 3))
        targets = leg.forward(joint_angles, SIM_QUADRUPED.lengths)
        np.testing.assert_allclose(leg.analytic_ik(targets / 1.25, SIM_QUADRUPED.lengths / 1.25),
                                   leg.analytic_ik(targets, SIM_QUADRUPED.lengths), atol=1e-9)

    def test_simulator_leg_scales_to_the_nominal_leg(self):
        # SIM_QUADRUPED's leg is a uniform 1.25 times the Stage 0-1 leg, so it goes in at exactly the nominal lengths
        scale = leg_scale(SIM_QUADRUPED.lengths, NOMINAL_LENGTHS)
        np.testing.assert_allclose(SIM_QUADRUPED.lengths / scale, NOMINAL_LENGTHS, atol=1e-12)


class TestScaledNetworkSolver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = ScaledNetworkSolver.load(backend="numpy")

    def workspace_targets(self, lengths, n_samples=20000, seed=2):
        rng = np.random.default_rng(seed)
        tiled = np.tile(lengths, (n_samples, 1))
        return leg.forward(leg.sample_joint_angles(rng, tiled, self.solver.network.config), tiled), tiled

    def test_nominal_leg_is_the_network_unchanged(self):
        targets, lengths = self.workspace_targets(NOMINAL_LENGTHS, n_samples=500)
        np.testing.assert_allclose(self.solver.predict(targets, lengths), self.solver.network.predict(targets, lengths), atol=1e-12)

    def test_simulator_leg_meets_the_stage0_bar_scaled(self):
        # Stage 0 bar: median 1 mm, 95th percentile 2 mm on the nominal leg; times 1.25 on a leg 1.25 times as large
        targets, lengths = self.workspace_targets(SIM_QUADRUPED.lengths)
        errors = foot_errors_mm(self.solver.predict(targets, lengths), targets, lengths)
        self.assertLess(np.median(errors), 1.25)
        self.assertLess(np.percentile(errors, 95), 2.5)

    def test_unscaled_network_misses_the_bar_on_the_simulator_leg(self):
        # why the scaling is needed: the simulator leg is outside the network's ±10% training range
        targets, lengths = self.workspace_targets(SIM_QUADRUPED.lengths)
        errors = foot_errors_mm(self.solver.network.predict(targets, lengths), targets, lengths)
        self.assertGreater(np.median(errors), 1.25)

    def test_body_robot_with_the_solver_stands_like_the_closed_form(self):
        geometry = dict(lengths=SIM_QUADRUPED.lengths, body_length=SIM_QUADRUPED.body_length, body_width=SIM_QUADRUPED.body_width)
        network_robot = body.Robot(self.solver, **geometry)
        analytic_robot = body.Robot(body.AnalyticSolver(), **geometry)
        rng = np.random.default_rng(3)
        feet = analytic_robot.stance(SIM_QUADRUPED.stance_height) + rng.uniform(-0.03, 0.03, (100, 4, 3))
        errors = np.linalg.norm(network_robot.feet(network_robot.solve(feet)) - feet, axis=-1) * 1000
        self.assertLess(np.percentile(errors, 95), 2.5)  # mm, all four legs, left and right

    def test_rejects_a_network_for_another_limb(self):
        class OtherLimb:
            config = type("Config", (), {"dof": 2, "n_params": 2, "nominal": np.ones(2)})()
        with self.assertRaises(TypeError):
            ScaledNetworkSolver(OtherLimb())


if __name__ == "__main__":
    unittest.main()
