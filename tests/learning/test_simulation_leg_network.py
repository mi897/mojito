"""The leg IK network trained for the simulator's leg (weights/ik_leg_simulation.npz) against the closed-form geometry:
its lengths are inside the training range, and its foot error meets the Stage 0 bar times 1.25 (the leg is 1.25 times larger)."""
import unittest

import numpy as np

from mojito import load_model
from mojito.geometry.placeholders import SIM_QUADRUPED
from mojito.results import repo_path
from mojito.robot import body, leg


class TestSimulationLegNetwork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = load_model(repo_path("weights", "ik_leg_simulation.npz"), backend="numpy")

    def test_trained_around_the_simulator_leg(self):
        np.testing.assert_allclose(self.network.config.nominal, SIM_QUADRUPED.lengths)

    def test_meets_the_stage0_bar_scaled_to_the_larger_leg(self):
        rng = np.random.default_rng(2)
        lengths = np.tile(SIM_QUADRUPED.lengths, (20000, 1))
        targets = leg.forward(leg.sample_joint_angles(rng, lengths, self.network.config), lengths)
        errors = np.linalg.norm(leg.forward(self.network.predict(targets, lengths), lengths) - targets, axis=-1) * 1000
        self.assertLess(np.median(errors), 1.25)
        self.assertLess(np.percentile(errors, 95), 2.5)

    def test_all_four_legs_land_on_their_targets(self):
        geometry = dict(lengths=SIM_QUADRUPED.lengths, body_length=SIM_QUADRUPED.body_length, body_width=SIM_QUADRUPED.body_width)
        network_robot = body.Robot(self.network, **geometry)
        rng = np.random.default_rng(3)
        stance = body.Robot(body.AnalyticSolver(), **geometry).stance(SIM_QUADRUPED.stance_height)
        feet = stance + rng.uniform(-0.03, 0.03, (100, 4, 3))
        errors = np.linalg.norm(network_robot.feet(network_robot.solve(feet)) - feet, axis=-1) * 1000
        self.assertLess(np.percentile(errors, 95), 2.5)


if __name__ == "__main__":
    unittest.main()
