import unittest

import numpy as np

from mojito.geometry import spec as specmod
from mojito.learning.error_map import reachable_grid, tip_error_mm
from mojito.results import repo_path


class ErrorMapTest(unittest.TestCase):
    def setUp(self):
        name = "arm_two_link"
        robot = specmod.load_robot(repo_path("robots", name, f"{name}.urdf"), repo_path("robots", name, f"{name}.json"))
        self.limb = next(iter(robot.groups.values())).canonical

    def test_error_is_zero_when_angles_make_the_target(self):
        rng = np.random.default_rng(1)
        angles = rng.uniform(self.limb.limits[:, 0], self.limb.limits[:, 1], size=(20, 2))
        first, second = self.limb.nominal
        total = angles[:, 0] + angles[:, 1]
        # Planar two-link formula (independent of kinematics.fk); the sign of the y rotation is the one the URDF uses.
        targets = np.stack([first * np.sin(angles[:, 0]) + second * np.sin(total), np.zeros(20), -first * np.cos(angles[:, 0]) - second * np.cos(total)], axis=1)
        errors = tip_error_mm(self.limb, self.limb.nominal, angles, targets)
        flipped = tip_error_mm(self.limb, self.limb.nominal, angles, targets * np.array([-1, 1, 1]))
        self.assertTrue(np.allclose(errors, 0, atol=1e-6) or np.allclose(flipped, 0, atol=1e-6))

    def test_error_is_the_distance_to_a_shifted_target_in_millimetres(self):
        angles = np.array([[0.3, 0.8]])
        tip = np.array([[0.0, 0.0, 0.0]])
        zero = tip_error_mm(self.limb, self.limb.nominal, angles, tip)  # distance of the tip from the origin
        shifted = tip_error_mm(self.limb, self.limb.nominal, angles, tip + np.array([[0.0, 0.003, 0.0]]))  # move the target 3 mm sideways (y)
        self.assertAlmostEqual(float(shifted[0] ** 2 - zero[0] ** 2), 9.0, places=6)  # y is perpendicular to the tip's x-z plane

    def test_reachable_cells_lie_inside_the_arm_reach(self):
        x_edges, z_edges, targets, reachable = reachable_grid(self.limb, self.limb.nominal, cells=40, samples=50000)
        self.assertTrue(reachable.any() and not reachable.all())
        distance = np.linalg.norm(targets[reachable], axis=1)
        half_cell = np.hypot(x_edges[1] - x_edges[0], z_edges[1] - z_edges[0])
        self.assertLessEqual(distance.max(), sum(self.limb.nominal) + half_cell)

    def test_grid_orientation(self):
        _, _, targets, _ = reachable_grid(self.limb, self.limb.nominal, cells=10, samples=1000)
        self.assertTrue(np.all(np.diff(targets[0, :, 0]) > 0) and np.all(np.diff(targets[:, 0, 2]) > 0))


if __name__ == "__main__":
    unittest.main()
