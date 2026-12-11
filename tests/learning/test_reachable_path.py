import unittest

import numpy as np

from mojito.geometry import spec as specmod
from mojito.learning.reachable_path import reachable_path
from mojito.results import repo_path


class ReachablePathTest(unittest.TestCase):
    def setUp(self):
        name = "arm_two_link"
        robot = specmod.load_robot(repo_path("robots", name, f"{name}.urdf"), repo_path("robots", name, f"{name}.json"))
        self.limb = next(iter(robot.groups.values())).canonical

    def test_angles_inside_limits_and_path_closed(self):
        angles, _ = reachable_path(self.limb, self.limb.nominal, 200)
        self.assertTrue(np.all(angles >= self.limb.limits[:, 0]) and np.all(angles <= self.limb.limits[:, 1]))
        step = np.linalg.norm(np.diff(angles, axis=0), axis=1).max()
        wrap = np.linalg.norm(angles[0] - angles[-1])
        self.assertLess(wrap, 3 * step)  # the last point is one step before the first: no jump

    def test_tip_matches_planar_two_link_formula(self):
        # Independent of kinematics.fk: for two links about y hanging down -z, with angles a (upper) and b (lower, relative),
        # x = l1 sin(a) + l2 sin(a + b), z = -l1 cos(a) - l2 cos(a + b). The sign of the y rotation is fixed by checking one point.
        angles, tips = reachable_path(self.limb, self.limb.nominal, 50)
        first_length, second_length = self.limb.nominal
        total = angles[:, 0] + angles[:, 1]
        for sign in (1.0, -1.0):
            x = sign * (first_length * np.sin(angles[:, 0]) + second_length * np.sin(total))
            z = -(first_length * np.cos(angles[:, 0]) + second_length * np.cos(total))
            if np.allclose(tips[:, 0], x, atol=1e-9):
                np.testing.assert_allclose(tips[:, 2], z, atol=1e-9)
                np.testing.assert_allclose(tips[:, 1], 0.0, atol=1e-9)
                return
        self.fail("tip does not match the planar two-link formula for either sign of rotation")


if __name__ == "__main__":
    unittest.main()
