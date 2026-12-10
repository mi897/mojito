import unittest

import numpy as np

from mojito.geometry import spec as specmod
from mojito.learning.error_map import reachable_slice
from mojito.learning.limb_drawing import joint_positions
from mojito.learning.reachable_path import reachable_path
from mojito.results import repo_path
from mojito.robot import leg


def turret():
    robot = specmod.load_robot(repo_path("robots", "arm_turret", "arm_turret.urdf"), repo_path("robots", "arm_turret", "arm_turret.json"))
    return next(iter(robot.groups.values())).canonical


class LimbDrawingTest(unittest.TestCase):
    def test_leg_segments_keep_their_lengths_and_the_foot_is_forward_kinematics(self):
        limb = leg.LegConfig()
        angles, tips = reachable_path(limb, limb.nominal, 30)
        points = joint_positions(limb, angles, limb.nominal)
        abduction_offset, upper, lower = limb.nominal
        self.assertTrue(np.allclose(np.linalg.norm(points[:, 1] - points[:, 0], axis=1), abduction_offset))
        self.assertTrue(np.allclose(np.linalg.norm(points[:, 2] - points[:, 1], axis=1), upper))
        self.assertTrue(np.allclose(np.linalg.norm(points[:, 3] - points[:, 2], axis=1), lower))
        self.assertTrue(np.allclose(points[:, -1], tips))

    def test_turret_links_keep_their_lengths_while_the_tip_moves_in_three_dimensions(self):
        limb = turret()
        angles, tips = reachable_path(limb, limb.nominal, 40)
        points = joint_positions(limb, angles, limb.nominal)
        self.assertTrue(np.allclose(points[:, -1], tips))
        first, second = limb.nominal
        # The last two segments are the two links (the first points are the turret joints at the origin).
        self.assertTrue(np.allclose(np.linalg.norm(points[:, -1] - points[:, -2], axis=1), second))
        self.assertTrue(np.allclose(np.linalg.norm(points[:, -2] - points[:, -3], axis=1), first))
        self.assertGreater(np.ptp(tips[:, 1]), 0.01)  # the tip leaves the x-z plane


class ReachableSliceTest(unittest.TestCase):
    def test_a_known_pose_lands_in_a_reachable_cell_and_far_cells_do_not(self):
        limb = turret()
        for plane, (first, second, held) in {"side": (0, 2, 1), "top": (0, 1, 2)}.items():
            first_edges, second_edges, targets, reachable, held_value = reachable_slice(limb, limb.nominal, plane, cells=30, samples=100000)
            self.assertTrue(reachable.any() and not reachable.all())
            self.assertTrue(np.allclose(targets[..., held], held_value))
            # Every flagged cell is within the arm's total length of the base, plus a cell diagonal.
            distance = np.linalg.norm(targets[reachable], axis=1)
            diagonal = np.hypot(first_edges[1] - first_edges[0], second_edges[1] - second_edges[0])
            self.assertLessEqual(distance.max(), sum(limb.nominal) + diagonal)
            # The pose with every joint in the middle of its range has its tip at distance from the base given by the two links.
            middle = limb.limits.mean(axis=1)[None]
            tip = limb.forward(middle, np.asarray(limb.nominal)[None])[0]
            if abs(tip[held] - held_value) < 0.002:
                column = np.searchsorted(first_edges, tip[first]) - 1
                row = np.searchsorted(second_edges, tip[second]) - 1
                self.assertTrue(reachable[row, column])
