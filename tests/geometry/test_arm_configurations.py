"""The explainer videos' arm configurations (robots.ARM_CONFIGURATIONS): forward kinematics against hand-written closed forms,
a structure that gives the free lengths and joint counts the videos state, and the checked-in files."""
import unittest
import warnings

import numpy as np

from mojito.geometry import robots, spec as specmod
from mojito.robot import leg


def limb_of(name):
    return specmod.build_limb(robots.ARM_CONFIGURATIONS[name], "body", "tip")


def planar_tip(angles, segments):
    """Tip of a chain hanging down -z with every joint about y: each segment points along the running sum of the angles."""
    running = np.cumsum(angles, axis=-1)
    x = -np.sum(segments * np.sin(running), axis=-1)
    z = -np.sum(segments * np.cos(running), axis=-1)
    return np.stack([x, np.zeros_like(x), z], axis=-1)


class TestArmConfigurations(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def sample(self, limb, count=50):
        angles = self.rng.uniform(limb.limits[:, 0], limb.limits[:, 1], size=(count, limb.dof))
        lengths = limb.nominal * (1 + self.rng.uniform(-0.1, 0.1, size=(count, limb.n_params)))
        return angles, lengths

    def test_planar_arms_match_the_closed_form(self):
        for name in ("arm_two_link", "arm_three_link", "arm_four_link", "arm_unequal_links"):
            with self.subTest(name):
                limb = limb_of(name)
                angles, lengths = self.sample(limb)
                np.testing.assert_allclose(limb.forward(angles, lengths), planar_tip(angles, lengths), atol=1e-12)

    def test_turret_is_a_yaw_of_a_vertical_two_link_arm(self):
        limb = limb_of("arm_turret")
        angles, lengths = self.sample(limb)
        planar = planar_tip(angles[:, 1:], lengths)
        yaw = angles[:, 0]
        expected = np.stack([planar[:, 0] * np.cos(yaw), planar[:, 0] * np.sin(yaw), planar[:, 2]], axis=-1)
        np.testing.assert_allclose(limb.forward(angles, lengths), expected, atol=1e-12)

    def test_joint_and_length_counts(self):
        counts = {name: (limb_of(name).dof, limb_of(name).n_params) for name in robots.ARM_CONFIGURATIONS}
        self.assertEqual(counts, {"arm_two_link": (2, 2), "arm_three_link": (3, 3), "arm_four_link": (4, 4),
                                  "arm_unequal_links": (2, 2), "arm_turret": (3, 2)})

    def test_every_arm_reaches_about_the_same_distance(self):
        for name in robots.ARM_CONFIGURATIONS:
            self.assertAlmostEqual(limb_of(name).reach, 0.30, places=9, msg=name)

    def test_unequal_arm_differs_from_the_equal_one_only_in_its_lengths(self):
        equal, unequal = limb_of("arm_two_link"), limb_of("arm_unequal_links")
        np.testing.assert_array_equal(equal.limits, unequal.limits)
        self.assertEqual(list(unequal.nominal), [0.20, 0.10])

    def test_rejects_mismatched_lists(self):
        with self.assertRaises(ValueError):
            robots.serial_arm_urdf("bad", [0.1], [(0, 1, 0), (0, 1, 0)], [(-1, 1), (-1, 1)])


class TestSweptVolume(unittest.TestCase):
    """The pose sampler weights poses by the volume the tip sweeps; planar chains have a zero determinant, so need the area."""

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_spatial_chains_keep_the_determinant_formulas(self):
        square = self.rng.normal(size=(10, 3, 3))
        np.testing.assert_allclose(leg.swept_volume(square), np.abs(np.linalg.det(square)))
        wide = self.rng.normal(size=(10, 3, 5))
        np.testing.assert_allclose(leg.swept_volume(wide), np.sqrt(np.linalg.det(wide @ np.swapaxes(wide, -1, -2))))
        tall = self.rng.normal(size=(10, 3, 2))
        np.testing.assert_allclose(leg.swept_volume(tall), np.sqrt(np.linalg.det(np.swapaxes(tall, -1, -2) @ tall)))

    def test_planar_chains_use_the_area_in_their_plane(self):
        for name in ("arm_three_link", "arm_four_link"):
            with self.subTest(name):
                limb = limb_of(name)
                angles = self.rng.uniform(limb.limits[:, 0], limb.limits[:, 1], size=(20, limb.dof))
                jacobian = limb.jacobian(angles, limb.nominal)
                self.assertEqual(np.abs(np.linalg.det(jacobian @ np.swapaxes(jacobian, -1, -2))).max() < 1e-18, True)
                in_plane = jacobian[:, [0, 2], :]  # x and z rows: the y row is zero
                expected = np.sqrt(np.linalg.det(in_plane @ np.swapaxes(in_plane, -1, -2)))
                np.testing.assert_allclose(leg.swept_volume(jacobian), expected, rtol=1e-9)
                self.assertTrue(np.all(leg.swept_volume(jacobian) > 0))

    def test_sampling_a_planar_arm_does_not_divide_by_zero(self):
        limb = limb_of("arm_four_link")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            angles = leg.sample_joint_angles(self.rng, np.tile(limb.nominal, (200, 1)), limb)
        self.assertEqual(angles.shape, (200, 4))


if __name__ == "__main__":
    unittest.main()
