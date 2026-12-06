"""The servos-in-the-body design (placeholders.SIM_QUADRUPED_MOTORS_IN_BODY, mjcf.servo_mounts): mass is conserved and the
centre of mass is where the arithmetic on the moved masses puts it (needs mujoco)."""
import importlib.util
import unittest

import numpy as np

from mojito.geometry.placeholders import MOTOR_LAYOUTS, SERVO_WITH_MOUNT, SIM_QUADRUPED, SIM_QUADRUPED_MOTORS_IN_BODY, design_for


class DesignTest(unittest.TestCase):
    def test_total_mass_is_the_same(self):
        self.assertAlmostEqual(SIM_QUADRUPED_MOTORS_IN_BODY.total_mass, SIM_QUADRUPED.total_mass, places=12)

    def test_what_stays_in_a_leg_is_the_link_and_its_board(self):
        masses = SIM_QUADRUPED_MOTORS_IN_BODY.masses
        self.assertAlmostEqual(masses["hip"], SIM_QUADRUPED.masses["hip"] - SERVO_WITH_MOUNT, places=12)
        self.assertAlmostEqual(masses["thigh"], SIM_QUADRUPED.masses["thigh"] - SERVO_WITH_MOUNT, places=12)
        self.assertAlmostEqual(masses["corner_servos"], 2 * SERVO_WITH_MOUNT, places=12)

    def test_layout_names(self):
        self.assertIs(design_for("in_links"), SIM_QUADRUPED)
        self.assertIs(design_for("in_body"), SIM_QUADRUPED_MOTORS_IN_BODY)
        with self.assertRaises(ValueError):
            design_for("on_the_legs")
        self.assertEqual(MOTOR_LAYOUTS, ("in_links", "in_body"))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "needs mujoco")
class ModelTest(unittest.TestCase):
    def build(self, design):
        import mujoco

        from mojito.sim.robot import SimRobot
        robot = SimRobot(design)
        mujoco.mj_forward(robot.model, robot.data)
        return robot

    def test_model_mass_is_conserved(self):
        for design in (SIM_QUADRUPED, SIM_QUADRUPED_MOTORS_IN_BODY):
            self.assertAlmostEqual(float(self.build(design).model.body_subtreemass[1]), design.total_mass, places=9)

    def test_servos_are_on_the_walls_and_in_the_corners(self):
        robot = self.build(SIM_QUADRUPED_MOTORS_IN_BODY)
        origin, rotation = robot.origin(), robot.body_rotation()
        half_length, half_width = SIM_QUADRUPED.body_length / 2, SIM_QUADRUPED.body_width / 2
        for leg in ("FL", "FR", "RL", "RR"):
            forward, left = (1 if leg[0] == "F" else -1), (1 if leg[1] == "L" else -1)
            abduction = rotation.T @ (robot.data.geom(f"{leg}_abduction_servo").xpos - origin)
            corner = rotation.T @ (robot.data.geom(f"{leg}_corner_servos").xpos - origin)
            self.assertLess(abs(abduction[0]), half_length)
            self.assertGreater(abduction[0] * forward, half_length - 0.02)  # on the leg's own end wall
            self.assertGreater(abduction[1] * left, 0.0)
            self.assertGreater(corner[0] * forward, half_length - 0.02)
            self.assertGreater(corner[1] * left, half_width - 0.02)

    def test_centre_of_mass_moves_as_the_arithmetic_says(self):
        before, after = self.build(SIM_QUADRUPED), self.build(SIM_QUADRUPED_MOTORS_IN_BODY)
        total = SIM_QUADRUPED.total_mass

        def centre(robot):
            return robot.body_rotation().T @ (robot.data.subtree_com[1] - robot.origin())
        # independent of the model's own sum: the change in the moment of the masses that moved, over the total
        moment = np.zeros(3)
        for leg in ("FL", "FR", "RL", "RR"):
            for role, kept in (("hip", after.model.body(f"{leg}_hip").mass[0]), ("thigh", after.model.body(f"{leg}_thigh").mass[0])):
                moved = before.model.body(f"{leg}_{role}").mass[0] - kept
                self.assertAlmostEqual(float(moved), SERVO_WITH_MOUNT, places=9)
        for geom_name in [f"{leg}_{kind}" for leg in ("FL", "FR", "RL", "RR") for kind in ("abduction_servo", "corner_servos")]:
            role = "abduction_servo" if geom_name.endswith("abduction_servo") else "corner_servos"
            moment += SIM_QUADRUPED_MOTORS_IN_BODY.masses[role] * (after.body_rotation().T @ (after.data.geom(geom_name).xpos - after.origin()))
        for leg in ("FL", "FR", "RL", "RR"):
            for role in ("hip", "thigh"):
                position = before.body_rotation().T @ (before.data.body(f"{leg}_{role}").xipos - before.origin())
                moment -= SERVO_WITH_MOUNT * position
        # the abduction servos (with boards) were in the body at its centre (the origin): no moment there; the corner pairs'
        # moved-out masses were taken from the links above; the boards' 3 g stay: the remainder of each link keeps its place
        expected = centre(before) + moment / total
        self.assertTrue(np.allclose(centre(after), expected, atol=1e-6), (centre(after), expected))


if __name__ == "__main__":
    unittest.main()
