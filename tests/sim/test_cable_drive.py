"""The leg variants and the cable drive of mojito/sim/cable_drive.py (docs/TORQUE_STUDY_PLAN.md). Need mujoco."""
import dataclasses
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
except ImportError:  # pragma: no cover
    mujoco = None

if mujoco is not None:
    from mojito.robot import gaits
    from mojito.sim import cable_drive, gait_replay
    from mojito.sim.robot import SimRobot


@unittest.skipIf(mujoco is None, "needs mujoco")
class CableDriveTest(unittest.TestCase):
    def test_total_mass_is_the_same_in_every_variant(self):
        reference = SimRobot().total_mass
        for name, variant in cable_drive.VARIANTS.items():
            with self.subTest(name):
                extra_rotors = 4 * 1e-4 if variant.knee_cable else 0.0  # the virtual motor joints carry a 0.1 g rotor each
                self.assertAlmostEqual(SimRobot(variant=variant).total_mass, reference + extra_rotors, places=9)
        scaled = dataclasses.replace(cable_drive.DEFAULT, link_mass_scale=0.25)
        self.assertAlmostEqual(SimRobot(variant=scaled).total_mass, reference, places=9)

    def test_moving_servos_changes_only_the_roles_named(self):
        masses = cable_drive.VARIANTS["both_in_body"].role_masses()
        default = dict(cable_drive.DEFAULT.role_masses())
        self.assertAlmostEqual(masses["thigh"], default["thigh"] - cable_drive.SERVO_MASS)
        self.assertAlmostEqual(masses["hip"], default["hip"] - cable_drive.SERVO_MASS)
        self.assertAlmostEqual(masses["body"], default["body"] + 8 * cable_drive.SERVO_MASS)
        self.assertEqual(masses["shank"], default["shank"])

    def test_tendon_coefficients_match_finite_differences_of_the_string_length(self):
        # string length = motor_angle - hip_pitch - N knee, so its derivatives are (1, -1, -N)
        for ratio in (1.0, 2.0):
            variant = dataclasses.replace(cable_drive.VARIANTS["both_in_body_cable"], pulley_ratio=ratio)
            sim_robot = SimRobot(variant=variant)
            model, data = sim_robot.model, sim_robot.data
            leg = "FL"
            names = [f"{leg}_knee_motor", f"{leg}_hip_pitch", f"{leg}_knee"]
            addresses = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)] for name in names]
            tendon = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, f"{leg}_cable")
            mujoco.mj_forward(model, data)
            base = data.ten_length[tendon]
            self.assertAlmostEqual(base, 0.0, places=12)  # attach() starts every string unstretched
            for address, expected in zip(addresses, (1.0, -1.0, -ratio)):
                original = data.qpos[address]
                data.qpos[address] = original + 1e-6
                mujoco.mj_forward(model, data)
                self.assertAlmostEqual((data.ten_length[tendon] - base) / 1e-6, expected, places=6)
                data.qpos[address] = original

    def test_motor_targets_are_hip_pitch_plus_ratio_times_knee(self):
        variant = dataclasses.replace(cable_drive.VARIANTS["both_in_body_cable"], pulley_ratio=1.5)
        targets = np.random.default_rng(0).normal(size=(5, 12))
        motors = variant.motor_targets(targets)
        legs, motor_legs = targets.reshape(5, 4, 3), motors.reshape(5, 4, 3)
        np.testing.assert_allclose(motor_legs[..., 2], legs[..., 1] + 1.5 * legs[..., 2])
        np.testing.assert_array_equal(motor_legs[..., :2], legs[..., :2])
        np.testing.assert_array_equal(cable_drive.DEFAULT.motor_targets(targets), targets)  # no cable, no change

    def test_a_stiffer_string_approaches_the_rigid_one(self):
        # standing, 1 s: the stretch (motor angle - hip pitch - knee) falls as the stiffness rises and is tiny for the constraint
        stretches = []
        for stiffness in (25.0, 100.0, None):
            variant = dataclasses.replace(cable_drive.VARIANTS["both_in_body_cable"], cable_stiffness=stiffness)
            sim_robot = SimRobot(height=gait_replay.TROT_STANCE_HEIGHT, variant=variant)
            servo_targets = variant.motor_targets(sim_robot.kinematics.solve(sim_robot.kinematics.stance(sim_robot.stance_height)).reshape(12))
            servo = gait_replay.actuators.Servo(gait_replay.actuators.ServoParams(**gait_replay.TROT_SERVO))
            for _ in range(500):
                sim_robot.step(servo.step(servo_targets, sim_robot.joint_angles(), sim_robot.joint_velocities(), sim_robot.timestep))
            angles = sim_robot.joint_angles().reshape(4, 3)
            knees = variant.knee_angles(sim_robot)
            stretches.append(np.abs(angles[:, 2] - angles[:, 1] - knees).max())
        self.assertGreater(stretches[0], stretches[1])
        self.assertGreater(stretches[1], stretches[2])
        self.assertLess(stretches[2], np.radians(0.3))  # the constraint is MuJoCo's soft one: 0.1 degree measured under the standing load

    def test_default_variant_walks_exactly_like_no_variant(self):
        settings = gait_replay.settings_for(gaits.TROT)
        plain = gait_replay.run_gait(gaits.TROT, (0.1, 0.0), cycles=1, **settings)
        varied = gait_replay.run_gait(gaits.TROT, (0.1, 0.0), cycles=1, variant=cable_drive.DEFAULT, **settings)
        np.testing.assert_array_equal(plain["torque_nm"], varied["torque_nm"])
        np.testing.assert_array_equal(plain["origin_m"], varied["origin_m"])


if __name__ == "__main__":
    unittest.main()
