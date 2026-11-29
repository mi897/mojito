"""BatchedRobot (MuJoCo Warp) against SimRobot (CPU MuJoCo) with the CPU servo model: per-world mass and friction, the servo
in the loop, CUDA-graph replay and resets."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device, warp_device

if HAS_GPUSIM:
    import torch

    from mojito.geometry.placeholders import SIM_QUADRUPED
    from mojito.gpusim import physics
    from mojito.gpusim.servo import n_delay_steps, stall_torques
    from mojito.sim import actuators
    from mojito.sim.gait_replay import TROT_SERVO, TROT_STANCE_HEIGHT
    from mojito.sim.robot import SimRobot

N_SUBSTEPS = 10
MASS_SCALES = [0.8, 1.0, 1.2]
FRICTIONS = [0.6, 1.0, 1.2]
LATENCIES = [0.01, 0.02, 0.04]
TORQUE_SCALES = [0.8, 0.9, 1.0]


def wobble_targets(home_angles, period):
    """Joint targets that move the robot: the standing angles plus 0.15 rad sinusoids, different per joint."""
    return home_angles + 0.15 * np.sin(2 * np.pi * (period * 0.02) / 0.4 + np.arange(12))


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestBatchedRobot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = actuators.ServoParams(**TROT_SERVO)
        cls.robot = physics.BatchedRobot(3, cls.params, N_SUBSTEPS, max_latency=0.04, mass_scales=MASS_SCALES, frictions=FRICTIONS,
                                         height=TROT_STANCE_HEIGHT, device=warp_device())
        cls.device = torch.device(test_device())

    def set_servo(self, robot):
        robot.set_servo(torch.ones(3, dtype=torch.bool, device=self.device),
                        torch.as_tensor(stall_torques(self.params, TORQUE_SCALES), dtype=torch.float32, device=self.device),
                        torch.as_tensor(n_delay_steps(LATENCIES, 0.002), device=self.device))

    def test_world_constants_equal_a_rebuilt_model(self):
        model = self.robot.reference.model
        floor = model.geom("floor").id
        constants = physics.world_constants(model, MASS_SCALES, FRICTIONS, [floor, *self.robot.reference.pad_legs])
        for world, scale in enumerate(MASS_SCALES):
            rebuilt = SimRobot(height=TROT_STANCE_HEIGHT, masses={role: mass * scale for role, mass in SIM_QUADRUPED.masses.items()}).model
            for name in physics.MASS_FIELDS:
                np.testing.assert_allclose(constants[name][world], getattr(rebuilt, name), rtol=1e-12, atol=1e-15, err_msg=name)
            for geom in [floor, *self.robot.reference.pad_legs]:
                self.assertEqual(constants["geom_friction"][world, geom, 0], FRICTIONS[world])

    def test_follows_cpu_mujoco_with_the_servo(self):
        """0.3 s of wobbling under the servo: every world against a CPU SimRobot built with its mass, friction and servo."""
        robot = self.robot
        robot.reset_worlds(torch.ones(3, dtype=torch.bool, device=self.device))
        self.set_servo(robot)
        home_angles = robot.reference.joint_angles().copy()
        references = []
        for scale, friction, latency, torque_scale in zip(MASS_SCALES, FRICTIONS, LATENCIES, TORQUE_SCALES):
            cpu = SimRobot(height=TROT_STANCE_HEIGHT, masses={role: mass * scale for role, mass in SIM_QUADRUPED.masses.items()})
            for geom in [cpu.model.geom("floor").id, *cpu.pad_legs]:
                cpu.model.geom_friction[geom, 0] = friction
            references.append((cpu, actuators.Servo(actuators.ServoParams(**TROT_SERVO, torque_scale=torque_scale, latency=latency))))
        worst = 0.0
        for period in range(15):
            targets = wobble_targets(home_angles, period)
            robot.targets.copy_(torch.as_tensor(np.tile(targets, (3, 1)), dtype=torch.float32))
            robot.run_period()
            got = robot.qpos.cpu().numpy()
            for world, (cpu, servo) in enumerate(references):
                for _ in range(N_SUBSTEPS):
                    cpu.step(servo.step(targets, cpu.joint_angles(), cpu.joint_velocities(), 0.002))
                worst = max(worst, float(np.abs(got[world] - cpu.data.qpos).max()))
        # float32 against float64 through contact, so not exact; measured 1.1e-6 on an RTX 5070, the limit leaves a margin
        self.assertLess(worst, 1e-4)

    def test_graph_replay_equals_plain_launches(self):
        if test_device() != "cuda":
            self.skipTest("CUDA graphs need a GPU")
        results = []
        for use_graph in (True, False):
            robot = physics.BatchedRobot(3, self.params, N_SUBSTEPS, max_latency=0.04, mass_scales=MASS_SCALES, frictions=FRICTIONS,
                                         height=TROT_STANCE_HEIGHT, device=warp_device(), use_graph=use_graph)
            self.set_servo(robot)
            home_angles = robot.reference.joint_angles().copy()
            for period in range(5):
                robot.targets.copy_(torch.as_tensor(np.tile(wobble_targets(home_angles, period), (3, 1)), dtype=torch.float32))
                robot.run_period()
            results.append(robot.qpos.cpu().numpy())
        np.testing.assert_allclose(results[0], results[1], atol=1e-6)

    def test_reset_restores_the_start(self):
        robot = self.robot
        everyone = torch.ones(3, dtype=torch.bool, device=self.device)
        robot.reset_worlds(everyone)
        start = robot.qpos.cpu().numpy().copy()
        robot.targets.copy_(torch.as_tensor(np.tile(wobble_targets(robot.reference.joint_angles(), 3), (3, 1)), dtype=torch.float32))
        robot.run_period()
        moved = robot.qpos.cpu().numpy().copy()
        self.assertGreater(np.abs(moved - start).max(), 1e-4)
        robot.reset_worlds(torch.tensor([True, False, True], device=self.device))
        after = robot.qpos.cpu().numpy()
        np.testing.assert_allclose(after[[0, 2]], start[[0, 2]], atol=1e-7)
        np.testing.assert_allclose(after[1], moved[1])


if __name__ == "__main__":
    unittest.main()
