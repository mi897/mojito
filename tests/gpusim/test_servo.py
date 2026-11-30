"""The Warp servo kernel against `actuators.Servo`, torque for torque, with per-world latency and stall torque."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, warp_device

if HAS_GPUSIM:
    import warp as wp

    from mojito.gpusim.servo import BatchedServo, n_delay_steps, stall_torques
    from mojito.sim import actuators
    from mojito.sim.gait_replay import TROT_SERVO


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestServo(unittest.TestCase):
    def test_torques_match_actuators_servo(self):
        rng = np.random.default_rng(0)
        dt, n_worlds, n_steps, steps_per_command = 0.002, 6, 120, 10
        params = actuators.ServoParams(**TROT_SERVO)
        latencies = np.array([0.0, 0.002, 0.01, 0.02, 0.031, 0.04])   # 0, 1, 5, 10, 16, 20 steps
        torque_scales = rng.uniform(0.8, 1.0, n_worlds)
        references = [actuators.Servo(actuators.ServoParams(**TROT_SERVO, torque_scale=scale, latency=latency))
                      for scale, latency in zip(torque_scales, latencies)]
        device = warp_device()
        servo = BatchedServo(n_worlds, params, dt, max_latency=0.04, device=device)
        with wp.ScopedDevice(device):
            servo.n_delay.assign(n_delay_steps(latencies, dt))
            servo.stall_torque.assign(stall_torques(params, torque_scales).astype(np.float32))
            identity = wp.array(np.arange(12, dtype=np.int32), dtype=int)
            ctrl = wp.zeros((n_worlds, 12), dtype=float)
            expected_peak = np.zeros((n_worlds, 12))
            # targets near the middle of a quantisation count, so float32 and float64 round them the same way
            for step in range(n_steps):
                if step % steps_per_command == 0:
                    counts = rng.integers(-150, 150, (n_worlds, 12)) + rng.uniform(-0.3, 0.3, (n_worlds, 12))
                    targets = (params.centre + counts * params.resolution).astype(np.float32)
                    servo.targets.assign(targets)
                angles = (params.centre + (rng.integers(-150, 150, (n_worlds, 12)) + rng.uniform(-0.3, 0.3, (n_worlds, 12)))
                          * params.resolution).astype(np.float32)
                velocities = rng.uniform(-8.0, 8.0, (n_worlds, 12)).astype(np.float32)
                velocities[:, 0] = 0.0  # the sign(0) case
                qpos, qvel = wp.array(angles, dtype=float), wp.array(velocities, dtype=float)
                servo.launch(qpos, qvel, identity, identity, identity, ctrl)
                got = ctrl.numpy()
                for world, reference in enumerate(references):
                    expected = reference.step(targets[world].astype(float), angles[world].astype(float), velocities[world].astype(float), dt)
                    np.testing.assert_allclose(got[world], expected, atol=2e-5, err_msg=f"step {step}, world {world}")
                    expected_peak[world] = np.maximum(expected_peak[world], np.abs(expected))
            np.testing.assert_allclose(servo.torque_peak.numpy(), expected_peak, atol=2e-5)  # never zeroed here: over all steps

    def test_latency_beyond_the_buffer_is_refused(self):
        servo = BatchedServo(2, actuators.ServoParams(), 0.002, max_latency=0.02, device=warp_device())
        with self.assertRaises(ValueError):
            servo.check_latency([0.01, 0.03])

    def test_stall_torques_follow_servo_params(self):
        params = actuators.ServoParams(**TROT_SERVO)
        np.testing.assert_allclose(stall_torques(params, [0.8, 1.0]),
                                   [actuators.ServoParams(**TROT_SERVO, torque_scale=scale).stall_torque for scale in (0.8, 1.0)])


if __name__ == "__main__":
    unittest.main()
