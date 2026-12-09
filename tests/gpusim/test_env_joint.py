"""The joint-target and torque action modes, learned gains and gain randomisation of the GPU environment (no CPU twin: the CPU
environment refuses these configurations, which is tested too)."""
import unittest
from dataclasses import replace

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device

if HAS_GPUSIM:
    import torch

    from mojito.gpusim.env import BatchedLocomotionEnv
    from mojito.locomotion import env as locomotion_env
    from mojito.locomotion.env import GAIN_RANGE, JOINT_HALF_RANGE, EnvConfig, Randomisation
    from mojito.robot import body


def make(n_worlds=2, **overrides):
    config = EnvConfig(episode_time=2.0, randomisation=overrides.pop("randomisation", Randomisation.none()), **overrides)
    return BatchedLocomotionEnv(n_worlds, config, seed=0, device=test_device())


def stand(env):
    zero = torch.zeros(env.n_worlds, env.n_actions, device=env.torch_device)
    for _ in range(env.n_stand_steps):
        env.step(zero)
    return zero


class TestConfig(unittest.TestCase):
    def test_action_counts_and_validation(self):
        self.assertEqual(EnvConfig().n_actions, 12)
        self.assertEqual(EnvConfig(action_mode="joint_target", learn_gains=True).n_actions, 36)
        with self.assertRaises(ValueError):
            EnvConfig(action_mode="torque", learn_gains=True)
        with self.assertRaises(ValueError):
            EnvConfig(action_mode="nonsense")

    def test_the_cpu_environment_refuses_what_only_the_gpu_one_has(self):
        for config in (EnvConfig(action_mode="joint_target"), EnvConfig(action_mode="torque"), EnvConfig(learn_gains=True),
                       EnvConfig(randomisation=Randomisation(kp_scale=(0.5, 2.0)))):
            with self.assertRaises(NotImplementedError):
                locomotion_env.LocomotionEnv(config)


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestJointTarget(unittest.TestCase):
    def test_targets_are_home_plus_mirrored_half_range_clamped_to_the_limits(self):
        env = make(action_mode="joint_target")
        rng = np.random.default_rng(0)
        actions = np.concatenate([rng.uniform(-1, 1, (30, 12)), np.ones((1, 12)), -np.ones((1, 12))])  # the last two reach the limits
        got = env.joint_target_command(torch.as_tensor(actions, dtype=torch.float32, device=env.torch_device)).cpu().numpy()
        home = env.home_angles.cpu().numpy().reshape(4, 3)
        flip = np.asarray(body._MIRROR_ANGLES)
        limits = np.asarray(env.physics.reference.kinematics.limits)
        expected = np.empty((len(actions), 4, 3))
        for index, action in enumerate(actions):
            canonical = home * flip + np.asarray(JOINT_HALF_RANGE) * action.reshape(4, 3)  # a mirrored leg's home, flipped back, plus the offset
            expected[index] = np.clip(canonical, limits[:, 0], limits[:, 1]) * flip
        np.testing.assert_allclose(got.reshape(-1, 4, 3), expected, atol=1e-5)
        # the limits were really reached by the extreme actions (hip pitch and knee), and nothing leaves them
        canonical_got = got.reshape(-1, 4, 3) * flip
        self.assertTrue(np.all(canonical_got >= limits[:, 0] - 1e-5) and np.all(canonical_got <= limits[:, 1] + 1e-5))
        self.assertAlmostEqual(canonical_got[-2, 0, 1], limits[1, 1], places=5)
        self.assertAlmostEqual(canonical_got[-1, 0, 2], limits[2, 0], places=5)

    def test_the_same_action_moves_both_sides_alike(self):
        env = make(action_mode="joint_target")
        action = torch.zeros(1, 12, device=env.torch_device)
        action[0, 0] = 0.4   # front left abduction
        action[0, 3] = 0.4   # front right abduction
        targets = env.joint_target_command(action).cpu().numpy().reshape(4, 3)
        home = env.home_angles.cpu().numpy().reshape(4, 3)
        self.assertAlmostEqual(targets[0, 0] - home[0, 0], 0.4 * JOINT_HALF_RANGE[0], places=5)
        self.assertAlmostEqual(targets[1, 0] - home[1, 0], -0.4 * JOINT_HALF_RANGE[0], places=5)  # the right leg's angle is mirrored

    def test_a_zero_action_stands_and_a_world_does_not_fall(self):
        env = make(action_mode="joint_target")
        zero = stand(env)
        for _ in range(50):  # 1 s of policy control
            result = env.step(zero)
        self.assertFalse(bool(result.terminated.any()))
        self.assertTrue(bool(result.valid.all()))
        np.testing.assert_allclose(env.physics.targets.cpu().numpy(), np.tile(env.home_angles.cpu().numpy(), (2, 1)), atol=1e-6)
        self.assertLess(float(torch.rad2deg(torch.abs(result.attitude)).max()), 5.0)

    def test_the_servo_is_given_the_targets_and_no_torque_commands(self):
        env = make(action_mode="joint_target")
        stand(env)
        env.step(torch.full((2, 12), 0.5, device=env.torch_device))
        self.assertEqual(int(env.physics.torque_mode.sum()), 0)


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestGains(unittest.TestCase):
    def test_learned_gains_are_the_range_to_the_action_once_the_policy_acts(self):
        env = make(action_mode="joint_target", learn_gains=True)
        zero = torch.zeros(2, 36, device=env.torch_device)
        env.step(zero)  # still standing
        self.assertTrue(torch.all(env.physics.kp_scale == 1.0) and torch.all(env.physics.kd_scale == 1.0))
        for _ in range(env.n_stand_steps):
            env.step(zero)
        action = torch.zeros(2, 36, device=env.torch_device)
        action[:, 12:24] = 1.0     # kp at the top of its range
        action[:, 24:36] = -0.5    # kd at 4 ** -0.5 = 0.5
        action[1, 14] = -1.0       # one joint of one world at the bottom
        env.step(action)
        kp, kd = env.physics.kp_scale.cpu().numpy(), env.physics.kd_scale.cpu().numpy()
        expected_kp = np.full((2, 12), GAIN_RANGE)
        expected_kp[1, 2] = 1.0 / GAIN_RANGE
        np.testing.assert_allclose(kp, expected_kp, rtol=1e-6)
        np.testing.assert_allclose(kd, np.full((2, 12), GAIN_RANGE ** -0.5), rtol=1e-6)

    def test_episode_gains_multiply_the_learned_ones(self):
        env = make(action_mode="joint_target", learn_gains=True,
                   randomisation=replace(Randomisation.none(), kp_scale=(2.0, 2.0), kd_scale=(0.5, 0.5)))
        stand(env)
        action = torch.zeros(2, 36, device=env.torch_device)
        action[:, 12:24] = 1.0
        env.step(action)
        np.testing.assert_allclose(env.physics.kp_scale.cpu().numpy(), 2.0 * GAIN_RANGE, rtol=1e-6)
        np.testing.assert_allclose(env.physics.kd_scale.cpu().numpy(), 0.5, rtol=1e-6)

    def test_randomised_gains_are_log_uniform_in_range_and_redrawn_each_episode(self):
        env = make(n_worlds=64, randomisation=replace(Randomisation.none(), kp_scale=(0.5, 2.0), kd_scale=(0.25, 4.0)))
        first_kp, first_kd = env.episode_kp_scale.clone(), env.episode_kd_scale.clone()
        for scales, (low, high) in ((first_kp, (0.5, 2.0)), (first_kd, (0.25, 4.0))):
            self.assertTrue(bool((scales >= low).all() and (scales <= high).all()))
            self.assertGreater(float(scales.std()), 0.1)
        self.assertLess(abs(float(torch.log(first_kp).mean())), 0.35)  # log-uniform on (0.5, 2): the mean of the log is 0
        env.reset(torch.ones(64, dtype=torch.bool, device=env.torch_device))
        self.assertFalse(torch.allclose(env.episode_kp_scale, first_kp))

    def test_no_gain_draw_when_the_ranges_are_off(self):
        self.assertFalse(make().samples_gains)
        self.assertTrue(make(randomisation=replace(Randomisation.none(), kp_scale=(0.5, 2.0))).samples_gains)


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestTorqueMode(unittest.TestCase):
    def test_the_position_loop_holds_the_stand_and_the_policy_then_sends_torques(self):
        env = make(action_mode="torque")
        zero = torch.zeros(2, 12, device=env.torch_device)
        env.step(zero)
        self.assertEqual(int(env.physics.torque_mode.sum()), 0)
        for _ in range(env.n_stand_steps - 1):
            env.step(zero)
        env.step(zero)  # the first policy step
        self.assertEqual(int(env.physics.torque_mode.sum()), 2)

    def test_the_torque_is_the_action_times_the_stall_torque(self):
        env = make(action_mode="torque")
        stand(env)
        action = torch.full((2, 12), 0.1, device=env.torch_device)
        action[:, ::3] = -0.07
        env.step(action)
        env.step(action)  # latency 0.02 s = one control period: the commands have arrived and held
        stall = env.unit_stall_torque * env.torque_scales[:, None]
        np.testing.assert_allclose((env.physics.last_torque / stall).cpu().numpy(), action.cpu().numpy(), atol=1e-4)

    def test_zero_torque_collapses_and_the_measured_hold_torque_does_better(self):
        heights = {}
        for name in ("zero", "hold"):
            env = make(n_worlds=1, action_mode="torque")
            hold = env.stand_torque_fraction()
            self.assertEqual(hold.shape, (12,))
            self.assertGreater(float(hold.abs().max()), 0.05)  # the stand really carries load
            self.assertLess(float(hold.abs().max()), 1.0)
            env.reset(torch.ones(1, dtype=torch.bool, device=env.torch_device))
            stand(env)
            action = torch.zeros(1, 12, device=env.torch_device) if name == "zero" else hold[None]
            for _ in range(25):  # 0.5 s of policy control
                env.step(action)
            heights[name] = float(env.physics.origin()[0, 2])
        self.assertLess(heights["zero"], heights["hold"])


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestTraining(unittest.TestCase):
    """The PPO loop itself, a few iterations on a handful of worlds (CPU): shapes, finite losses, and what the initial policy is."""

    def run_training(self, config, **settings):
        from mojito.gpusim.train import GPUPPOSettings, train
        config = replace(config, episode_time=1.0)
        settings = GPUPPOSettings(n_worlds=4, steps_per_world=30, epochs=1, n_minibatches=2, hidden=(16, 16), **settings)
        return train(config, settings, iterations=2, seed=0, device=test_device(), log=lambda line: None)

    def test_joint_target_with_learned_gains_and_randomised_gains(self):
        config = EnvConfig(action_mode="joint_target", learn_gains=True,
                           randomisation=replace(Randomisation(), kp_scale=(0.5, 2.0), kd_scale=(0.5, 2.0)))
        policy, history = self.run_training(config, initial_std_rad=0.1, initial_gain_log_std=-2.0)
        self.assertEqual(policy.weights[-1].shape[1], 36)
        self.assertEqual(policy.action_mode, "joint_target")
        std = policy.log_std.exp().detach().cpu().numpy()
        self.assertEqual(std.shape, (36,))
        np.testing.assert_allclose(std[24:], np.exp(-2.0), rtol=0.2)  # the gain outputs started at that spread (a little learning only)
        self.assertTrue(all(np.isfinite(row["policy_loss"]) and np.isfinite(row["value_loss"]) for row in history))
        self.assertGreater(history[-1]["samples"], 0)

    def test_torque_policy_starts_by_holding_the_pose(self):
        config = EnvConfig(action_mode="torque")
        policy, history = self.run_training(config, torque_warm_start=True, initial_log_std=-3.0)
        self.assertEqual(policy.weights[-1].shape[1], 12)
        self.assertEqual(policy.action_mode, "torque")
        bias = policy.biases[-1].detach().cpu().numpy()
        self.assertGreater(float(np.abs(bias).max()), 0.05)  # moved from zero by the measured hold torque (a little learning only)
        self.assertTrue(all(np.isfinite(row["policy_loss"]) for row in history))

    def test_a_policy_with_the_wrong_number_of_outputs_is_refused(self):
        import tempfile

        from mojito.gpusim.train import GPUPPOSettings, initial_policy
        from mojito.locomotion.rollout import PolicyMismatch
        policy, _ = self.run_training(EnvConfig(action_mode="joint_target"))
        with tempfile.TemporaryDirectory() as folder:
            path = f"{folder}/policy.npz"
            policy.save(path)
            with self.assertRaises(PolicyMismatch):
                initial_policy(EnvConfig(action_mode="joint_target", learn_gains=True), GPUPPOSettings(), 0, test_device(), init=path)


if __name__ == "__main__":
    unittest.main()
