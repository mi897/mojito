"""The attitude set point: what it adds to the observation and the reward, and that older policy files act as before."""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from mojito.locomotion.policy import ATTITUDE_INPUTS, INPUTS_WITHOUT_ATTITUDE, MLPPolicy

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None


class OlderPolicyFilesTest(unittest.TestCase):
    def test_a_file_without_the_set_point_inputs_acts_as_before(self):
        old = MLPPolicy(INPUTS_WITHOUT_ATTITUDE, 12, hidden=(8,), seed=2, action_mode="absolute", ik="network")
        old.set_parameters(np.random.default_rng(0).normal(0.0, 0.3, old.n_parameters))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "old.npz")
            old.save(path)
            new = MLPPolicy.load(path)
        self.assertEqual((new.action_mode, new.ik), ("absolute", "network"))
        self.assertEqual(new.weights[0].shape[0], INPUTS_WITHOUT_ATTITUDE + ATTITUDE_INPUTS)
        rng = np.random.default_rng(1)
        for _ in range(20):
            observation = rng.normal(size=INPUTS_WITHOUT_ATTITUDE)
            np.testing.assert_allclose(new.act(np.concatenate([observation, rng.normal(size=ATTITUDE_INPUTS)])),
                                       old.act(observation), rtol=0, atol=1e-14)


@unittest.skipUnless(HAS_MUJOCO, "needs mujoco")
class SetPointTest(unittest.TestCase):
    def setUp(self):
        from mojito.locomotion import env as locomotion_env
        self.module = locomotion_env
        self.assertEqual(locomotion_env.N_OBSERVATIONS, INPUTS_WITHOUT_ATTITUDE + ATTITUDE_INPUTS)
        self.config = locomotion_env.EnvConfig(episode_time=0.2, randomisation=locomotion_env.Randomisation.none(),
                                               reward=locomotion_env.RewardWeights(attitude=1.0))

    def tilted(self, env, roll, pitch, yaw):
        """Put the body at Rz(yaw) Ry(pitch) Rx(roll), built from three quaternions by MuJoCo."""
        import mujoco
        quaternion = np.array([1.0, 0.0, 0.0, 0.0])
        for angle, axis in ((yaw, (0, 0, 1)), (pitch, (0, 1, 0)), (roll, (1, 0, 0))):
            step = np.zeros(4)
            mujoco.mju_axisAngle2Quat(step, np.array(axis, float), angle)
            product = np.zeros(4)
            mujoco.mju_mulQuat(product, quaternion, step)
            quaternion = product
        env.physics.data.qpos[3:7] = quaternion
        mujoco.mj_forward(env.physics.model, env.physics.data)

    def test_positive_pitch_is_nose_down_and_both_terms_use_the_set_point(self):
        env = self.module.LocomotionEnv(self.config)
        env.reset(0, attitude=(0.05, -0.08), randomise=False)
        np.testing.assert_allclose(env.observation()[-2:], self.module.ATTITUDE_SCALE * np.array([0.05, -0.08]))
        self.tilted(env, 0.0, 0.1, 0.7)
        self.assertLess(env.physics.body_rotation()[2, 0], 0.0)  # the body's forward axis points down
        self.tilted(env, 0.05, -0.08, 0.7)  # at the set point, at some heading
        _, terms = env.reward_terms(np.zeros(12), np.zeros(12))
        self.assertAlmostEqual(terms["upright"], 0.0, places=12)
        self.assertAlmostEqual(terms["attitude"], 1.0, places=12)
        self.tilted(env, 0.05, 0.02, -1.0)  # 0.1 rad of pitch away: one width
        _, terms = env.reward_terms(np.zeros(12), np.zeros(12))
        self.assertAlmostEqual(terms["attitude"], np.exp(-1.0), places=9)
        self.assertLess(terms["upright"], 0.0)

    def test_level_set_point_leaves_upright_as_it_was_and_the_term_is_off_by_default(self):
        env = self.module.LocomotionEnv(self.module.EnvConfig(episode_time=0.2))
        env.reset(0)
        np.testing.assert_array_equal(env.attitude_command, 0.0)
        self.tilted(env, 0.2, 0.15, 0.4)
        _, terms = env.reward_terms(np.zeros(12), np.zeros(12))
        self.assertAlmostEqual(terms["upright"], -env.config.reward.upright * (1.0 - env.physics.body_rotation()[2, 2]), places=12)
        self.assertEqual(terms["attitude"], 0.0)

    def test_set_points_are_drawn_without_moving_the_other_draws(self):
        level = self.module.LocomotionEnv(self.module.EnvConfig(episode_time=0.2))
        ranged = self.module.LocomotionEnv(self.module.EnvConfig(episode_time=0.2, attitude_command_range=((-0.1, 0.1), (-0.1, 0.1))))
        first, second = level.reset(3), ranged.reset(3)
        np.testing.assert_array_equal(level.command, ranged.command)
        self.assertEqual(level.domain, ranged.domain)
        np.testing.assert_array_equal(first[:-2], second[:-2])
        self.assertTrue(np.all(np.abs(ranged.attitude_command) <= 0.1) and np.any(ranged.attitude_command != 0.0))

    def test_rollout_reports_pitch_against_the_set_point(self):
        from mojito.locomotion.rollout import rollout
        env = self.module.LocomotionEnv(self.config)
        result = rollout(env, None, 0, attitude=(0.0, 0.5))  # far from anything the scripted trot does
        self.assertAlmostEqual(result["pitch_error_deg"], np.degrees(0.5) - result["mean_pitch_deg"], places=9)


if __name__ == "__main__":
    unittest.main()
