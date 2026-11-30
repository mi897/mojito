import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
except ImportError:  # pragma: no cover
    mujoco = None

if mujoco is not None:
    from mojito.locomotion import env as locomotion_env
    from mojito.locomotion.rollout import rollout


@unittest.skipIf(mujoco is None, "needs mujoco")
class TestEnv(unittest.TestCase):
    def setUp(self):
        self.env = locomotion_env.LocomotionEnv(locomotion_env.EnvConfig(episode_time=1.0, randomisation=locomotion_env.Randomisation.none()))

    def test_observation_size(self):
        self.assertEqual(self.env.reset(0).shape, (locomotion_env.N_OBSERVATIONS,))

    def test_zero_action_is_the_scripted_foot_target(self):
        """With action 0 the commanded feet are the scripted trot's: the joint targets follow `scripted_feet` through the IK."""
        self.env.reset(0, command=[0.1, 0.0, 0.0])
        feet = self.env.scripted_feet(0.5)
        direct = locomotion_env.commanded_feet(self.env.config.gait, self.env.home, [0.5], 0.0, locomotion_env.RAMP_TIME, (0.1, 0.0), 0.0)[0][0]
        np.testing.assert_allclose(feet, direct)
        np.testing.assert_allclose(self.env.scripted_feet(0.0), self.env.home)  # blend is zero at policy time 0

    def test_deterministic_given_seed(self):
        first = rollout(self.env, None, 3)
        second = rollout(self.env, None, 3)
        self.assertEqual(first["return"], second["return"])

    def test_scripted_trot_walks_forward_without_falling(self):
        result = rollout(self.env, None, 0, command=[0.15, 0.0, 0.0])
        self.assertFalse(result["fell"])
        self.assertGreater(result["mean_velocity_m_s"][0], 0.0)

    def test_observation_has_no_ground_truth_velocity(self):
        """Changing the true body velocity must not change the observation (only sensors do)."""
        self.env.reset(0)
        before = self.env.observation().copy()
        self.env._velocity_world = np.array([5.0, 5.0, 5.0])
        np.testing.assert_array_equal(before, self.env.observation())

    def test_randomisation_changes_the_robot(self):
        env = locomotion_env.LocomotionEnv(locomotion_env.EnvConfig(episode_time=0.2))
        env.reset(1)
        first = dict(env.domain)
        env.reset(2)
        self.assertNotEqual(first, env.domain)
        self.assertAlmostEqual(env.physics.total_mass, locomotion_env.SIM_QUADRUPED.total_mass * env.domain["mass_scale"], places=6)

    def test_torque_margin_term(self):
        """-w max(0, peak - threshold)^2, with peak over every physics step of the period, at least the last step's."""
        env = locomotion_env.LocomotionEnv(locomotion_env.EnvConfig(episode_time=0.2, randomisation=locomotion_env.Randomisation.none(),
                                                reward=locomotion_env.RewardWeights(torque_margin=10.0, torque_margin_threshold=0.1)))
        env.reset(0, command=[0.2, 0.0, 0.0], randomise=False)
        for _ in range(5):
            _, _, _, info = env.step(np.ones(locomotion_env.N_ACTIONS))
            peak = info["peak_torque_fraction"]
            self.assertGreaterEqual(peak, np.abs(env.last_torques).max() / env.servo.params.stall_torque - 1e-12)
            self.assertAlmostEqual(info["terms"]["torque_margin"], -10.0 * max(0.0, peak - 0.1) ** 2)
        self.assertLess(info["terms"]["torque_margin"], 0.0)  # a 0.1 threshold is crossed by a full-scale action

    def test_friction_draw_reaches_the_foot_contacts(self):
        """A draw below the pads' own 1.0 must still set the contact friction (MuJoCo takes the larger of the two geoms)."""
        env = locomotion_env.LocomotionEnv(locomotion_env.EnvConfig(episode_time=0.2, randomisation=locomotion_env.Randomisation(friction=(0.7, 0.7))))
        env.reset(0)
        data = env.physics.data
        self.assertGreater(data.ncon, 0)
        for contact_index in range(data.ncon):
            self.assertAlmostEqual(data.contact[contact_index].friction[0], 0.7)


if __name__ == "__main__":
    unittest.main()
