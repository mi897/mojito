"""The absolute action mode of LocomotionEnv (the policy places the feet, no scripted trot) and its two IK choices."""
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
except ImportError:  # pragma: no cover
    mujoco = None

if mujoco is not None:
    from mojito.locomotion import env as locomotion_env
    from mojito.locomotion.policy import MLPPolicy
    from mojito.results import repo_path


def make_env(**options):
    options = {"episode_time": 6.0, "randomisation": locomotion_env.Randomisation.none(), **options}
    return locomotion_env.LocomotionEnv(locomotion_env.EnvConfig(**options))


@unittest.skipIf(mujoco is None, "needs mujoco")
class TestAbsoluteActions(unittest.TestCase):
    def test_default_is_the_residual_mode(self):
        config = locomotion_env.EnvConfig()
        self.assertEqual((config.action_mode, config.ik), ("residual", "analytic"))

    def test_unknown_choices_are_rejected(self):
        for options in (dict(action_mode="joint"), dict(ik="numeric")):
            with self.assertRaises(ValueError):
                locomotion_env.EnvConfig(**options)

    def test_zero_action_holds_the_stand(self):
        """The body stays put and the feet do not move in the world, with either IK."""
        for ik in locomotion_env.IK_CHOICES:
            env = make_env(action_mode="absolute", ik=ik, episode_time=1.0)
            env.reset(0, command=[0.2, 0.0, 0.0], randomise=False)
            start_origin, start_feet = env.physics.origin().copy(), env.physics.feet_world().copy()
            done = False
            while not done:
                _, _, done, info = env.step(np.zeros(12))
                np.testing.assert_allclose(info["feet_target"], env.home)
            self.assertFalse(info["fell"])
            np.testing.assert_allclose(env.physics.origin(), start_origin, atol=0.003, err_msg=ik)
            np.testing.assert_allclose(env.physics.feet_world(), start_feet, atol=0.003, err_msg=ik)

    def test_expert_foot_targets_as_absolute_actions_reproduce_the_expert(self):
        """The expert (residual) drives one environment; its foot targets, written as absolute actions, drive another. With
        the closed-form IK the two robots move the same."""
        expert = MLPPolicy.load(repo_path("weights", "locomotion_policy_ppo_gpu_margin_seed0.npz"))
        residual, absolute = make_env(episode_time=2.0), make_env(episode_time=2.0, action_mode="absolute")
        observation = residual.reset(0, command=[0.2, 0.02, 0.2], randomise=False)
        absolute.reset(0, command=[0.2, 0.02, 0.2], randomise=False)
        done = False
        while not done:
            action = np.clip(expert.act(observation), -1.0, 1.0)
            feet = residual.foot_command(action)
            absolute_action = (feet - absolute.home) / np.asarray(locomotion_env.FOOT_HALF_RANGE)
            self.assertLessEqual(np.abs(absolute_action).max(), 1.0)  # the range holds the expert's motion
            observation, _, done, info = residual.step(action)
            _, _, _, absolute_info = absolute.step(absolute_action.ravel())
            np.testing.assert_allclose(absolute_info["feet_target"], info["feet_target"], atol=1e-12)
            np.testing.assert_allclose(absolute.physics.data.qpos, residual.physics.data.qpos, atol=1e-8)
        self.assertFalse(info["fell"])

    def test_every_target_gives_joint_targets_inside_the_limits(self):
        rng = np.random.default_rng(0)
        for ik in locomotion_env.IK_CHOICES:
            env = make_env(action_mode="absolute", ik=ik, episode_time=0.1)
            env.reset(0, randomise=False)
            for _ in range(200):
                feet = env.foot_command(rng.uniform(-1.0, 1.0, 12))
                self.assertTrue((env.kinematics.limit_margin(env.joint_targets(feet).reshape(4, 3)) >= -1e-9).all(), ik)
            _, _, _, info = env.step(np.ones(12))
            self.assertGreater(info["unreachable_share"], 0.0)  # the corner of the box is out of reach, and is reported

    def test_network_ik_puts_the_feet_where_the_closed_form_does(self):
        env = make_env(action_mode="absolute", ik="network", episode_time=0.1)
        env.reset(0, randomise=False)
        rng = np.random.default_rng(1)
        errors = []
        for _ in range(200):
            feet = env.foot_command(rng.uniform(-0.3, 0.3, 12))
            reached = env.kinematics.feet(env.joint_targets(feet).reshape(4, 3))
            errors.extend(np.linalg.norm(reached - feet, axis=-1)[env.kinematics.reachable(feet)])
        self.assertLess(np.percentile(errors, 95), 0.0025)  # m, the Stage 0 bar x 1.25


if __name__ == "__main__":
    unittest.main()
