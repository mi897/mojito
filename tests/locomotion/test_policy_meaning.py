"""A policy file records what its actions mean (action mode and IK), and an environment that reads them differently refuses."""
import os
import tempfile
import unittest

import numpy as np

try:
    import mujoco  # noqa: F401
except ImportError:  # pragma: no cover
    mujoco = None

from mojito.locomotion.policy import MLPPolicy

if mujoco is not None:
    from mojito.locomotion.env import N_ACTIONS, N_OBSERVATIONS, EnvConfig, LocomotionEnv
    from mojito.locomotion.rollout import PolicyMismatch, config_for, rollout


class TestPolicyFile(unittest.TestCase):
    def test_meaning_is_saved_and_loaded(self):
        policy = MLPPolicy(4, 2, action_mode="absolute", ik="network")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "policy.npz")
            policy.save(path)
            loaded = MLPPolicy.load(path)
        self.assertEqual((loaded.action_mode, loaded.ik), ("absolute", "network"))

    def test_older_files_are_residual_with_the_closed_form(self):
        policy = MLPPolicy(4, 2)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "policy.npz")
            np.savez(path, **{f"W{i}": weight for i, weight in enumerate(policy.weights)},
                     **{f"b{i}": bias for i, bias in enumerate(policy.biases)})
            loaded = MLPPolicy.load(path)
        self.assertEqual((loaded.action_mode, loaded.ik), ("residual", "analytic"))


@unittest.skipIf(mujoco is None, "needs mujoco")
class TestMismatch(unittest.TestCase):
    def test_wrong_environment_is_refused(self):
        absolute = MLPPolicy(N_OBSERVATIONS, N_ACTIONS, action_mode="absolute")
        env = LocomotionEnv(EnvConfig(episode_time=0.1))
        with self.assertRaises(PolicyMismatch):
            rollout(env, absolute, 0)
        with self.assertRaises(PolicyMismatch):
            rollout(LocomotionEnv(config_for(absolute, env.config)), None, 0)  # the scripted trot is a residual
        result = rollout(LocomotionEnv(config_for(absolute, env.config)), absolute, 0)
        self.assertEqual(result["unreachable_share"], 0.0)  # a zero absolute action stands


if __name__ == "__main__":
    unittest.main()
