"""PPO on the batched environment: the masked GAE against `locomotion.ppo.gae`, and a short run."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device

if HAS_GPUSIM:
    import torch

    from mojito.gpusim import train
    from mojito.locomotion import ppo
    from mojito.locomotion.env import EnvConfig


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestGPUPPO(unittest.TestCase):
    def random_rollout(self, seed):
        """Rollouts shaped as the environment makes them: each world stands (invalid steps) after a reset, then walks (valid
        steps) until it falls or its episode ends, which is a done step, then stands again."""
        rng = np.random.default_rng(seed)
        n_steps, n_worlds, n_stand = 40, 5, 4
        rewards, values, next_values = rng.normal(size=(3, n_steps, n_worlds))
        valid = np.zeros((n_steps, n_worlds), bool)
        fell = np.zeros((n_steps, n_worlds), bool)
        ended = np.zeros((n_steps, n_worlds), bool)
        for world in range(n_worlds):
            standing = int(rng.integers(0, n_stand + 1))  # the rollout may start part way through a stand
            for step in range(n_steps):
                if standing > 0:
                    standing -= 1
                    continue
                valid[step, world] = True
                if rng.random() < 0.1:
                    (fell if rng.random() < 0.5 else ended)[step, world] = True
                    standing = n_stand
        rewards[~valid] = 0.0
        terminated, done = fell | ~valid, fell | ended | ~valid  # how train() marks a step that is not a sample
        return rewards, values, next_values, terminated, done, valid

    def test_gae_equals_numpy_gae(self):
        rewards, values, next_values, terminated, done, _ = self.random_rollout(0)
        expected = ppo.gae(rewards, values, next_values, terminated, done, 0.99, 0.95)
        got = train.gae(*(torch.as_tensor(array) for array in (rewards, values, next_values, terminated, done)), 0.99, 0.95)
        np.testing.assert_allclose(got.numpy(), expected, atol=1e-12)

    def test_steps_that_are_not_samples_do_not_reach_valid_advantages(self):
        """Changing the reward, value and next value of the invalid steps leaves every valid step's advantage unchanged."""
        rewards, values, next_values, terminated, done, valid = self.random_rollout(1)
        first = train.gae(*(torch.as_tensor(array) for array in (rewards, values, next_values, terminated, done)), 0.99, 0.95)
        rng = np.random.default_rng(2)
        for array in (rewards, values, next_values):
            array[~valid] = rng.normal(size=int((~valid).sum())) * 100
        second = train.gae(*(torch.as_tensor(array) for array in (rewards, values, next_values, terminated, done)), 0.99, 0.95)
        np.testing.assert_allclose(second.numpy()[valid], first.numpy()[valid], atol=1e-12)

    def test_two_iterations_run(self):
        settings = train.GPUPPOSettings(n_worlds=8, steps_per_world=30, epochs=1, n_minibatches=2)
        policy, history = train.train(EnvConfig(episode_time=0.2), settings, iterations=2, seed=0, device=test_device(),
                                      log=lambda line: None)
        self.assertEqual(len(history), 2)
        self.assertGreater(history[-1]["episodes"], 0)  # 25 standing + 10 walking steps per episode
        self.assertTrue(np.all(np.isfinite(policy.flat_parameters())))


if __name__ == "__main__":
    unittest.main()
