"""The PyTorch locomotion policy against the NumPy one (`policy.MLPPolicy`), and PPO's maths against independent forms.

Runs only where PyTorch is installed; the CUDA test only where a GPU is available. The short PPO run also needs mujoco.
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from mojito.locomotion.policy import MLPPolicy

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_TORCH:
    import torch

    from mojito.locomotion import ppo
    from mojito.locomotion.torch_policy import TorchMLPPolicy

HAS_CUDA = HAS_TORCH and torch.cuda.is_available()


def random_numpy_policy(seed=0):
    policy = MLPPolicy(47, 12, seed=seed)
    policy.set_parameters(np.random.default_rng(seed + 100).normal(0.0, 0.3, policy.n_parameters))
    return policy


@unittest.skipUnless(HAS_TORCH, "needs PyTorch")
class TestTorchPolicyParity(unittest.TestCase):
    def test_same_initial_weights_and_zero_action(self):
        numpy_policy, torch_policy = MLPPolicy(47, 12, seed=3), TorchMLPPolicy(47, 12, seed=3, device="cpu", dtype=torch.float64)
        np.testing.assert_array_equal(torch_policy.flat_parameters(), numpy_policy.parameters())
        self.assertTrue(np.all(torch_policy.act(np.ones(47)) == 0.0))

    def test_actions_match_numpy(self):
        numpy_policy = random_numpy_policy()
        observations = np.random.default_rng(1).normal(size=(32, 47))
        expected = np.stack([numpy_policy.act(observation) for observation in observations])
        float64 = TorchMLPPolicy.from_numpy(numpy_policy, device="cpu", dtype=torch.float64)
        np.testing.assert_allclose(float64.act(observations), expected, atol=1e-12)
        float32 = TorchMLPPolicy.from_numpy(numpy_policy, device="cpu")
        np.testing.assert_allclose(float32.act(observations), expected, atol=1e-5)
        np.testing.assert_allclose(float32.act(observations[0]), expected[0], atol=1e-5)  # one observation, as MLPPolicy.act takes

    @unittest.skipUnless(HAS_CUDA, "needs a CUDA GPU")
    def test_actions_match_numpy_on_cuda(self):
        numpy_policy = random_numpy_policy(seed=2)
        observations = np.random.default_rng(3).normal(size=(32, 47))
        expected = np.stack([numpy_policy.act(observation) for observation in observations])
        policy = TorchMLPPolicy.from_numpy(numpy_policy, device="cuda")
        self.assertEqual(policy.device.type, "cuda")
        np.testing.assert_allclose(policy.act(observations), expected, atol=1e-5)

    def test_save_loads_in_numpy_and_back(self):
        numpy_policy = random_numpy_policy(seed=4)
        policy = TorchMLPPolicy.from_numpy(numpy_policy, device="cpu", dtype=torch.float64, initial_log_std=-0.7)
        observation = np.linspace(-1, 1, 47)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "policy.npz")
            policy.save(path)
            np.testing.assert_allclose(MLPPolicy.load(path).act(observation), numpy_policy.act(observation), atol=1e-12)
            again = TorchMLPPolicy.load(path, device="cpu", dtype=torch.float64)
        np.testing.assert_allclose(again.flat_parameters(), numpy_policy.parameters())
        np.testing.assert_allclose(again.log_std.detach().numpy(), -0.7)

    def test_log_prob_matches_gaussian_density(self):
        """log pi(a | o) summed over actions against the Gaussian density written out."""
        policy = TorchMLPPolicy.from_numpy(random_numpy_policy(seed=5), device="cpu", dtype=torch.float64, initial_log_std=-1.2)
        observation = torch.as_tensor(np.random.default_rng(6).normal(size=47))
        action = torch.as_tensor(np.random.default_rng(7).uniform(-1, 1, 12))
        mean, std = policy.mean_action(observation).detach().numpy(), np.exp(-1.2)
        expected = np.sum(-0.5 * ((action.numpy() - mean) / std) ** 2 - np.log(std) - 0.5 * np.log(2 * np.pi))
        self.assertAlmostEqual(policy.distribution(observation).log_prob(action).sum().item(), expected, places=10)


@unittest.skipUnless(HAS_TORCH, "needs PyTorch")
class TestPPOMaths(unittest.TestCase):
    def test_gae_equals_direct_sum(self):
        """advantage_t = sum_l (gamma lambda)^l delta_{t+l} up to the end of the episode, written as a double loop."""
        rng = np.random.default_rng(0)
        n_steps, n_envs, gamma, gae_lambda = 40, 3, 0.97, 0.9
        rewards, values, next_values = rng.normal(size=(3, n_steps, n_envs))
        terminated = rng.random((n_steps, n_envs)) < 0.05
        done = terminated | (rng.random((n_steps, n_envs)) < 0.05)
        advantages = ppo.gae(rewards, values, next_values, terminated, done, gamma, gae_lambda)
        deltas = rewards + gamma * (1 - terminated) * next_values - values
        for env in range(n_envs):
            for start in range(n_steps):
                expected, factor = 0.0, 1.0
                for step in range(start, n_steps):
                    expected += factor * deltas[step, env]
                    if done[step, env]:
                        break
                    factor *= gamma * gae_lambda
                self.assertAlmostEqual(advantages[start, env], expected, places=10)

    def test_clipped_surrogate(self):
        """Ratio 1.5 with A > 0 is clipped to 1.2; ratio 0.5 with A < 0 is clipped to 0.8 (the pessimistic side)."""
        old = torch.zeros(2, dtype=torch.float64)
        new = torch.log(torch.tensor([1.5, 0.5], dtype=torch.float64))
        advantages = torch.tensor([2.0, -1.0], dtype=torch.float64)
        loss = ppo.clipped_surrogate_loss(new, old, advantages, 0.2)
        self.assertAlmostEqual(loss.item(), -np.mean([1.2 * 2.0, 0.8 * -1.0]))


@unittest.skipUnless(HAS_TORCH and HAS_MUJOCO, "needs PyTorch and mujoco")
class TestPPORuns(unittest.TestCase):
    def test_two_iterations_run(self):
        from mojito.locomotion.env import EnvConfig
        settings = ppo.PPOSettings(n_envs=2, steps_per_env=16, epochs=1, n_minibatches=2)
        policy, history = ppo.train(EnvConfig(episode_time=0.2), settings, iterations=2, seed=0, device="auto", log=lambda line: None)
        self.assertEqual(len(history), 2)
        self.assertGreater(history[-1]["episodes"], 0)  # 0.2 s episodes are 10 steps, so some end inside 16 steps
        self.assertTrue(np.all(np.isfinite(policy.flat_parameters())))


if __name__ == "__main__":
    unittest.main()
