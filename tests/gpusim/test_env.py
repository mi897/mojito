"""BatchedLocomotionEnv against the CPU LocomotionEnv: the scripted trot (zero action) on the nominal robot, world by world.

With a zero action the observation does not reach the physics, so the two differ only by float32 against float64 (and the
sensor noise streams, which only the observation sees). Contact makes small differences grow over an episode, so the body
path is compared step by step over the first 0.2 s of walking, loosely at every step, and the episode by its return and
mean velocity.
"""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device

if HAS_GPUSIM:
    import torch

    from mojito.gpusim.env import BatchedLocomotionEnv
    from mojito.locomotion import env as locomotion_env

COMMANDS = [(0.05, 0.0, 0.0), (0.15, 0.02, 0.2), (0.25, -0.03, -0.3), (0.1, 0.0, 0.0)]


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestBatchedEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = locomotion_env.EnvConfig(randomisation=locomotion_env.Randomisation.none())
        cls.n_steps = int(round(config.episode_time / locomotion_env.CONTROL_PERIOD))
        device = test_device()
        env = BatchedLocomotionEnv(len(COMMANDS), config, seed=0, device=device)
        env.commands = torch.tensor(COMMANDS, dtype=torch.float32, device=device)
        cls.gpu_env = env
        zero = torch.zeros(len(COMMANDS), locomotion_env.N_ACTIONS, device=device)
        rows = []
        for _ in range(env.n_stand_steps + cls.n_steps):
            result = env.step(zero)
            rows.append({"valid": result.valid.cpu().numpy(), "reward": result.rewards.cpu().numpy(),
                         "velocity": result.velocity_body.cpu().numpy(), "done": (result.terminated | result.truncated).cpu().numpy(),
                         "observation": result.final_observations.cpu().numpy()})
        cls.gpu_rows = rows
        cls.cpu_runs = []
        for command in COMMANDS:
            cpu_env = locomotion_env.LocomotionEnv(config)
            first_observation = cpu_env.reset(0, command=command, randomise=False)
            velocities, rewards, observations, done = [], [], [first_observation], False
            while not done:
                observation, reward, done, info = cpu_env.step(np.zeros(locomotion_env.N_ACTIONS))
                velocities.append(info["velocity_body"])
                rewards.append(reward)
                observations.append(observation)
            cls.cpu_runs.append({"velocity": np.array(velocities), "reward": np.array(rewards), "observation": np.array(observations),
                                 "fell": info["fell"]})

    def policy_rows(self):
        return [row for row in self.gpu_rows if row["valid"].all()]

    def test_stand_steps_are_not_samples_and_episode_ends_on_time(self):
        valid = np.array([row["valid"] for row in self.gpu_rows])
        self.assertFalse(valid[:self.gpu_env.n_stand_steps].any())
        self.assertTrue(valid[self.gpu_env.n_stand_steps:].all())
        self.assertTrue(self.gpu_rows[-1]["done"].all())
        self.assertFalse(np.array([row["done"] for row in self.gpu_rows[:-1]]).any())
        self.assertEqual(len(self.policy_rows()), self.n_steps)
        np.testing.assert_array_equal(np.array([row["reward"] for row in self.gpu_rows[:self.gpu_env.n_stand_steps]]), 0.0)

    def test_body_velocity_follows_cpu(self):
        """Measured on an RTX 5070: about 1e-6 m/s apart for most of the episode; a contact event sometimes splits the two by
        up to 8 mm/s for a few tenths of a second before they come back together. Limits: 1e-4 over the first 0.2 s, 0.02 m/s
        at any step."""
        rows = self.policy_rows()
        for world, run in enumerate(self.cpu_runs):
            gpu = np.array([row["velocity"][world] for row in rows])
            np.testing.assert_allclose(gpu[:10], run["velocity"][:10], atol=1e-4, err_msg=f"world {world}")
            self.assertLess(np.abs(gpu - run["velocity"]).max(), 0.02, msg=f"world {world}")

    def test_episode_return_and_mean_velocity_match_cpu(self):
        """Measured: returns within 0.1% (worst 257.52 against 257.27)."""
        rows = self.policy_rows()
        for world, run in enumerate(self.cpu_runs):
            self.assertFalse(run["fell"])
            gpu_return = sum(row["reward"][world] for row in rows)
            self.assertAlmostEqual(gpu_return / run["reward"].sum(), 1.0, delta=0.005, msg=f"world {world}")
            gpu_velocity = np.mean([row["velocity"][world] for row in rows], axis=0)
            np.testing.assert_allclose(gpu_velocity[:2], run["velocity"].mean(axis=0)[:2], atol=1e-3, err_msg=f"world {world}")

    def test_observation_layout_matches_cpu(self):
        """Deterministic parts of the observation (previous action, gait clock, command) equal; the noisy sensor parts are
        close (joint angles within the sensor noise and a few counts)."""
        rows = self.policy_rows()
        for world, run in enumerate(self.cpu_runs):
            for step in (0, 10, 100):
                gpu = rows[step]["observation"][world]
                cpu = run["observation"][step + 1]
                np.testing.assert_allclose(gpu[36:], cpu[36:], atol=1e-5)   # previous action, clock, command
                np.testing.assert_allclose(gpu[:12], cpu[:12], atol=0.01)   # joint angles relative to standing, rad


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestBatchedAttitudeReward(unittest.TestCase):
    def test_reward_with_a_set_point_matches_cpu(self):
        """The two attitude terms, on the scripted trot with a set point it does not meet: first 0.2 s of walking."""
        config = locomotion_env.EnvConfig(episode_time=0.2, randomisation=locomotion_env.Randomisation.none(),
                                          reward=locomotion_env.RewardWeights(attitude=1.0))
        device = test_device()
        env = BatchedLocomotionEnv(1, config, seed=0, device=device)
        env.commands = torch.tensor([COMMANDS[1]], dtype=torch.float32, device=device)
        env.attitude_commands = torch.tensor([[0.04, -0.07]], dtype=torch.float32, device=device)
        rows = [env.step(torch.zeros(1, locomotion_env.N_ACTIONS, device=device)) for _ in range(env.n_stand_steps + 10)]
        cpu = locomotion_env.LocomotionEnv(config)
        cpu.reset(0, command=COMMANDS[1], attitude=(0.04, -0.07), randomise=False)
        for row in rows[env.n_stand_steps:]:
            observation, reward, _, info = cpu.step(np.zeros(locomotion_env.N_ACTIONS))
            self.assertAlmostEqual(float(row.rewards[0]), reward, delta=2e-3)
            np.testing.assert_allclose(row.attitude[0].cpu().numpy(), [info["roll_rad"], info["pitch_rad"]], atol=1e-3)
            np.testing.assert_allclose(row.final_observations[0, -2:].cpu().numpy(), observation[-2:], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
