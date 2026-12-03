"""Imitation of the residual expert (`mojito/gpusim/imitation.py`): the expert's view of an absolute-mode environment is the
one a residual environment would give it, so its labels are what it would do; and the fit reduces the error."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device

if HAS_GPUSIM:
    import torch

    from mojito.gpusim import imitation
    from mojito.gpusim.env import BatchedLocomotionEnv
    from mojito.locomotion import env as locomotion_env
    from mojito.locomotion.torch_policy import TorchMLPPolicy
    from mojito.results import repo_path

EXPERT = ("weights", "locomotion_policy_ppo_gpu_margin_seed0.npz")


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestImitation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = test_device()
        cls.expert = TorchMLPPolicy.load(repo_path(*EXPERT), device=cls.device)
        cls.options = dict(episode_time=1.0, randomisation=locomotion_env.Randomisation.none())

    def make_env(self, n_worlds=4, **options):
        return BatchedLocomotionEnv(n_worlds, locomotion_env.EnvConfig(**self.options, **options), seed=3, device=self.device)

    def test_expert_view_and_labels_match_a_residual_environment(self):
        """Two environments with the same seed: the expert drives one with residual actions, and the absolute one with its
        labels. The expert's view of the second is the observation of the first."""
        residual, absolute = self.make_env(), self.make_env(action_mode="absolute")
        labeller = imitation.ExpertLabeller(absolute, self.expert)
        for step in range(residual.n_stand_steps + 30):
            observation = residual.observation()
            np.testing.assert_allclose(labeller.expert_observation().cpu().numpy(), observation.cpu().numpy(), atol=2e-2,
                                       err_msg=f"step {step}")
            label, feet = labeller.label()
            with torch.no_grad():
                action = torch.clamp(self.expert.mean_action(observation), -1.0, 1.0)
            np.testing.assert_allclose((absolute.home + absolute.foot_half_range * label.reshape(-1, 4, 3)).cpu().numpy(),
                                       feet.cpu().numpy(), atol=1e-6)  # the expert's motion is inside the action range
            first = residual.step(action)
            second = absolute.step(label)
            labeller.advance(second)
            np.testing.assert_allclose(second.velocity_body.cpu().numpy(), first.velocity_body.cpu().numpy(), atol=5e-3)

    def test_collect_keeps_policy_steps_only_and_fit_reduces_the_error(self):
        env = self.make_env(8, action_mode="absolute")
        labeller = imitation.ExpertLabeller(env, self.expert)
        observations, labels = imitation.collect(env, labeller, env.n_stand_steps + 20)
        self.assertEqual(observations.shape, (8 * 20, locomotion_env.N_OBSERVATIONS))
        self.assertEqual(labels.shape, (8 * 20, locomotion_env.N_ACTIONS))
        student = TorchMLPPolicy(locomotion_env.N_OBSERVATIONS, locomotion_env.N_ACTIONS, device=self.device, action_mode="absolute")
        before = float(imitation.foot_errors_mm(env, student, observations, labels).mean())
        generator = torch.Generator(device=self.device).manual_seed(0)
        imitation.fit(student, observations, labels, epochs=60, batch_size=32, learning_rate=3e-3, generator=generator)
        self.assertLess(float(imitation.foot_errors_mm(env, student, observations, labels).mean()), 0.3 * before)

    def test_progress_is_reported_from_every_part(self):
        env = self.make_env(4, action_mode="absolute")
        labeller = imitation.ExpertLabeller(env, self.expert)
        seen = []

        def on_progress(done, total, metrics):
            values = {key: value() if callable(value) else value for key, value in metrics.items()}
            seen.append((done, total, {key: float(value) for key, value in values.items() if value is not None}))

        observations, labels = imitation.collect(env, labeller, env.n_stand_steps + 3, on_progress=on_progress)
        self.assertEqual([done for done, _, _ in seen], list(range(1, env.n_stand_steps + 4)))
        self.assertIn("step_tracking_error_m_s", seen[-1][2])
        seen.clear()
        student = TorchMLPPolicy(locomotion_env.N_OBSERVATIONS, locomotion_env.N_ACTIONS, device=self.device, action_mode="absolute")
        generator = torch.Generator(device=self.device).manual_seed(0)
        imitation.fit(student, observations, labels, 2, 4, 1e-3, generator, on_progress=on_progress)
        self.assertEqual(seen[-1][:2], (6, 6))
        self.assertIn("imitation_loss", seen[-1][2])

    def test_needs_an_absolute_environment(self):
        with self.assertRaises(ValueError):
            imitation.ExpertLabeller(self.make_env(1), self.expert)


if __name__ == "__main__":
    unittest.main()
