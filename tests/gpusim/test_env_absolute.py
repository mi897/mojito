"""BatchedLocomotionEnv in the absolute action mode against the CPU LocomotionEnv, with both IK choices: the same foot
motion (a stepping pattern written as actions), nominal robot."""
import unittest

import numpy as np

from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON, test_device

if HAS_GPUSIM:
    import torch

    from mojito.gpusim.env import BatchedLocomotionEnv
    from mojito.locomotion import env as locomotion_env


def stepping_action(step):
    """(12,) absolute action: diagonal pairs lift in turn by 0.4 of the z range, 0.5 s per cycle."""
    action = np.zeros((4, 3))
    lift = np.sin(2 * np.pi * step * 0.02 / 0.5)
    action[[0, 3], 2] = 0.4 * max(lift, 0.0)
    action[[1, 2], 2] = 0.4 * max(-lift, 0.0)
    return action.ravel()


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestBatchedAbsoluteEnv(unittest.TestCase):
    def run_both(self, ik, n_steps=25):
        config = locomotion_env.EnvConfig(episode_time=1.0, action_mode="absolute", ik=ik,
                                          randomisation=locomotion_env.Randomisation.none())
        device = test_device()
        batched = BatchedLocomotionEnv(1, config, seed=0, device=device)
        batched.commands = torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float32, device=device)
        for _ in range(batched.n_stand_steps):
            batched.step(torch.zeros(1, 12, device=device))
        single = locomotion_env.LocomotionEnv(config)
        single.reset(0, command=[0.1, 0.0, 0.0], randomise=False)
        for step in range(n_steps):
            action = stepping_action(step)
            result = batched.step(torch.as_tensor(action, dtype=torch.float32, device=device)[None])
            _, reward, _, info = single.step(action)
            np.testing.assert_allclose(result.velocity_body[0].cpu().numpy(), info["velocity_body"], atol=2e-3, err_msg=f"{ik} {step}")
            self.assertAlmostEqual(float(result.rewards[0]), reward, delta=0.02, msg=f"{ik} {step}")

    def test_closed_form_ik_follows_cpu(self):
        self.run_both("analytic")

    def test_network_ik_follows_cpu(self):
        self.run_both("network")

    def test_joint_targets_match_cpu_over_the_whole_box(self):
        rng = np.random.default_rng(0)
        actions = rng.uniform(-1.0, 1.0, (64, 12))
        device = test_device()
        for ik, tolerance in (("analytic", 1e-4), ("network", 1e-4)):
            config = locomotion_env.EnvConfig(action_mode="absolute", ik=ik, randomisation=locomotion_env.Randomisation.none())
            batched = BatchedLocomotionEnv(len(actions), config, device=device)
            single = locomotion_env.LocomotionEnv(config)
            single.reset(0, randomise=False)
            tensor = torch.as_tensor(actions, dtype=torch.float32, device=device)
            got = batched.joint_targets(batched.foot_command(tensor, torch.zeros(len(actions), device=device))).cpu().numpy()
            expected = np.array([single.joint_targets(single.foot_command(action)) for action in actions])
            np.testing.assert_allclose(got, expected, atol=tolerance, err_msg=ik)


if __name__ == "__main__":
    unittest.main()
