"""The experiment definitions and the evaluation conditions of scripts/gpusim/{train,evaluate}_joint_policy_gpu.py (no physics run)."""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from mojito.locomotion.env import EnvConfig, RewardWeights
from mojito.locomotion.policy import MLPPolicy
from mojito.results import repo_path
from tests.gpusim.common import HAS_GPUSIM, SKIP_REASON


def load(script):
    spec = importlib.util.spec_from_file_location(script, repo_path("scripts", "gpusim", f"{script}.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAS_GPUSIM, SKIP_REASON)
class TestJointScripts(unittest.TestCase):
    def test_experiments_map_to_the_documented_configurations(self):
        train = load("train_joint_policy_gpu")
        reward = RewardWeights()
        fixed = train.environment_config("joint_pd_fixed", (0.5, 2.0), reward)
        randomised = train.environment_config("joint_pd_randomised", (0.5, 2.0), reward)
        learned = train.environment_config("joint_pd_learned", (0.25, 4.0), reward, forward_speed=(0.05, 0.1))
        torque = train.environment_config("torque", (0.5, 2.0), reward)
        self.assertEqual((fixed.action_mode, fixed.learn_gains, fixed.randomisation.kp_scale), ("joint_target", False, (1.0, 1.0)))
        self.assertEqual((randomised.randomisation.kp_scale, randomised.randomisation.kd_scale), ((0.5, 2.0), (0.5, 2.0)))
        self.assertEqual((learned.learn_gains, learned.n_actions, learned.randomisation.kp_scale), (True, 36, (0.25, 4.0)))
        self.assertEqual(learned.command_range[0], (0.05, 0.1))
        self.assertEqual(learned.command_range[1:], EnvConfig.command_range[1:])
        self.assertEqual((torque.action_mode, torque.n_actions), ("torque", 12))
        self.assertEqual(set(train.EXPERIMENTS), {"joint_pd_fixed", "joint_pd_randomised", "joint_pd_learned", "torque"})

    def test_evaluation_conditions_and_refusal_of_a_foot_position_policy(self):
        evaluate = load("evaluate_joint_policy_gpu")
        conditions = evaluate.conditions((0.5, 2.0))
        self.assertEqual(conditions["nominal"].kp_scale, (1.0, 1.0))
        self.assertEqual(conditions["randomised"].kd_scale, (0.5, 2.0))
        policy = MLPPolicy(42 + 3 + 2 - 0, 12, hidden=(8,), action_mode="absolute")
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "foot.npz")
            policy.save(path)
            with self.assertRaises(SystemExit):
                evaluate.policy_runner(path, "cpu")
            joint = MLPPolicy(np.shape(policy.weights[0])[0], 36, hidden=(8,), action_mode="joint_target")
            joint.save(path)
            config, _ = evaluate.policy_runner(path, "cpu")
            self.assertEqual((config.action_mode, config.learn_gains), ("joint_target", True))


if __name__ == "__main__":
    unittest.main()
