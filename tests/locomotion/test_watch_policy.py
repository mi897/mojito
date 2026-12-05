"""scripts/locomotion/watch_policy.py: the dropdown lists the scripted trot and every saved policy, and each policy runs on
the current environment (the viewer and control window themselves need a display and are not tested)."""
import glob
import importlib.util
import os
import unittest

import numpy as np

HERE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(HERE_ROOT, "scripts", "locomotion", "watch_policy.py")
HAS_DEPENDENCIES = all(importlib.util.find_spec(name) is not None for name in ("mujoco", "tkinter"))


def load_script():
    spec = importlib.util.spec_from_file_location("watch_policy", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(HAS_DEPENDENCIES, "needs mujoco and tkinter")
class TestWatchPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = load_script()
        cls.controllers = cls.script.controller_names()

    def test_lists_the_scripted_trot_and_every_policy(self):
        weights = sorted(glob.glob(os.path.join(HERE_ROOT, "weights", "locomotion_policy*.npz"))
                         + glob.glob(os.path.join(HERE_ROOT, "weights", "foot_policy", "*", "locomotion_policy*.npz")))
        self.assertEqual(next(iter(self.controllers)), self.script.SCRIPTED)
        self.assertIsNone(self.controllers[self.script.SCRIPTED])
        listed = sorted(os.path.abspath(path) for path in self.controllers.values() if path is not None)
        self.assertEqual(listed, [os.path.abspath(path) for path in weights])
        self.assertEqual(len(set(self.controllers)), len(self.controllers), "labels must be distinct")

    def test_every_policy_acts_on_the_current_environment(self):
        from mojito.locomotion.env import N_ACTIONS, LocomotionEnv
        from mojito.locomotion.policy import MLPPolicy
        from mojito.locomotion.rollout import config_for
        for label, path in self.controllers.items():
            if path is None:
                continue
            with self.subTest(label=label):
                policy = MLPPolicy.load(path)
                env = LocomotionEnv(config_for(policy))  # the policy's own action mode and IK, as the viewer builds it
                observation, _, _, _ = env.step(policy.act(env.reset(seed=0, randomise=False)))
                action = policy.act(observation)
                self.assertEqual(np.shape(action), (N_ACTIONS,))
                self.assertTrue(np.all(np.isfinite(action)))


if __name__ == "__main__":
    unittest.main()
