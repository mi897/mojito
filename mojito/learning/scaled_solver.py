"""The leg IK network for a leg of any size: scale the leg down to the size the network was trained on, solve, and use the
angles unchanged.

Leg forward kinematics is homogeneous of degree one in the lengths: scaling every length (abduction offset, upper, lower)
by s scales every foot position by s and leaves the angles alone,

    forward(joint_angles, s lengths) = s forward(joint_angles, lengths)

so the same angles solve the scaled problem:

    joint_angles(target_position, lengths) = joint_angles(target_position / s, lengths / s)

With s = (upper_length + lower_length) / (nominal upper + nominal lower), a leg that is a uniform scale of the network's
nominal leg goes in at exactly the nominal lengths, and any other leg goes in with its proportions kept. Why: the network
was trained on the Stage 0-1 leg (lengths within ±10% of `config.nominal`), and the simulator's leg
(`placeholders.SIM_QUADRUPED`) is 1.25 times that, outside the training range. `tests/learning/test_scaled_solver.py` checks
the homogeneity against `leg.forward` and the solver against `leg.analytic_ik` on the simulator's leg.
"""
from __future__ import annotations

import numpy as np

from ..robot import leg
from .backend import load_model

DEFAULT_WEIGHTS = "weights/ik_leg.npz"


def leg_scale(lengths, nominal) -> np.ndarray:
    """s = (upper_length + lower_length) / (nominal upper + nominal lower), shape lengths.shape[:-1] + (1,).

    Works on NumPy arrays and torch tensors alike (only indexing and arithmetic)."""
    return (lengths[..., 1:2] + lengths[..., 2:3]) / float(nominal[1] + nominal[2])


class ScaledNetworkSolver:
    """A body.Robot solver (`predict(target_position, lengths)` for a canonical, left leg) from a trained leg IK network,
    for legs of any size: joint_angles = network(target_position / s, lengths / s), s from `leg_scale`.

    network   a trained IK network of either backend, for the built-in 3-joint leg"""

    def __init__(self, network):
        if not leg.is_leg(network.config):
            raise TypeError("ScaledNetworkSolver needs a network for the built-in 3-joint leg")
        self.network = network
        self.nominal = np.asarray(network.config.nominal, float)

    @classmethod
    def load(cls, path=DEFAULT_WEIGHTS, backend=None, **model_options):
        """Load the network from `path` (relative paths are from the repository root) and wrap it."""
        from ..results import repo_path
        return cls(load_model(repo_path(path), backend=backend, **model_options))

    def predict(self, target_position, lengths):
        """Joint angles (..., 3) for canonical targets (..., 3) and lengths broadcastable to (..., 3)."""
        target_position = np.asarray(target_position, float)
        lengths = np.broadcast_to(np.asarray(lengths, float), target_position.shape)
        scale = leg_scale(lengths, self.nominal)
        return self.network.predict(target_position / scale, lengths / scale)
