"""Joint positions of a limb for drawing it: the built-in leg and URDF limbs through one call."""
import numpy as np

from mojito.robot import leg


def joint_positions(limb, joint_angles, link_lengths):
    """Positions of the limb's joints and tip, shape (..., points, 3), for ``joint_angles`` (..., dof).

    ``limb`` is the built-in leg (``leg.LegConfig``: shoulder, hip, knee, foot) or a URDF limb (``spec.LimbSpec``: every joint
    frame and the tip). Both are pure forward kinematics.
    """
    joint_angles = np.asarray(joint_angles, dtype=float)
    lengths = np.broadcast_to(np.asarray(link_lengths, dtype=float), joint_angles.shape[:-1] + (len(link_lengths),))
    if isinstance(limb, leg.LegConfig):
        return leg.joint_positions(joint_angles, lengths)
    return np.asarray(limb.points(joint_angles, lengths))
