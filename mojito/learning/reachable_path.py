"""A smooth tip path that a limb can certainly reach, for showing a network follow a target.

The path is made the way the training data is: joint angles pushed through forward kinematics. So every point of it is
reachable inside the joint limits, and nothing about it favours the network.
"""
import numpy as np

from mojito.geometry import kinematics


def reachable_path(limb, link_lengths, count: int, swing: float = 0.6, cycles=(1.0, 2.0, 3.0, 5.0)):
    """Joint angles and tip positions of a closed loop through the limb's reachable workspace.

    ``limb`` is a LimbSpec (``limits`` (dof, 2), ``chain``), ``link_lengths`` (n_params,), ``count`` the number of points.
    Joint i follows

        joint_angle_i(phase) = middle_i + swing * half_range_i * sin(cycles_i * phase + offset_i),   phase in [0, 2 pi)

    with ``middle`` and ``half_range`` the centre and half width of the joint's limits, so the angles stay inside the limits
    for any ``swing`` up to 1. ``cycles`` are whole numbers (cycled over the joints), so the path closes on itself.
    Returns ``(joint_angles (count, dof), tip_positions (count, 3))``; the tip comes from forward kinematics, which
    tests/learning/test_reachable_path.py checks against an independent evaluation.
    """
    limits = np.asarray(limb.limits, dtype=float)
    middle = limits.mean(axis=1)
    half_range = (limits[:, 1] - limits[:, 0]) / 2
    phase = np.linspace(0.0, 2 * np.pi, count, endpoint=False)[:, None]
    cycle_counts = np.array([cycles[joint % len(cycles)] for joint in range(len(middle))])
    offsets = 0.7 * np.arange(len(middle))
    joint_angles = middle + swing * half_range * np.sin(cycle_counts * phase + offsets)
    tip_positions = kinematics.fk(limb.chain, joint_angles, np.broadcast_to(np.asarray(link_lengths, dtype=float), (count, len(link_lengths))))
    return joint_angles, np.asarray(tip_positions)
