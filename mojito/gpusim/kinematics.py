"""Closed-form leg IK and the scripted trot in PyTorch, batched over worlds: ports of `robot/leg.py` (`analytic_ik`),
`robot/body.py` (`Robot.solve`, mirroring) and `sim/gait_replay.py` (`commanded_feet` with `robot/gaits.py`'s
`foot_targets`). The equations are the ones written out there; `tests/gpusim/test_kinematics.py` checks each port against
the NumPy original. Every command here is per world: velocity (n_worlds, 2), yaw rate (n_worlds,), time (n_worlds,).

Only gaits without body sway are ported (the trot): `gaits.body_sway` is zero for them, and `commanded_feet` adds it.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..learning.scaled_solver import leg_scale
from ..robot import body, gaits

_SMALL_YAW_RATE = 1e-9  # as gaits._planar_flow: below this the flow is a straight line (avoids dividing by zero)


def analytic_ik(target_position, lengths):
    """`leg.analytic_ik` for (..., 3) targets and (3,) or broadcastable lengths, as a tensor. With l_a, l_u, l_l the
    abduction offset, upper and lower length:
        extension = sqrt(max(y^2 + z^2 - l_a^2, 0)),   abduction = atan2(z, y) + atan2(extension, l_a)
        cos(knee) = (x^2 + extension^2 - l_u^2 - l_l^2) / (2 l_u l_l),   knee = -arccos(clip(cos(knee), -1, 1))
        hip_pitch = atan2(-x, extension) - atan2(l_l sin(knee), l_u + l_l cos(knee))
    """
    abduction_offset, upper_length, lower_length = lengths[..., 0], lengths[..., 1], lengths[..., 2]
    x, y, z = target_position[..., 0], target_position[..., 1], target_position[..., 2]
    extension = torch.sqrt(torch.clamp(y * y + z * z - abduction_offset ** 2, min=0.0))
    abduction = torch.atan2(z, y) + torch.atan2(extension, abduction_offset.expand_as(extension))
    cos_knee = (x * x + extension * extension - upper_length ** 2 - lower_length ** 2) / (2.0 * upper_length * lower_length)
    knee = -torch.arccos(torch.clamp(cos_knee, -1.0, 1.0))
    hip_pitch = torch.atan2(-x, extension) - torch.atan2(lower_length * torch.sin(knee), upper_length + lower_length * torch.cos(knee))
    return torch.stack([abduction, hip_pitch, knee], dim=-1)


class BatchedKinematics:
    """`body.Robot.solve` with the closed-form IK, plus the scripted trot, for a `body.Robot`'s geometry.

    shoulders, lengths and the mirror signs are copied from `robot` to `device` once."""

    def __init__(self, robot: body.Robot, device, dtype=torch.float32):
        def tensor(array):
            return torch.as_tensor(np.asarray(array, float), dtype=dtype, device=device)

        self.shoulders = tensor(robot.shoulders)                  # (4, 3)
        self.lengths = tensor(robot.lengths)                      # (4, 3)
        self.target_flip = tensor(body._MIRROR)                   # (4, 3): y of right legs
        self.angle_flip = tensor(body._MIRROR_ANGLES)             # (4, 3): abduction of right legs
        self.device, self.dtype = device, dtype

    def solve(self, feet_body):
        """Joint angles (..., 4, 3) for body-frame foot targets (..., 4, 3): canonical = (feet - shoulders) * flip, then IK."""
        canonical = (feet_body - self.shoulders) * self.target_flip
        return analytic_ik(canonical, self.lengths) * self.angle_flip


class NetworkKinematics(BatchedKinematics):
    """`BatchedKinematics` with the leg IK network instead of the closed-form IK, as `ScaledNetworkSolver` does on the CPU:

        joint_angles = network(canonical / s, lengths / s),   s = `scaled_solver.leg_scale(lengths, nominal)`

    network   a trained `TorchIKNet` on `device` (its `angles` takes and returns tensors). Not differentiated through:
              the policy is trained by RL, which needs no gradient through the IK."""

    def __init__(self, robot: body.Robot, network, device, dtype=torch.float32):
        if getattr(network, "backend", None) != "torch":
            raise TypeError("NetworkKinematics needs the torch backend of the IK network")
        super().__init__(robot, device, dtype)
        self.network = network
        scale = leg_scale(self.lengths, network.config.nominal)    # (4, 1)
        self.scaled_lengths = (self.lengths / scale).to(network.dtype)
        self.scale = scale.to(network.dtype)

    def solve(self, feet_body):
        canonical = ((feet_body - self.shoulders) * self.target_flip).to(device=self.network.device, dtype=self.network.dtype)
        with torch.no_grad():
            joint_angles = self.network.angles(canonical / self.scale, torch.broadcast_to(self.scaled_lengths, canonical.shape))
        return joint_angles.to(dtype=feet_body.dtype) * self.angle_flip


def smoothstep(x):
    """`stand.smoothstep`: x^3 (10 - 15 x + 6 x^2) on x clipped to [0, 1]."""
    x = torch.clamp(x, 0.0, 1.0)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def _stance_point(home, time_offset, velocity, yaw_rate):
    """`gaits._stance_point`: home (4, 3), time_offset (n, 4), velocity (n, 2), yaw_rate (n,) -> (n, 4, 3).

    angle = w T; shift = (sin(wT)/w vx - (1 - cos(wT))/w vy, (1 - cos(wT))/w vx + sin(wT)/w vy), T and 0 for w -> 0;
    [x, y] = R(angle) [home_x, home_y] + shift, z unchanged.
    """
    yaw_rate = yaw_rate[:, None]
    angle = yaw_rate * time_offset
    small = torch.abs(yaw_rate) < _SMALL_YAW_RATE
    safe_rate = torch.where(small, torch.ones_like(yaw_rate), yaw_rate)
    int_cos = torch.where(small, time_offset, torch.sin(angle) / safe_rate)
    int_sin = torch.where(small, torch.zeros_like(time_offset), (1.0 - torch.cos(angle)) / safe_rate)
    velocity_x, velocity_y = velocity[:, 0:1], velocity[:, 1:2]
    shift_x = int_cos * velocity_x - int_sin * velocity_y
    shift_y = int_sin * velocity_x + int_cos * velocity_y
    cos_angle, sin_angle = torch.cos(angle), torch.sin(angle)
    x = cos_angle * home[:, 0] - sin_angle * home[:, 1] + shift_x
    y = sin_angle * home[:, 0] + cos_angle * home[:, 1] + shift_y
    return torch.stack([x, y, home[:, 2].expand_as(x)], dim=-1)


def foot_targets(gait: gaits.Gait, times, home, velocity, yaw_rate):
    """`gaits.foot_targets` for one time per world: times (n,), home (4, 3), velocity (n, 2), yaw_rate (n,) -> feet (n, 4, 3).

    phase = (t / period - offset) mod 1; stance while phase < duty, passing home at mid-stance; swing blends
    u - sin(2 pi u) / (2 pi) from the end of one stance to the start of the next and lifts by lift sin^2(pi u).
    """
    offsets = torch.as_tensor(gait.offsets, dtype=home.dtype, device=home.device)
    phase = torch.remainder(times[:, None] / gait.period - offsets, 1.0)           # (n, 4)
    contact = phase < gait.duty
    stance_duration = gait.stance_time
    stance_progress = torch.where(contact, phase / gait.duty, torch.zeros_like(phase))
    stance = _stance_point(home, (0.5 - stance_progress) * stance_duration, velocity, yaw_rate)
    swing_progress = torch.where(contact, torch.zeros_like(phase), (phase - gait.duty) / (1.0 - gait.duty))
    swing_start = _stance_point(home, torch.full_like(phase, -0.5 * stance_duration), velocity, yaw_rate)
    swing_end = _stance_point(home, torch.full_like(phase, 0.5 * stance_duration), velocity, yaw_rate)
    blend = (swing_progress - torch.sin(2 * math.pi * swing_progress) / (2 * math.pi))[..., None]
    swing = swing_start + (swing_end - swing_start) * blend
    lift = torch.zeros_like(swing)
    lift[..., 2] = gait.lift * torch.sin(math.pi * swing_progress) ** 2
    swing = swing + lift
    return torch.where(contact[..., None], stance, swing)


def commanded_feet(gait: gaits.Gait, home, times, ramp_time: float, velocity, yaw_rate):
    """`gait_replay.commanded_feet` with stand_time 0 (the CPU environment's policy time), one time per world:
        targets = home + smoothstep(t / ramp_time) (walking - home)
    home (4, 3), times (n,), velocity (n, 2), yaw_rate (n,) -> (n, 4, 3). A world with blend 0 gets exactly `home`."""
    if gait.sway != 0.0:
        raise NotImplementedError("gaits with body sway (the crawl) are not ported; the trot has none")
    walking = foot_targets(gait, torch.clamp(times, min=0.0), home, velocity, yaw_rate)
    blend = smoothstep(times / ramp_time) if ramp_time > 0 else (times >= 0).to(home.dtype)
    targets = home + blend[:, None, None] * (walking - home)
    return torch.where((blend == 0.0)[:, None, None], home.expand_as(targets), targets)
