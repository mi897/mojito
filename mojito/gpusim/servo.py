"""The servo model of `sim/actuators.py` (`Servo.step`) as Warp kernels, one thread per (world, joint), so it runs inside the
CUDA graph of a control period next to MuJoCo Warp's step. `tests/gpusim/test_servo.py` checks it torque for torque
against `actuators.Servo` with the same targets, angles and velocities.

Per physics step k of a world (k counts from the world's last reset), as `Servo.step`:
    quantised target   q_k = centre + round((target - centre) / resolution) resolution, stored in a ring buffer
    held target        q_{k - n_delay} once k >= n_delay; before that the joint angle at k = 0, quantised
                       (n_delay = ceil(latency / dt - 1e-9) per world: a command sent at step k is seen at step k + n_delay)
    torque             kp (held - angle) - kd velocity
    limit              stall_torque (1 - |velocity| / noload_speed), floored at 0, when the torque pushes along the motion
                       (sign(torque) = sign(velocity), with sign(0) = 0 as NumPy's); stall_torque otherwise
    applied torque     clip(torque, -limit, limit)
Each world has its own n_delay and stall torque (latency and torque scale are randomised per episode). np.round rounds
halves to even and wp.round away from zero; a target exactly half a count from a grid point is a measure-zero case.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from ..sim import actuators


@wp.func
def _sign(value: float):
    """NumPy's sign: -1, 0 or 1 (wp.sign gives 1 at 0)."""
    if value > 0.0:
        return 1.0
    if value < 0.0:
        return -1.0
    return 0.0


@wp.func
def _quantise(value: float, centre: float, resolution: float):
    return centre + wp.round((value - centre) / resolution) * resolution


@wp.kernel
def servo_torque(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), qpos_addresses: wp.array(dtype=int),
                 dof_addresses: wp.array(dtype=int), actuator_ids: wp.array(dtype=int), targets: wp.array2d(dtype=float),
                 step_index: wp.array(dtype=int), n_delay: wp.array(dtype=int), stall_torque: wp.array(dtype=float),
                 kp: float, kd: float, noload_speed: float, centre: float, resolution: float,
                 history: wp.array3d(dtype=float), initial_hold: wp.array2d(dtype=float),
                 ctrl: wp.array2d(dtype=float), torque_sum: wp.array2d(dtype=float), torque_peak: wp.array2d(dtype=float),
                 last_torque: wp.array2d(dtype=float)):
    world, joint = wp.tid()
    step = step_index[world]
    n_history = history.shape[1]
    angle = qpos[world, qpos_addresses[joint]]
    velocity = qvel[world, dof_addresses[joint]]
    history[world, step % n_history, joint] = _quantise(targets[world, joint], centre, resolution)
    if step == 0:
        initial_hold[world, joint] = _quantise(angle, centre, resolution)  # nothing has arrived yet: hold where the joint is
    held = initial_hold[world, joint]
    delay = n_delay[world]
    if step >= delay:
        held = history[world, (step - delay) % n_history, joint]
    # torque = kp (target - angle) - kd velocity, limited by the torque-speed line along the motion
    torque = kp * (held - angle) - kd * velocity
    stall = stall_torque[world]
    limit = stall
    if _sign(torque) == _sign(velocity):
        limit = stall * wp.clamp(1.0 - wp.abs(velocity) / noload_speed, 0.0, 1.0)
    applied = wp.clamp(torque, -limit, limit)
    ctrl[world, actuator_ids[joint]] = applied
    torque_sum[world, joint] = torque_sum[world, joint] + wp.abs(applied)
    torque_peak[world, joint] = wp.max(torque_peak[world, joint], wp.abs(applied))
    last_torque[world, joint] = applied


@wp.kernel
def advance(step_index: wp.array(dtype=int)):
    world = wp.tid()
    step_index[world] = step_index[world] + 1


def n_delay_steps(latency, dt: float):
    """ceil(latency / dt - 1e-9) per world, as `Servo.step` counts it (array in, int32 array out)."""
    return np.ceil(np.asarray(latency, float) / dt - 1e-9).astype(np.int32)


class BatchedServo:
    """Servo state for `n_worlds` worlds of 12 joints on `device`. `params` gives kp, kd, the no-load speed, resolution and
    centre (shared); `stall_torque` and `n_delay` are per world (set them with `set_worlds`).

    `max_latency` sizes the ring buffer: a latency above it cannot be represented and `set_worlds` raises."""

    def __init__(self, n_worlds: int, params: actuators.ServoParams, dt: float, max_latency: float, device=None):
        self.params, self.dt, self.n_worlds = params, dt, n_worlds
        self.max_delay = int(n_delay_steps(max_latency, dt))
        with wp.ScopedDevice(device):
            self.targets = wp.zeros((n_worlds, 12), dtype=float)
            self.step_index = wp.zeros(n_worlds, dtype=int)
            self.n_delay = wp.zeros(n_worlds, dtype=int)
            self.stall_torque = wp.full(n_worlds, params.stall_torque, dtype=float)
            self.history = wp.zeros((n_worlds, self.max_delay + 1, 12), dtype=float)
            self.initial_hold = wp.zeros((n_worlds, 12), dtype=float)
            self.torque_sum = wp.zeros((n_worlds, 12), dtype=float)   # sum of |torque| over the steps since it was zeroed
            self.torque_peak = wp.zeros((n_worlds, 12), dtype=float)  # largest |torque| since it was zeroed
            self.last_torque = wp.zeros((n_worlds, 12), dtype=float)

    def check_latency(self, latency) -> None:
        if np.any(n_delay_steps(latency, self.dt) > self.max_delay):
            raise ValueError(f"latency above the {self.max_delay * self.dt:.3f} s the servo buffer was sized for")

    def launch(self, qpos, qvel, qpos_addresses, dof_addresses, actuator_ids, ctrl) -> None:
        """One physics step's torques into `ctrl` for every world, then each world's step count + 1."""
        params = self.params
        wp.launch(servo_torque, dim=(self.n_worlds, 12),
                  inputs=[qpos, qvel, qpos_addresses, dof_addresses, actuator_ids, self.targets, self.step_index, self.n_delay,
                          self.stall_torque, float(params.kp), float(params.kd), float(params.noload_speed), float(params.centre),
                          float(params.resolution), self.history, self.initial_hold],
                  outputs=[ctrl, self.torque_sum, self.torque_peak, self.last_torque])
        wp.launch(advance, dim=self.n_worlds, inputs=[self.step_index])


def stall_torques(params: actuators.ServoParams, torque_scale) -> np.ndarray:
    """Stall torque per world for torque scales relative to `params` (as `ServoParams(torque_scale=...)` gives)."""
    return params.stall_torque / params.torque_scale * np.asarray(torque_scale, float)
