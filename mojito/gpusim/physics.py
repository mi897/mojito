"""The actuated quadruped of `sim/robot.py` (`SimRobot`) on MuJoCo Warp: `n_worlds` copies stepped at once, each with its own
mass scale and friction, the state exposed as PyTorch tensors that share memory with Warp's arrays (no copies).

Mass: a world with mass scale s has every body mass and inertia multiplied by s, then `mujoco.mj_setConst` recomputes
what depends on them (subtree masses, inverse weights). For a model whose bodies all scale together that is the same model
`SimRobot(masses=s * masses)` builds, field for field (`tests/gpusim/test_physics.py`). Friction: the floor and the four
foot pads get the world's coefficient (MuJoCo takes the larger of the two geoms' frictions, so both are set).

Both are fixed per world when the robot is built; a CPU `LocomotionEnv` draws them again every episode. Over thousands of
worlds the distribution is the same; what differs is that a world keeps its mass and friction across its episodes.

A control period (`n_substeps` physics steps of servo torque then `mujoco_warp.step`, see `run_period`) is captured once as
a CUDA graph and replayed, which removes the per-kernel launch cost. Warp keeps pointers to the arrays it captured, so
state is reset by writing into them (`reset_worlds`), never by replacing them.
"""
from __future__ import annotations

import copy

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp

from ..geometry.placeholders import SIM_QUADRUPED
from ..sim.robot import SimRobot
from .servo import BatchedServo

# Worst-case constraint sizes per world: only the four foot pads collide with the floor (mjcf.py), at most a few contacts each,
# 4 rows per pyramidal contact, plus the joint limits. Warp drops what does not fit, so these are generous.
CONTACTS_PER_WORLD = 16
CONSTRAINT_ROWS_PER_WORLD = 96
MASS_FIELDS = ("body_mass", "body_inertia", "body_subtreemass", "body_invweight0", "dof_invweight0")


def world_constants(model: mujoco.MjModel, mass_scales, frictions, friction_geoms) -> dict:
    """Per-world copies of the mass fields and `geom_friction` (each (n_worlds, ...)), from `model` with every body mass and
    inertia times the world's scale and `mj_setConst` run, and the friction of `friction_geoms` set to the world's value."""
    scratch = copy.copy(model)
    data = mujoco.MjData(scratch)
    base_mass, base_inertia = model.body_mass.copy(), model.body_inertia.copy()
    fields = {name: np.zeros((len(mass_scales),) + getattr(model, name).shape) for name in MASS_FIELDS}
    for world, mass_scale in enumerate(mass_scales):
        scratch.body_mass[:] = base_mass * mass_scale
        scratch.body_inertia[:] = base_inertia * mass_scale
        mujoco.mj_setConst(scratch, data)
        for name in MASS_FIELDS:
            fields[name][world] = getattr(scratch, name)
    friction = np.repeat(model.geom_friction[None], len(mass_scales), axis=0)
    friction[:, list(friction_geoms), 0] = np.asarray(frictions, float)[:, None]
    fields["geom_friction"] = friction
    return fields


class BatchedRobot:
    """`n_worlds` quadrupeds of `design`, standing as `SimRobot(design, height)` starts, on Warp `device` ('cuda:0', 'cpu').

    mass_scales, frictions  (n_worlds,) per world (default 1 and the model's floor friction)
    servo_params            `actuators.ServoParams` (kp, kd, speed, resolution; the stall torque per world comes from
                            `set_servo`), max_latency sizes the servo's command queue
    sensor_delay_steps      the joint sensor's delay in physics steps: the angles it reads are kept from that many steps
                            before the end of a period (`angles_for_sensor`)

    Tensors (torch, on the matching device, sharing memory with Warp): qpos (n, nq), qvel (n, nv), qacc (n, nv),
    ctrl (n, nu), kp_scale and kd_scale (n, 12), torque_mode (n,), site_xpos (n, nsite, 3), site_xmat (n, nsite, 3, 3), servo targets (n, 12), torque_sum and torque_peak (n, 12, over
    the last control period), last_torque.
    """

    def __init__(self, n_worlds: int, servo_params, n_substeps: int, max_latency: float, mass_scales=None, frictions=None,
                 design=SIM_QUADRUPED, height=None, timestep: float = 0.002, sensor_delay_steps: int = 1, device=None,
                 use_graph=None):
        self.reference = SimRobot(design, height, timestep=timestep)
        model = self.reference.model
        self.n_worlds, self.n_substeps, self.timestep = n_worlds, n_substeps, timestep
        if not 0 <= sensor_delay_steps < n_substeps:
            raise ValueError("the joint sensor delay must be shorter than a control period")
        self.sensor_delay_steps = sensor_delay_steps
        self.device = wp.get_device(device)
        self.use_graph = self.device.is_cuda if use_graph is None else use_graph
        mass_scales = np.ones(n_worlds) if mass_scales is None else np.asarray(mass_scales, float)
        floor = model.geom("floor").id
        frictions = np.full(n_worlds, model.geom_friction[floor, 0]) if frictions is None else np.asarray(frictions, float)
        self.mass_scales, self.frictions = mass_scales, frictions
        constants = world_constants(model, mass_scales, frictions, [floor, *self.reference.pad_legs])
        with wp.ScopedDevice(self.device):
            self.model = mjw.put_model(model, batch_sizes={name: n_worlds for name in constants})
            for name, values in constants.items():
                getattr(self.model, name).assign(values.astype(np.float32))
            self.data = mjw.put_data(model, self.reference.data, nworld=n_worlds, nconmax=CONTACTS_PER_WORLD,
                                     njmax=CONSTRAINT_ROWS_PER_WORLD)
            self.qpos_addresses = wp.array(np.asarray(self.reference.qpos_addresses, np.int32), dtype=int)
            self.dof_addresses = wp.array(np.asarray(self.reference.dof_addresses, np.int32), dtype=int)
            self.actuator_ids = wp.array(np.asarray(self.reference.actuator_ids, np.int32), dtype=int)
            self.servo = BatchedServo(n_worlds, servo_params, timestep, max_latency, device=self.device)
            self._angles_for_sensor = wp.zeros((n_worlds, 12), dtype=float)
        self.torch_device = torch.device("cuda", self.device.ordinal) if self.device.is_cuda else torch.device("cpu")
        self.qpos, self.qvel, self.qacc, self.ctrl = (wp.to_torch(getattr(self.data, name)) for name in ("qpos", "qvel", "qacc", "ctrl"))
        self.site_xpos = wp.to_torch(self.data.site_xpos)
        self.site_xmat = wp.to_torch(self.data.site_xmat).reshape(n_worlds, -1, 3, 3)
        self.targets = wp.to_torch(self.servo.targets)
        self.kp_scale, self.kd_scale = wp.to_torch(self.servo.kp_scale), wp.to_torch(self.servo.kd_scale)  # (n, 12), written by the environment
        self.torque_mode = wp.to_torch(self.servo.torque_mode)  # (n,) int: 1 where `targets` are torque fractions of stall
        self.torque_sum = wp.to_torch(self.servo.torque_sum)
        self.torque_peak = wp.to_torch(self.servo.torque_peak)
        self.last_torque = wp.to_torch(self.servo.last_torque)
        self.angles_for_sensor = wp.to_torch(self._angles_for_sensor)
        self._qpos_index = torch.as_tensor(np.asarray(self.reference.qpos_addresses), device=self.torch_device)
        self._dof_index = torch.as_tensor(np.asarray(self.reference.dof_addresses), device=self.torch_device)
        self.origin_site = model.site("body_origin").id
        self._initial = {name: torch.as_tensor(np.asarray(getattr(self.reference.data, name)), dtype=torch.float32, device=self.torch_device)
                         for name in ("qpos", "qvel")}
        self._graph = None

    # ----- state -----
    def joint_angles(self):
        """(n, 12) true joint angles, rad (ground truth; the policy sees them only through the sensor model)."""
        return self.qpos[:, self._qpos_index]

    def joint_velocities(self):
        return self.qvel[:, self._dof_index]

    def body_rotation(self):
        """(n, 3, 3) body-to-world rotation of the body_origin site."""
        return self.site_xmat[:, self.origin_site]

    def origin(self):
        """(n, 3) the body_origin site in the world, m."""
        return self.site_xpos[:, self.origin_site]

    def set_servo(self, worlds, stall_torque, n_delay) -> None:
        """Stall torque (N·m) and latency in physics steps for the worlds selected by the bool tensor `worlds` (n,)."""
        stall = wp.to_torch(self.servo.stall_torque)
        delay = wp.to_torch(self.servo.n_delay)
        stall.copy_(torch.where(worlds, stall_torque.to(stall.dtype), stall))
        delay.copy_(torch.where(worlds, n_delay.to(delay.dtype), delay))

    def reset_worlds(self, worlds) -> None:
        """Put the worlds selected by the bool tensor `worlds` (n,) back to the standing start (SimRobot's initial pose, at
        rest) and clear their servo history, so their next physics step is the servo's step 0."""
        column = worlds[:, None]
        self.qpos.copy_(torch.where(column, self._initial["qpos"], self.qpos))
        self.qvel.copy_(torch.where(column, self._initial["qvel"], self.qvel))
        self.ctrl.copy_(torch.where(column, torch.zeros_like(self.ctrl), self.ctrl))
        for name in ("qacc_warmstart", "qacc", "act"):
            array = getattr(self.data, name, None)
            if array is not None and array.size:
                tensor = wp.to_torch(array)
                tensor.copy_(torch.where(worlds.reshape((-1,) + (1,) * (tensor.dim() - 1)), torch.zeros_like(tensor), tensor))
        time = wp.to_torch(self.data.time)
        time.copy_(torch.where(worlds, torch.zeros_like(time), time))
        step_index = wp.to_torch(self.servo.step_index)
        step_index.copy_(torch.where(worlds, torch.zeros_like(step_index), step_index))

    # ----- stepping -----
    def _period(self) -> None:
        self.servo.torque_sum.zero_()
        self.servo.torque_peak.zero_()
        for substep in range(self.n_substeps):
            self.servo.launch(self.data.qpos, self.data.qvel, self.qpos_addresses, self.dof_addresses, self.actuator_ids, self.data.ctrl)
            mjw.step(self.model, self.data)
            if substep == self.n_substeps - 1 - self.sensor_delay_steps:
                wp.launch(_copy_joint_angles, dim=(self.n_worlds, 12), inputs=[self.data.qpos, self.qpos_addresses],
                          outputs=[self._angles_for_sensor])

    def run_period(self) -> None:
        """One control period on every world: n_substeps of servo torque then physics, with the servo targets in `targets`.

        Torch and Warp use different CUDA streams; the Warp stream waits for the torch stream's work before the period and
        the torch stream for the period after it (GPU-side waits, the CPU does not block)."""
        with wp.ScopedDevice(self.device):
            if not self.device.is_cuda:
                self._period()
                return
            torch_stream = wp.stream_from_torch(torch.cuda.current_stream(self.torch_device))
            warp_stream = wp.get_stream()
            warp_stream.wait_stream(torch_stream)
            if not self.use_graph:
                self._period()
            else:
                if self._graph is None:
                    saved = {name: tensor.clone() for name, tensor in self._state_tensors().items()}
                    warp_stream.wait_stream(torch_stream)
                    self._period()  # compiles every kernel: Warp cannot compile inside a capture
                    torch_stream.wait_stream(warp_stream)
                    for name, tensor in self._state_tensors().items():  # undo the compile run
                        tensor.copy_(saved[name])
                    warp_stream.wait_stream(torch_stream)
                    with wp.ScopedCapture() as capture:  # records the kernels, runs nothing
                        self._period()
                    self._graph = capture.graph
                wp.capture_launch(self._graph)
            torch_stream.wait_stream(warp_stream)

    def _state_tensors(self) -> dict:
        tensors = {name: wp.to_torch(getattr(self.data, name)) for name in ("qpos", "qvel", "qacc", "qacc_warmstart", "ctrl", "time")}
        tensors.update(step_index=wp.to_torch(self.servo.step_index), history=wp.to_torch(self.servo.history),
                       initial_hold=wp.to_torch(self.servo.initial_hold), history_kind=wp.to_torch(self.servo.history_kind))
        return tensors

    def synchronize(self) -> None:
        wp.synchronize_device(self.device)


@wp.kernel
def _copy_joint_angles(qpos: wp.array2d(dtype=float), qpos_addresses: wp.array(dtype=int), angles: wp.array2d(dtype=float)):
    world, joint = wp.tid()
    angles[world, joint] = qpos[world, qpos_addresses[joint]]
