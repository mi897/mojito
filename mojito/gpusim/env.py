"""`locomotion.env.LocomotionEnv` for thousands of worlds on the GPU (MuJoCo Warp physics, PyTorch for the rest).

The same robot, scripted trot, action (a foot offset through the closed-form IK), observation, reward and termination as
the CPU environment, written over a leading world dimension; see locomotion/env.py for the equations.

Two more ways to act exist only here (no scripted trot and no IK in either):
    action_mode "joint_target"  the policy sets the 12 joint angles: target = standing angle + mirror x JOINT_HALF_RANGE x action,
                                clamped to the joint limits, then through the servo's position loop. A zero action stands still.
    action_mode "torque"        the policy sets the 12 joint torques as fractions of the stall torque; there is no position loop.
                                A world still standing (the first STAND_TIME) is held by the servo's position loop at the standing
                                angles, since a policy has not acted yet; the policy's torques start from its first action.
`EnvConfig.learn_gains` adds 24 outputs, the multipliers GAIN_RANGE ** action on the servo's kp and kd of each joint (position modes
only); `Randomisation.kp_scale` and `kd_scale` draw them per episode instead. The observation is the same in every mode; its
"previous action" is the 12 joint (or torque) actions, not the gain outputs. Every world runs its
own episode: after a reset it stands for STAND_TIME with the home foot targets (as `LocomotionEnv._stand_hold`), then the
policy acts for `episode_time`. Steps taken while a world stands are returned with `valid` False: their action was not
used, their reward is 0 and a learner must leave them out. A world whose episode ends is reset at once.

Randomisation as the CPU environment draws it, except that mass scale and friction are drawn once per world when the
environment is built (physics.py says why); servo strength, latency and the command are drawn every episode.

Differences from the CPU environment, all deliberate: float32 physics and maths (CPU MuJoCo is float64); the sensor noise
comes from a torch generator, not NumPy's; `info` has no `reachable` count. tests/gpusim/test_env.py compares the two.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..geometry.placeholders import SIM_QUADRUPED
from ..learning.backend import load_model
from ..locomotion.env import (
    ACTION_SCALE,
    ATTITUDE_SCALE,
    CONTROL_PERIOD,
    FOOT_HALF_RANGE,
    GAIN_RANGE,
    JOINT_HALF_RANGE,
    N_ACTIONS,
    RAMP_TIME,
    STAND_TIME,
    EnvConfig,
)
from ..results import repo_path
from ..robot import statics
from ..sim import actuators, mjcf, sensors
from ..sim.gait_replay import TROT_SERVO, TROT_STANCE_HEIGHT
from . import kinematics
from .physics import BatchedRobot
from .servo import n_delay_steps, stall_torques


@dataclass
class StepResult:
    """What `BatchedLocomotionEnv.step` returns; every tensor has the world count as its first dimension."""
    observations: torch.Tensor        # (n, N_OBSERVATIONS), for the next action (a reset world's first standing one)
    rewards: torch.Tensor             # (n,), 0 where not valid
    valid: torch.Tensor               # (n,) bool: the world was in its policy phase, so this step is a sample
    terminated: torch.Tensor          # (n,) bool: fell (valid steps only)
    truncated: torch.Tensor           # (n,) bool: reached the episode length
    final_observations: torch.Tensor  # (n, N_OBSERVATIONS): the observation after this step, before any reset
    velocity_body: torch.Tensor       # (n, 3) ground-truth body velocity in the body frame (evaluation only)
    peak_torque_fraction: torch.Tensor  # (n,) largest |torque| over joints and the period's physics steps / the world's stall
    commands: torch.Tensor            # (n, 3) the command the step was taken under
    attitude: torch.Tensor            # (n, 2) ground-truth roll and pitch after the step, rad (evaluation only)
    attitude_commands: torch.Tensor   # (n, 2) the roll and pitch set point the step was taken under, rad


def roll_pitch(rotation):
    """`sim.robot.roll_pitch_yaw`'s roll and pitch of body-to-world rotations (n, 3, 3): two (n,) tensors, rad."""
    return (torch.atan2(rotation[:, 2, 1], rotation[:, 2, 2]),
            torch.asin(torch.clamp(-rotation[:, 2, 0], -1.0, 1.0)))


class BatchedLocomotionEnv:
    def __init__(self, n_worlds: int, config: EnvConfig | None = None, seed: int = 0, device: str = "cuda", use_graph=None,
                 stagger_first_episodes: bool = False):
        """`stagger_first_episodes`: give each world's first episode a random length (1 to the full number of policy steps,
        ended as a time limit), so the worlds do not all reset in the same step for the rest of training. For learning only;
        the comparisons with the CPU environment leave it off."""
        self.config = config = config or EnvConfig()
        if config.gait.sway != 0.0:
            raise NotImplementedError("only gaits without body sway are ported (the trot)")
        self.n_worlds = n_worlds
        self.n_substeps = int(round(CONTROL_PERIOD / config.timestep))
        self.n_stand_steps = int(round(STAND_TIME / CONTROL_PERIOD))
        self.n_episode_steps = int(round(config.episode_time / CONTROL_PERIOD))
        self.torch_device = torch.device(device)
        self.generator = torch.Generator(device=self.torch_device).manual_seed(seed)
        randomisation = config.randomisation
        world_rng = np.random.default_rng(seed)
        mass_scales = world_rng.uniform(*randomisation.mass_scale, n_worlds)
        frictions = world_rng.uniform(*randomisation.friction, n_worlds)
        self.servo_params = actuators.ServoParams(**TROT_SERVO)
        self.sensor_params = sensors.JointSensorParams()
        self.imu_params = sensors.ImuParams()
        sensor_delay = int(n_delay_steps(self.sensor_params.delay, config.timestep))
        warp_device = f"cuda:{self.torch_device.index or 0}" if self.torch_device.type == "cuda" else "cpu"
        self.physics = BatchedRobot(n_worlds, self.servo_params, self.n_substeps, max(randomisation.latency), mass_scales=mass_scales,
                                    frictions=frictions, design=SIM_QUADRUPED, height=TROT_STANCE_HEIGHT, timestep=config.timestep,
                                    sensor_delay_steps=sensor_delay, device=warp_device, use_graph=use_graph)
        reference = self.physics.reference
        self.kinematics = kinematics.BatchedKinematics(reference.kinematics, self.torch_device)  # closed form
        # what turns foot targets into joint targets (EnvConfig.ik)
        self.command_kinematics = self.kinematics
        if config.ik == "network":
            network = load_model(repo_path(config.ik_weights), backend="torch", device=str(self.torch_device))
            self.command_kinematics = kinematics.NetworkKinematics(reference.kinematics, network, self.torch_device)
        self.foot_half_range = torch.tensor(FOOT_HALF_RANGE, dtype=torch.float32, device=self.torch_device)
        self.joint_limits = torch.as_tensor(reference.kinematics.limits, dtype=torch.float32, device=self.torch_device)
        self.home = torch.as_tensor(reference.kinematics.stance(TROT_STANCE_HEIGHT), dtype=torch.float32, device=self.torch_device)
        self.home_angles = self.kinematics.solve(self.home).reshape(12)
        self.command_low, self.command_high = (torch.tensor([bounds[i] for bounds in config.command_range], device=self.torch_device)
                                               for i in (0, 1))
        self.attitude_low, self.attitude_high = (
            torch.tensor([bounds[i] for bounds in config.attitude_command_range], dtype=torch.float32, device=self.torch_device)
            for i in (0, 1))
        self.n_actions = config.n_actions
        self.joint_half_range = torch.tensor(JOINT_HALF_RANGE, dtype=torch.float32, device=self.torch_device).repeat(4)  # (12,)
        self.samples_gains = any(bounds != (1.0, 1.0) for bounds in (randomisation.kp_scale, randomisation.kd_scale))
        self.samples_attitude = any(bound != 0.0 for bounds in config.attitude_command_range for bound in bounds)

        def zeros(*shape, dtype=torch.float32):
            return torch.zeros((n_worlds,) + shape, dtype=dtype, device=self.torch_device)

        self.step_in_episode = zeros(dtype=torch.long)   # control steps since reset; the policy acts from n_stand_steps on
        self.commands = zeros(3)
        self.attitude_commands = zeros(2)
        self.torque_scales = zeros()
        self.latencies = zeros()
        self.episode_kp_scale = torch.ones(n_worlds, device=self.torch_device)  # per-episode gain multipliers (Randomisation.kp_scale, kd_scale)
        self.episode_kd_scale = torch.ones(n_worlds, device=self.torch_device)
        self.previous_action = zeros(N_ACTIONS)
        self.measured = zeros(12)
        self.previous_measured = zeros(12)
        self.joint_velocity_estimate = zeros(12)
        self.gyro = zeros(3)
        self.specific_force = zeros(3)
        self.gyro_bias = zeros(3)
        self.gravity = torch.tensor([0.0, 0.0, statics.G], device=self.torch_device)
        self.unit_stall_torque = float(stall_torques(self.servo_params, 1.0))  # N·m at torque scale 1
        self.episode_limit = torch.full((n_worlds,), self.n_episode_steps, dtype=torch.long, device=self.torch_device)
        if stagger_first_episodes:
            self.episode_limit = torch.randint(1, self.n_episode_steps + 1, (n_worlds,), generator=self.generator, device=self.torch_device)
        self.reset(torch.ones(n_worlds, dtype=torch.bool, device=self.torch_device))

    # ----- randomness -----
    def _uniform(self, low, high, shape):
        return low + (high - low) * torch.rand(shape, generator=self.generator, device=self.torch_device)

    def _normal(self, standard_deviation, shape):
        return standard_deviation * torch.randn(shape, generator=self.generator, device=self.torch_device)

    # ----- episodes -----
    def reset(self, worlds) -> torch.Tensor:
        """Start a new episode in the worlds selected by the bool tensor `worlds` (n,); returns every world's observation."""
        n = self.n_worlds
        randomisation = self.config.randomisation
        column = worlds[:, None]
        self.commands = torch.where(column, self._uniform(self.command_low, self.command_high, (n, 3)), self.commands)
        if self.samples_attitude:  # no draw otherwise, so a level run's random stream is as before set points
            self.attitude_commands = torch.where(column, self._uniform(self.attitude_low, self.attitude_high, (n, 2)),
                                                 self.attitude_commands)
        if self.samples_gains:  # log-uniform; no draw when both ranges are (1, 1), so earlier runs' random streams are unchanged
            for name in ("kp_scale", "kd_scale"):
                low, high = getattr(randomisation, name)
                drawn = torch.exp(self._uniform(np.log(low), np.log(high), (n,)))
                setattr(self, f"episode_{name}", torch.where(worlds, drawn, getattr(self, f"episode_{name}")))
        self.torque_scales = torch.where(worlds, self._uniform(*randomisation.torque_scale, (n,)), self.torque_scales)
        self.latencies = torch.where(worlds, self._uniform(*randomisation.latency, (n,)), self.latencies)
        # stall torque = listed stall x torque scale; latency in physics steps = ceil(latency / dt - 1e-9), as servo.py counts it
        self.physics.set_servo(worlds, self.unit_stall_torque * self.torque_scales,
                               torch.ceil(self.latencies / self.config.timestep - 1e-9).to(torch.int32))
        self.physics.reset_worlds(worlds)
        self.step_in_episode = torch.where(worlds, torch.zeros_like(self.step_in_episode), self.step_in_episode)
        self.previous_action = torch.where(column, torch.zeros_like(self.previous_action), self.previous_action)
        self.gyro_bias = torch.where(column, torch.zeros_like(self.gyro_bias), self.gyro_bias)
        # as LocomotionEnv.reset: the first reading is taken at the start pose; velocity, gyro and specific force start at rest
        first_reading = self._read_joint_sensor(self.physics.joint_angles())
        self.measured = torch.where(column, first_reading, self.measured)
        self.previous_measured = torch.where(column, first_reading, self.previous_measured)
        self._clear_motion_readings(worlds)
        return self.observation()

    def _clear_motion_readings(self, worlds) -> None:
        column = worlds[:, None]
        self.joint_velocity_estimate = torch.where(column, torch.zeros_like(self.joint_velocity_estimate), self.joint_velocity_estimate)
        self.gyro = torch.where(column, torch.zeros_like(self.gyro), self.gyro)
        self.specific_force = torch.where(column, self.gravity.expand_as(self.specific_force), self.specific_force)

    # ----- sensing -----
    def _read_joint_sensor(self, joint_angles):
        """sensors.JointSensor: quantise(angle + offset + a sin(angle) + noise) on the resolution grid."""
        params = self.sensor_params
        raw = joint_angles + params.offset + params.nonlinearity * torch.sin(joint_angles) + self._normal(params.noise, joint_angles.shape)
        return torch.round(raw / params.resolution) * params.resolution

    def _read_imu(self, in_policy) -> None:
        """sensors.Imu for the worlds in their policy phase: gyro = body-frame rate + bias (random walk) + noise,
        specific force = R^T (a + G z) + noise; then the joint velocity estimate (measured - previous) / CONTROL_PERIOD."""
        params = self.imu_params
        n = self.n_worlds
        column = in_policy[:, None]
        rotation = self.physics.body_rotation()
        bias = self.gyro_bias + self._normal(params.gyro_bias_walk * np.sqrt(CONTROL_PERIOD), (n, 3))
        gyro = self.physics.qvel[:, 3:6] + bias + self._normal(params.gyro_noise, (n, 3))
        acceleration = self.physics.qacc[:, 0:3] + self.gravity
        specific_force = torch.einsum("nji,nj->ni", rotation, acceleration) + self._normal(params.accel_noise, (n, 3))
        self.gyro_bias = torch.where(column, bias, self.gyro_bias)
        self.gyro = torch.where(column, gyro, self.gyro)
        self.specific_force = torch.where(column, specific_force, self.specific_force)
        velocity_estimate = (self.measured - self.previous_measured) / CONTROL_PERIOD
        self.joint_velocity_estimate = torch.where(column, velocity_estimate, self.joint_velocity_estimate)
        self.previous_measured = torch.where(column, self.measured, self.previous_measured)

    def observation(self) -> torch.Tensor:
        """(n, N_OBSERVATIONS), the layout of LocomotionEnv.observation."""
        policy_time = (self.step_in_episode - self.n_stand_steps).clamp(min=0).to(torch.float32) * CONTROL_PERIOD
        phase = 2 * np.pi * policy_time / self.config.gait.period
        gravity_direction = self.specific_force / torch.clamp(torch.linalg.norm(self.specific_force, dim=-1, keepdim=True), min=1e-6)
        return torch.cat([
            self.measured - self.home_angles,
            0.1 * self.joint_velocity_estimate,
            0.2 * self.gyro,
            gravity_direction,
            self.previous_action,
            torch.sin(phase)[:, None], torch.cos(phase)[:, None],
            self.commands * torch.tensor([4.0, 4.0, 2.0], device=self.torch_device),
            ATTITUDE_SCALE * self.attitude_commands,
        ], dim=-1)

    # ----- stepping -----
    def foot_command(self, actions, policy_time):
        """(n, 4, 3) body-frame foot targets for `actions` (n, 12) at `policy_time` (n,), as LocomotionEnv.foot_command."""
        offsets = actions.reshape(-1, 4, 3)
        if self.config.action_mode == "absolute":
            return self.home + self.foot_half_range * offsets
        scripted = kinematics.commanded_feet(self.config.gait, self.home, policy_time, RAMP_TIME, self.commands[:, :2],
                                             self.commands[:, 2])
        return scripted + ACTION_SCALE * offsets

    def joint_targets(self, feet):
        """(n, 12) joint targets for foot targets (n, 4, 3), as LocomotionEnv.joint_targets."""
        joint_angles = self.command_kinematics.solve(feet)
        if self.config.action_mode == "absolute":
            flip = self.kinematics.angle_flip
            joint_angles = torch.clamp(joint_angles * flip, self.joint_limits[:, 0], self.joint_limits[:, 1]) * flip
        return joint_angles.reshape(-1, 12)

    def joint_target_command(self, actions):
        """(n, 12) joint targets of `actions` (n, 12) in the joint_target mode: standing angle + mirror x JOINT_HALF_RANGE x action,
        clamped to the joint limits in the canonical (left-leg) frame, where they are written."""
        flip = self.kinematics.angle_flip.reshape(12)
        angles = (self.home_angles + flip * self.joint_half_range * actions).reshape(-1, 4, 3)
        flip = self.kinematics.angle_flip
        return (torch.clamp(angles * flip, self.joint_limits[:, 0], self.joint_limits[:, 1]) * flip).reshape(-1, 12)

    def _command_servo(self, full_actions, in_policy, policy_time) -> None:
        """Write what the servo is sent this period: its targets (angles, or torque fractions in torque mode), whether they are
        torques, and the gain multipliers (the episode's, times the policy's when it sets them, once it acts)."""
        physics, mode = self.physics, self.config.action_mode
        actions = full_actions[:, :N_ACTIONS]
        if mode == "torque":
            physics.targets.copy_(torch.where(in_policy[:, None], actions, self.home_angles.expand(self.n_worlds, 12)))
            physics.torque_mode.copy_(in_policy.to(physics.torque_mode.dtype))  # standing worlds are held by the position loop
        else:
            if mode == "joint_target":
                targets = torch.where(in_policy[:, None], self.joint_target_command(actions), self.home_angles.expand(self.n_worlds, 12))
            else:
                feet = torch.where(in_policy[:, None, None], self.foot_command(actions, policy_time), self.home)  # home while standing
                targets = self.joint_targets(feet)
            physics.targets.copy_(targets)
            physics.torque_mode.zero_()
        kp = self.episode_kp_scale[:, None].expand(self.n_worlds, 12)
        kd = self.episode_kd_scale[:, None].expand(self.n_worlds, 12)
        if self.config.learn_gains:
            learned = GAIN_RANGE ** full_actions[:, N_ACTIONS:]  # (n, 24): 12 kp multipliers, then 12 kd
            learned = torch.where(in_policy[:, None], learned, torch.ones_like(learned))  # standing: the episode's gains alone
            kp, kd = kp * learned[:, :N_ACTIONS], kd * learned[:, N_ACTIONS:]
        physics.kp_scale.copy_(kp)
        physics.kd_scale.copy_(kd)

    def stand_torque_fraction(self) -> torch.Tensor:
        """(12,) the mean over worlds of the torque each joint carries at the end of the stand, as a fraction of that world's stall:
        what the position loop applies to hold the standing pose. Run from the start of an episode, so call it on a fresh
        environment (it resets every world). Used to start a torque policy from holding the pose; it is measured, not computed."""
        self.reset(torch.ones(self.n_worlds, dtype=torch.bool, device=self.torch_device))
        stall = (self.unit_stall_torque * self.torque_scales)[:, None]
        zero = torch.zeros(self.n_worlds, self.n_actions, device=self.torch_device)
        for _ in range(self.n_stand_steps):
            self.step(zero)
        return (self.physics.last_torque / stall).mean(dim=0)

    def step(self, actions) -> StepResult:
        """Apply `actions` (n, n_actions) for one control period (ignored for worlds still standing)."""
        config = self.config
        full_actions = torch.clamp(actions.to(torch.float32), -1.0, 1.0)  # (n, n_actions): 12 joint actions, then the gain outputs if any
        actions = full_actions[:, :N_ACTIONS]
        in_policy = self.step_in_episode >= self.n_stand_steps
        policy_time = (self.step_in_episode - self.n_stand_steps).clamp(min=0).to(torch.float32) * CONTROL_PERIOD
        self._command_servo(full_actions, in_policy, policy_time)
        self.physics.run_period()

        self.measured = self._read_joint_sensor(self.physics.angles_for_sensor)
        self._read_imu(in_policy)
        self.step_in_episode = self.step_in_episode + 1
        stand_ended = self.step_in_episode == self.n_stand_steps
        self.previous_measured = torch.where(stand_ended[:, None], self.measured, self.previous_measured)
        self._clear_motion_readings(stand_ended)

        rotation = self.physics.body_rotation()
        velocity_body = torch.einsum("nji,nj->ni", rotation, self.physics.qvel[:, 0:3])
        stall = self.unit_stall_torque * self.torque_scales
        peak = self.physics.torque_peak.amax(dim=-1) / stall
        rewards = torch.where(in_policy, self._reward(actions, velocity_body, rotation, stall, peak), torch.zeros_like(stall))
        self.previous_action = torch.where(in_policy[:, None], actions, self.previous_action)
        tilt_deg = torch.rad2deg(torch.arccos(torch.clamp(rotation[:, 2, 2], -1.0, 1.0)))
        height = self.physics.origin()[:, 2]
        fell = (tilt_deg > config.max_tilt_deg) | (height < 0.5 * (TROT_STANCE_HEIGHT + mjcf.FOOT_RADIUS))
        terminated = in_policy & fell
        truncated = in_policy & ~fell & (self.step_in_episode >= self.n_stand_steps + self.episode_limit)
        final_observations = self.observation()
        commands, attitude_commands = self.commands.clone(), self.attitude_commands.clone()
        attitude = torch.stack(roll_pitch(rotation), dim=-1)
        done = terminated | truncated
        self.episode_limit = torch.where(done, torch.full_like(self.episode_limit, self.n_episode_steps), self.episode_limit)
        observations = self.reset(done)
        return StepResult(observations, rewards, in_policy, terminated, truncated, final_observations, velocity_body, peak, commands,
                          attitude, attitude_commands)

    def _reward(self, actions, velocity_body, rotation, stall, peak_torque_fraction):
        """LocomotionEnv.reward_terms per world: tracking, yaw tracking, upright, attitude, torque, smoothness, torque margin,
        alive."""
        weights = self.config.reward
        yaw_rate = torch.einsum("nij,nj->ni", rotation, self.physics.qvel[:, 3:6])[:, 2]
        planar_error = torch.sum((velocity_body[:, :2] - self.commands[:, :2]) ** 2, dim=-1)
        mean_abs_torque = self.physics.torque_sum / self.n_substeps
        roll, pitch = roll_pitch(rotation)
        roll_set, pitch_set = self.attitude_commands[:, 0], self.attitude_commands[:, 1]
        up_set = torch.stack([-torch.sin(pitch_set), torch.cos(pitch_set) * torch.sin(roll_set),
                              torch.cos(pitch_set) * torch.cos(roll_set)], dim=-1)  # locomotion.env.up_in_body
        attitude_error = (roll - roll_set) ** 2 + (pitch - pitch_set) ** 2
        return (weights.tracking * torch.exp(-planar_error / weights.tracking_width ** 2)
                + weights.yaw_tracking * torch.exp(-(yaw_rate - self.commands[:, 2]) ** 2 / weights.tracking_width ** 2)
                - weights.upright * (1.0 - torch.sum(rotation[:, 2] * up_set, dim=-1))
                + weights.attitude * torch.exp(-attitude_error / weights.attitude_width ** 2)
                - weights.torque * torch.sum((mean_abs_torque / stall[:, None]) ** 2, dim=-1)
                - weights.smooth * torch.sum((actions - self.previous_action) ** 2, dim=-1)
                - weights.torque_margin * torch.clamp(peak_torque_fraction - weights.torque_margin_threshold, min=0.0) ** 2
                + weights.alive)
