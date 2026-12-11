"""Locomotion environment for work package 7 (docs/STAGE2.md): the actuated quadruped, a scripted trot, and a policy that
adds foot offsets to it.

The policy acts in foot space through the IK layer:

    foot_target = scripted_trot_target + action_scale * action      (body frame, m; action in [-1, 1], shape (4, 3))
    joint_targets = closed-form IK (foot_target)  ->  servo model  ->  torques  ->  MuJoCo

so the action is a residual on `gaits.foot_targets`, not a joint command (the comparison with joint targets is work package 8).
A zero action is exactly the scripted trot, which is the baseline every learned policy is judged against.

That is `EnvConfig.action_mode = "residual"`, the default. With `"absolute"` there is no scripted trot in the loop: the policy
places the feet itself, and a zero action stands still:

    foot_target = standing_feet + FOOT_HALF_RANGE * action      (per axis x, y, z)

`EnvConfig.ik` chooses what turns foot targets into joint targets: `"analytic"` (closed form, the default) or `"network"`
(the leg IK network of `EnvConfig.ik_weights`). In absolute mode the closed-form angles are clipped to the joint limits (the
network's cannot leave them), so every target gives a legal pose; the share of targets the leg cannot reach is in `info`.
The observation is the same in every mode; its "previous action" is the previous action of the mode in use. The smoothness
term is on the action, so the same foot motion costs differently in the two modes.

What the policy sees (`observation`) is only what the hardware would measure: joint angles from `sensors.JointSensor`
(noise, quantisation, delay), their finite difference, the IMU's angular rate and specific force, the previous action, the gait
phase (a clock, as the scripted trot has one), the velocity command (vx, vy, yaw rate) and the attitude set point (roll,
pitch of the body to the horizontal; `roll_pitch_yaw` convention, positive pitch is nose down). There is no heading set
point: the yaw command is a rate. Ground truth (body velocity, attitude, height) is used for the reward and termination only,
never in the observation (CLAUDE.md, open question 3).

Reward per control step (all in `reward_terms`; weights are `RewardWeights`):
    tracking   exp(-|v_body - command|^2 / tracking_width^2) for the forward and lateral velocity in the body frame,
               plus the same for the yaw rate
    upright    -(1 - up . up_set) : zero when the body's up direction is the set one (level for a zero set point,
               where it is -(1 - R[2, 2])), -1 at right angles to it
    attitude   exp(-((roll - roll_set)^2 + (pitch - pitch_set)^2) / attitude_width^2), weight 0 unless a run asks for it.
               `upright` alone is nearly flat near its set point (about -0.008 per step at 5 degrees), and the policies
               trained with it walk about 5 degrees nose down.
    torque     -|torque / stall|^2 summed over joints
    smooth     -|action - previous_action|^2
    margin     -max(0, peak - threshold)^2, peak = largest |torque| / stall over the joints and the period's physics steps
    alive      constant bonus per step survived
An episode ends when the body tilts past `max_tilt_deg` or drops under half the stance height.

Randomised per episode (`Randomisation`): total mass, floor friction, servo strength and latency. Everything is a placeholder
(dimensions, masses, servo figures, friction), see docs/STAGE2.md; this is a first environment, not a tuned one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..geometry.placeholders import SIM_QUADRUPED
from ..learning.backend import load_model
from ..results import repo_path
from ..robot import body, gaits, statics
from ..sim import actuators, mjcf, sensors
from ..sim.gait_replay import TROT_SERVO, TROT_STANCE_HEIGHT, commanded_feet
from ..sim.robot import SimRobot, roll_pitch_yaw

CONTROL_PERIOD = 0.02  # s between policy actions (50 Hz); equals the servo latency default, a multiple of the physics step
ACTION_SCALE = 0.02    # m of foot offset at action = 1 (residual mode)
# Absolute mode: m of foot travel from standing at action = 1, along x, y, z. Chosen to cover the expert's foot targets
# (PPO margin seed 0 goes up to 144, 58 and 34 mm from standing: results/locomotion/expert_foot_excursion.json) with margin.
FOOT_HALF_RANGE = (0.16, 0.07, 0.05)
# Joint-target mode (`EnvConfig.action_mode == "joint_target"`): rad of joint travel from standing at action = 1, per joint kind
# (abduction, hip pitch, knee), clamped to the joint limits. The scripted trot moves at most 0.25, 0.83 and 0.42 rad from standing
# (0.25 m/s forward with a yaw rate of 0.3 rad/s; measured over two periods), so these leave room to spare. A right leg's abduction
# is mirrored (an action of +1 is the same motion on both sides), as `leg.mirror_angles` does for the IK.
JOINT_HALF_RANGE = (0.5, 1.0, 0.8)
# Gain outputs (`EnvConfig.learn_gains`): after the 12 joint actions come 12 kp scales and 12 kd scales, each GAIN_RANGE ** action,
# so an action of -1 to +1 covers 1/4 to 4 times the servo's gain (log scale).
GAIN_RANGE = 4.0
ACTION_MODES = ("residual", "absolute", "joint_target", "torque")
IK_CHOICES = ("analytic", "network")
STAND_TIME = 0.5       # s standing before the gait blends in
RAMP_TIME = 0.5        # s to blend from the standing feet to the trot
ATTITUDE_SCALE = 5.0   # the attitude set point (rad) is observed times this
N_OBSERVATIONS = 12 + 12 + 3 + 3 + 12 + 2 + 3 + 2  # the last two (the attitude set point) came last: policy.py widens older files
N_ACTIONS = 12
PREVIOUS_ACTION_SLICE = slice(30, 42)  # where the observation holds the previous action (`observation`)


@dataclass
class RewardWeights:
    tracking_width: float = 0.1   # m/s (and rad/s for the yaw rate): the velocity error at which tracking falls to exp(-1)
    tracking: float = 1.0
    yaw_tracking: float = 0.5
    upright: float = 2.0
    torque: float = 0.02
    smooth: float = 0.05
    alive: float = 0.2
    # Torque margin: -torque_margin * max(0, peak - torque_margin_threshold)^2, with peak the largest |torque| / stall torque
    # of any joint at any physics step of the control period. 0 below 80% of stall; 0.4 per step at full stall, about what
    # the first learned policies gained per step over the scripted trot, so the margin is worth as much as that gain.
    # Added because those policies ran at 0.98 of stall (docs/STAGE2.md); the 0.8 and 10 are a first choice, not tuned.
    torque_margin: float = 10.0
    torque_margin_threshold: float = 0.8
    # Attitude tracking (module docstring). 0 keeps the reward, and so every committed return, as it was.
    attitude: float = 0.0
    attitude_width: float = 0.1   # rad: the roll-and-pitch error at which the term falls to exp(-1)


@dataclass
class Randomisation:
    """Ranges (low, high) sampled uniformly per episode; (1, 1)-style equal ends switch a term off."""
    mass_scale: tuple = (0.8, 1.2)
    friction: tuple = (0.6, 1.2)         # floor friction coefficient (the placeholder is 1.0)
    torque_scale: tuple = (0.8, 1.0)     # fraction of the listed servo stall torque
    latency: tuple = (0.01, 0.04)        # s
    # Multipliers on the servo's kp and kd, drawn log-uniformly per episode (one value for all 12 joints). (1, 1) switches them off, and
    # then no random number is drawn, so every run made before these existed draws what it drew. GPU environment only.
    kp_scale: tuple = (1.0, 1.0)
    kd_scale: tuple = (1.0, 1.0)

    @classmethod
    def none(cls):
        return cls(mass_scale=(1.0, 1.0), friction=(mjcf.FLOOR_FRICTION,) * 2, torque_scale=(1.0, 1.0), latency=(0.02, 0.02))

    def sample(self, rng) -> dict:
        return {name: float(rng.uniform(*getattr(self, name))) for name in ("mass_scale", "friction", "torque_scale", "latency")}


@dataclass
class EnvConfig:
    episode_time: float = 6.0                   # s of policy control after the stand
    command_range: tuple = ((0.05, 0.25), (-0.03, 0.03), (-0.3, 0.3))  # vx, vy m/s, yaw rate rad/s
    attitude_command_range: tuple = ((0.0, 0.0), (0.0, 0.0))  # roll, pitch set point, rad; zero is level
    max_tilt_deg: float = 30.0
    gait: gaits.Gait = field(default_factory=lambda: gaits.TROT)
    reward: RewardWeights = field(default_factory=RewardWeights)
    randomisation: Randomisation = field(default_factory=Randomisation)
    timestep: float = 0.002
    action_mode: str = "residual"               # one of ACTION_MODES (module docstring)
    ik: str = "analytic"                        # one of IK_CHOICES
    ik_weights: str = "weights/ik_leg_simulation.npz"   # for ik="network"; relative to the repository root
    # The policy also sets the servo's gains: 24 more outputs after the 12 actions (GAIN_RANGE). Not with "torque" (no gains there).
    learn_gains: bool = False

    @property
    def n_actions(self) -> int:
        """Outputs of the policy: 12, or 36 with learned gains."""
        return N_ACTIONS + (2 * N_ACTIONS if self.learn_gains else 0)

    def __post_init__(self):
        if self.learn_gains and self.action_mode == "torque":
            raise ValueError("learn_gains needs a position servo: a torque command has no kp or kd")
        for name, choices in (("action_mode", ACTION_MODES), ("ik", IK_CHOICES)):
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {getattr(self, name)!r}")


def up_in_body(attitude) -> np.ndarray:
    """(3,) the world's up direction in the body frame at attitude (roll, pitch), rad: the third row of
    R = Rz(yaw) Ry(pitch) Rx(roll), (-sin pitch, cos pitch sin roll, cos pitch cos roll), whatever the yaw."""
    roll, pitch = attitude
    return np.array([-np.sin(pitch), np.cos(pitch) * np.sin(roll), np.cos(pitch) * np.cos(roll)])


class LocomotionEnv:
    """One robot, reset and stepped like a gym environment, with `reset(seed)` -> observation, `step(action)` ->
    (observation, reward, done, info). Not thread-safe; one per process."""

    def __init__(self, config: EnvConfig | None = None):
        self.config = config or EnvConfig()
        if self.config.action_mode in ("joint_target", "torque") or self.config.learn_gains or any(
                bounds != (1.0, 1.0) for bounds in (self.config.randomisation.kp_scale, self.config.randomisation.kd_scale)):
            raise NotImplementedError("joint-target and torque actions, learned gains and gain randomisation exist in the GPU environment "
                                      "only (mojito/gpusim/env.py); this CPU environment has the residual and absolute foot-position modes")
        self.n_physics_steps = int(round(CONTROL_PERIOD / self.config.timestep))
        self.n_episode_steps = int(round(self.config.episode_time / CONTROL_PERIOD))
        self.ik_network = load_model(repo_path(self.config.ik_weights), backend="numpy") if self.config.ik == "network" else None

    # ----- episode -----
    def reset(self, seed: int = 0, command=None, randomise: bool = True, attitude=None) -> np.ndarray:
        """Build a fresh robot (so the sampled mass applies), stand it, and return the first observation.

        `command` (vx, vy, yaw rate) overrides the sampled one and `attitude` (roll, pitch set point, rad) likewise;
        `randomise=False` uses the nominal placeholder values.
        """
        config = self.config
        rng = np.random.default_rng(seed)
        self.rng = rng
        randomisation = config.randomisation if randomise else Randomisation.none()
        self.domain = randomisation.sample(rng)
        masses = {role: mass * self.domain["mass_scale"] for role, mass in SIM_QUADRUPED.masses.items()}
        self.physics = SimRobot(SIM_QUADRUPED, TROT_STANCE_HEIGHT, masses, config.timestep)
        # MuJoCo gives a contact the larger of the two geoms' frictions, so setting only the floor (as this did until the GPU
        # port found it) leaves every foot-floor contact at the pads' 1.0 for any draw below 1.0: set the pads too.
        for geom_id in [self.physics.model.geom("floor").id, *self.physics.pad_legs]:
            self.physics.model.geom_friction[geom_id, 0] = self.domain["friction"]
        self.kinematics = self.physics.kinematics
        self.home = self.kinematics.stance(TROT_STANCE_HEIGHT)
        # what turns foot targets into joint targets; self.kinematics (closed form) stays for reachability and the observation
        self.command_kinematics = self.kinematics if self.ik_network is None else body.Robot(
            self.ik_network, lengths=SIM_QUADRUPED.lengths, body_length=SIM_QUADRUPED.body_length,
            body_width=SIM_QUADRUPED.body_width)
        self.servo = actuators.Servo(actuators.ServoParams(**TROT_SERVO, torque_scale=self.domain["torque_scale"],
                                                          latency=self.domain["latency"]))
        self.joint_sensor = sensors.JointSensor(seed=int(rng.integers(1 << 31)))
        self.imu = sensors.Imu(seed=int(rng.integers(1 << 31)))
        if command is None:
            command = [rng.uniform(*bounds) for bounds in config.command_range]
        self.command = np.asarray(command, float)
        if attitude is None:  # from its own stream, so the draws above and below are what they were before set points
            attitude_rng = np.random.default_rng([seed, 1])
            attitude = [attitude_rng.uniform(*bounds) for bounds in config.attitude_command_range]
        self.attitude_command = np.array(attitude, float)
        self.time = 0.0
        self.step_count = 0
        self.previous_action = np.zeros(N_ACTIONS)
        self.previous_measured = self.joint_sensor.read(self.physics.joint_angles(), config.timestep)
        self.joint_velocity_estimate = np.zeros(12)
        self.gyro = np.zeros(3)
        self.specific_force = np.array([0.0, 0.0, statics.G])
        self._velocity_world = np.zeros(3)
        self._stand_hold()
        return self.observation()

    def _stand_hold(self) -> None:
        """Run the stand phase with the scripted command (no policy yet), as the gait replays do."""
        n_stand = int(round(STAND_TIME / self.config.timestep))
        joint_targets = self.joint_targets(self.home)
        for _ in range(n_stand):
            self._physics_step(joint_targets)
        # the first policy step's velocity estimate differences against the end of the stand, not the reading at reset
        # (which spread the whole stand's settling over one 0.02 s control period until the GPU port found it)
        self.previous_measured = self.measured.copy()

    # ----- stepping -----
    def scripted_feet(self, time: float) -> np.ndarray:
        """(4, 3) body-frame trot foot targets at policy time `time` s (the baseline), as `gait_replay.commanded_feet`."""
        targets, _ = commanded_feet(self.config.gait, self.home, [time], 0.0, RAMP_TIME, tuple(self.command[:2]), float(self.command[2]))
        return targets[0]

    def foot_command(self, action) -> np.ndarray:
        """(4, 3) body-frame foot targets for `action` (12,) in [-1, 1] at the current policy time (module docstring)."""
        offsets = np.asarray(action, float).reshape(4, 3)
        if self.config.action_mode == "absolute":
            return self.home + np.asarray(FOOT_HALF_RANGE) * offsets
        return self.scripted_feet(self.time) + ACTION_SCALE * offsets

    def joint_targets(self, feet) -> np.ndarray:
        """(12,) joint targets for body-frame foot targets (4, 3), through `config.ik`."""
        joint_angles = self.command_kinematics.solve(feet)
        if self.config.action_mode == "absolute":
            # clip in the canonical (left-leg) frame, where the limits are written; the network is inside them already
            limits = self.kinematics.limits
            joint_angles = np.clip(joint_angles * body._MIRROR_ANGLES, limits[:, 0], limits[:, 1]) * body._MIRROR_ANGLES
        return joint_angles.ravel()

    def _physics_step(self, joint_targets) -> None:
        dt = self.config.timestep
        torques = self.servo.step(joint_targets, self.physics.joint_angles(), self.physics.joint_velocities(), dt)
        self.physics.step(torques)
        self.last_torques = torques
        self.measured = self.joint_sensor.read(self.physics.joint_angles(), dt)

    def step(self, action):
        """Apply `action` (12,), clipped to [-1, 1], for one control period. Returns (observation, reward, done, info)."""
        config = self.config
        action = np.clip(np.asarray(action, float), -1.0, 1.0)
        feet = self.foot_command(action)
        # unreachable targets are not solved for (the IK clamps), they are counted in `info` so a run that leans on them shows it
        reachable_legs = self.kinematics.reachable(feet)
        joint_targets = self.joint_targets(feet)
        torque_sum = np.zeros(12)
        peak_torque = 0.0
        for _ in range(self.n_physics_steps):
            self._physics_step(joint_targets)
            torque_sum += np.abs(self.last_torques)
            peak_torque = max(peak_torque, float(np.abs(self.last_torques).max()))
        self.time += CONTROL_PERIOD
        self.step_count += 1
        self._read_imu()
        peak_torque_fraction = peak_torque / self.servo.params.stall_torque  # over every physics step of the period
        reward, terms = self.reward_terms(action, torque_sum / self.n_physics_steps, peak_torque_fraction)
        self.previous_action = action
        tilt = self.physics.tilt_deg()
        height = self.physics.origin()[2]
        fell = bool(tilt > config.max_tilt_deg or height < 0.5 * (TROT_STANCE_HEIGHT + mjcf.FOOT_RADIUS))
        done = fell or self.step_count >= self.n_episode_steps
        roll, pitch, _ = roll_pitch_yaw(self.physics.body_rotation())
        info = {"roll_rad": float(roll), "pitch_rad": float(pitch), "fell": fell, "reachable": bool(reachable_legs.all()), "unreachable_share": float(1.0 - reachable_legs.mean()),
                "feet_target": feet, "tilt_deg": tilt, "terms": terms,
                "velocity_body": self.body_velocity(), "peak_torque_fraction": peak_torque_fraction}
        return self.observation(), reward, done, info

    # ----- sensing -----
    def _read_imu(self) -> None:
        """Gyro (body frame) and specific force from the simulation, through the IMU model."""
        data = self.physics.data
        rotation = self.physics.body_rotation()
        # free-joint angular velocity is already in the body frame; specific force = R^T (a - g) with gravity -G on z
        gyro = data.qvel[3:6].copy()
        specific_force = rotation.T @ (data.qacc[0:3] + np.array([0.0, 0.0, statics.G]))
        self.gyro, self.specific_force = self.imu.read(gyro, specific_force, CONTROL_PERIOD)
        self.joint_velocity_estimate = (self.measured - self.previous_measured) / CONTROL_PERIOD
        self.previous_measured = self.measured.copy()
        self._velocity_world = data.qvel[0:3].copy()

    def body_velocity(self) -> np.ndarray:
        """(3,) ground-truth body velocity in the body frame, m/s (reward and evaluation only)."""
        return self.physics.body_rotation().T @ self._velocity_world

    def observation(self) -> np.ndarray:
        """(N_OBSERVATIONS,) what the hardware could measure; see the module docstring for the layout."""
        home_angles = self.kinematics.solve(self.home).ravel()
        phase = 2 * np.pi * self.time / self.config.gait.period
        gravity_direction = self.specific_force / max(np.linalg.norm(self.specific_force), 1e-6)
        return np.concatenate([
            self.measured - home_angles,                    # 12 joint angles relative to standing
            0.1 * self.joint_velocity_estimate,             # 12 finite-difference velocities, scaled to about unit size
            0.2 * self.gyro,                                # 3
            gravity_direction,                              # 3
            self.previous_action,                           # 12
            [np.sin(phase), np.cos(phase)],                 # 2 gait clock
            self.command * [4.0, 4.0, 2.0],                 # 3 command, scaled
            ATTITUDE_SCALE * self.attitude_command,         # 2 attitude set point (roll, pitch), scaled
        ])

    # ----- reward -----
    def reward_terms(self, action, mean_abs_torque, peak_torque_fraction=0.0):
        """Weighted reward and its terms. tracking = exp(-|v - v_cmd|^2 / w^2) etc. (module docstring)."""
        weights = self.config.reward
        velocity = self.body_velocity()
        yaw_rate = self.true_yaw_rate()
        planar_error = np.sum((velocity[:2] - self.command[:2]) ** 2)
        rotation = self.physics.body_rotation()
        roll, pitch, _ = roll_pitch_yaw(rotation)
        attitude_error = (roll - self.attitude_command[0]) ** 2 + (pitch - self.attitude_command[1]) ** 2
        terms = {
            "tracking": weights.tracking * np.exp(-planar_error / weights.tracking_width ** 2),
            "yaw_tracking": weights.yaw_tracking * np.exp(-(yaw_rate - self.command[2]) ** 2 / weights.tracking_width ** 2),
            "upright": -weights.upright * (1.0 - float(rotation[2] @ up_in_body(self.attitude_command))),
            "attitude": weights.attitude * np.exp(-attitude_error / weights.attitude_width ** 2),
            "torque": -weights.torque * float(np.sum((mean_abs_torque / self.servo.params.stall_torque) ** 2)),
            "smooth": -weights.smooth * float(np.sum((action - self.previous_action) ** 2)),
            "torque_margin": -weights.torque_margin * max(0.0, peak_torque_fraction - weights.torque_margin_threshold) ** 2,
            "alive": weights.alive,
        }
        return float(sum(terms.values())), {key: float(value) for key, value in terms.items()}

    def true_yaw_rate(self) -> float:
        """Ground-truth yaw rate about the world vertical, rad/s: the body-frame angular velocity rotated to the world, z."""
        return float((self.physics.body_rotation() @ self.physics.data.qvel[3:6])[2])
