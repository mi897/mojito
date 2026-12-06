"""Joint torque while the feet are on the ground: in the walking policy's stance, and in a plain squat (body up and down, feet planted).

Walking: the policy runs held-out episodes on the CPU LocomotionEnv; for each leg and 20 ms period the largest |torque| / stall of
its hip, knee and abduction joints is kept with whether the foot touches the floor (load above 0.5 N). Steady state only (from
1 s). Each stance (touchdown to the next lift-off) is cut into ten equal parts.

Squat: all four feet stay under their hips and the body height follows a sine between a crouch and a standing height (14 and 19 cm by default; the walking stance is 16 cm),
through the closed-form IK and the same servo model, masses and 2 ms physics as the walking env (no policy, no commanded motion
forward). Periods of 4, 2 and 1 s; the largest |torque| / stall of each joint kind over every full cycle after the first, per 2 ms step.

    uv run --extra sim python scripts/gpusim/torque_stance_and_squat.py weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz --name level_seed0

Writes results/gpusim/foot_policy/torque/torque_stance_and_squat_<name>.{png,json}.
"""
import argparse

import numpy as np

from mojito.geometry.placeholders import design_for
from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, BLUE, INK, ORANGE, PURPLE, line_look
from mojito.results import repo_path, results_path, write_result
from mojito.sim import actuators
from mojito.sim.gait_replay import TROT_SERVO
from mojito.sim.robot import SimRobot

MARGIN = 0.8
STEADY_FROM = 1.0
PARTS = 10
JOINTS = ("abduction", "hip", "knee")


def walk(policy, seed, command):
    """Per period: time, contact (4,), torque / stall (4, 3)."""
    env = LocomotionEnv(config_for(policy))
    observation = env.reset(seed, command=command)
    stall = env.servo.params.stall_torque
    peaks = np.zeros(12)
    original = env._physics_step

    def recording_step(joint_targets):
        original(joint_targets)
        np.maximum(peaks, np.abs(env.last_torques), out=peaks)

    env._physics_step = recording_step
    rows, done = [], False
    while not done:
        peaks[:] = 0.0
        observation, _, done, _ = env.step(policy.act(observation))
        rows.append((env.time, env.physics.foot_loads() > 0.5, peaks.reshape(4, 3) / stall))
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]))


def stance_profile(times, contact, torque):
    """pooled[part][joint] -> list of values over every leg's stances (touchdown to lift-off)."""
    pooled = [[[] for _ in JOINTS] for _ in range(PARTS)]
    airborne = [[] for _ in JOINTS]
    for leg in range(4):
        on = contact[:, leg]
        keep = times >= STEADY_FROM
        for joint in range(3):
            airborne[joint].extend(torque[keep & ~on, leg, joint].tolist())
        for start in np.flatnonzero(~on[:-1] & on[1:]) + 1:
            end = start
            while end < len(on) and on[end]:
                end += 1
            if end >= len(on) or end - start < PARTS or times[start] < STEADY_FROM:
                continue
            for part, chunk in enumerate(np.array_split(np.arange(start, end), PARTS)):
                for joint in range(3):
                    pooled[part][joint].extend(torque[chunk, leg, joint].tolist())
    return pooled, airborne


def squat(period, low, high, cycles=3, settle=1.0, timestep=0.002):
    design = design_for("in_links")
    robot = SimRobot(design, high, None, timestep)
    kinematics = robot.kinematics
    servo = actuators.Servo(actuators.ServoParams(**TROT_SERVO))
    stall = servo.params.stall_torque
    steps = int(round((settle + cycles * period) / timestep))
    rows = []
    for index in range(steps):
        time = index * timestep
        phase = max(0.0, time - settle) / period
        height = 0.5 * (high + low) + 0.5 * (high - low) * np.cos(2 * np.pi * phase)
        targets = kinematics.solve(kinematics.stance(height)).ravel()
        torques = servo.step(targets, robot.joint_angles(), robot.joint_velocities(), timestep)
        robot.step(torques)
        rows.append((time, height, robot.data.site("body_origin").xpos[2], np.abs(torques).reshape(4, 3) / stall))
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([r[2] for r in rows]), np.array([r[3] for r in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--name", required=True)
    parser.add_argument("--speed", type=float, default=0.2)
    parser.add_argument("--first-seed", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--low", type=float, default=0.14, help="lowest body height of the squat, m")
    parser.add_argument("--high", type=float, default=0.19, help="highest body height of the squat, m (the walking stance is 0.16)")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    policy = MLPPolicy.load(repo_path(args.weights))
    pooled = [[[] for _ in JOINTS] for _ in range(PARTS)]
    airborne = [[] for _ in JOINTS]
    for episode in range(args.episodes):
        part, air = stance_profile(*walk(policy, args.first_seed + episode, (args.speed, 0.0, 0.0)))
        for p in range(PARTS):
            for j in range(3):
                pooled[p][j].extend(part[p][j])
        for j in range(3):
            airborne[j].extend(air[j])
    mean = np.array([[np.mean(pooled[p][j]) for j in range(3)] for p in range(PARTS)])
    high_tail = np.array([[np.percentile(pooled[p][j], 90) for j in range(3)] for p in range(PARTS)])
    share = np.array([[np.mean(np.array(pooled[p][j]) > MARGIN) for j in range(3)] for p in range(PARTS)])
    stance_all = [np.concatenate([pooled[p][j] for p in range(PARTS)]) for j in range(3)]

    high = args.high
    result = {"what": "joint torque / stall while the feet are on the ground: walking stance and a four-foot squat",
              "weights": args.weights, "speed": args.speed, "episodes": args.episodes, "squat_low_m": args.low, "squat_high_m": high,
              "stance": {name: {"mean": float(np.mean(stance_all[j])), "p90": float(np.percentile(stance_all[j], 90)),
                                "share_above_0.8": float(np.mean(stance_all[j] > MARGIN)),
                                "mean_in_the_air": float(np.mean(airborne[j])), "share_above_0.8_in_the_air": float(np.mean(np.array(airborne[j]) > MARGIN))}
                         for j, name in enumerate(JOINTS)},
              "stance_by_tenth": {name: {"mean": mean[:, j].tolist(), "p90": high_tail[:, j].tolist(), "share_above_0.8": share[:, j].tolist()}
                                  for j, name in enumerate(JOINTS)},
              "squat": {}}
    traces = {}
    for period in (4.0, 2.0, 1.0):
        times, commanded, body_z, torque = squat(period, args.low, high)
        traces[period] = (times, commanded, body_z, torque)
        cycle = times >= 1.0 + period
        result["squat"][f"period_{period:g}_s"] = {
            name: {"mean": float(torque[cycle][:, :, j].mean()), "peak": float(torque[cycle][:, :, j].max()),
                   "share_above_0.8": float((torque[cycle][:, :, j] > MARGIN).mean())} for j, name in enumerate(JOINTS)}
        hold = times < 1.0
        result["squat"][f"period_{period:g}_s"]["hold_at_stance_height_knee_mean"] = float(torque[hold & (times > 0.5)][:, :, 2].mean())

    fig, axes = plt.subplots(3, 1, figsize=(9, 10))
    colours = (PURPLE, BLUE, ORANGE)
    time, commanded, body_z, torque = traces[2.0]
    axes[0].plot(time, commanded * 1000, color=INK, label="commanded body height (the four feet stay under the hips)")
    axes[0].set_ylabel("body height (mm)")
    axes[0].legend(fontsize=8)
    for j, name in enumerate(JOINTS):
        axes[1].plot(time, torque[:, 0, j], color=colours[j], lw=1.2, label=f"front-left {name}", **line_look(j, len(time), 3))
    axes[1].axhline(MARGIN, color=INK, ls=":", lw=1, label="reward margin 0.8")
    axes[1].set_ylabel("|torque| / stall (2 ms steps)")
    axes[1].set_xlabel("time (s), squat of 2 s period")
    axes[1].legend(fontsize=8, ncol=2)
    axes[1].set_ylim(0, 1.05)
    centres = (np.arange(PARTS) + 0.5) * 10
    for j, name in enumerate(JOINTS):
        axes[2].plot(centres, mean[:, j], color=colours[j], label=f"{name}, mean", **line_look(j, PARTS, 3))
        axes[2].plot(centres, high_tail[:, j], color=colours[j], ls="--", lw=0.9, alpha=0.7, label=f"{name}, 90th percentile")
    axes[2].axhline(MARGIN, color=INK, ls=":", lw=1)
    axes[2].set_xlabel("position in the stance (% from touchdown to lift-off), walking at 0.2 m/s")
    axes[2].set_ylabel("|torque| / stall, largest per 20 ms")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(fontsize=7, ncol=3, loc="lower center")
    for axis in axes:
        axis.grid(alpha=0.3)
    fig.tight_layout()
    png = results_path("gpusim", "foot_policy", "torque", f"torque_stance_and_squat_{args.name}.png")
    fig.savefig(png, dpi=130)
    write_result(results_path("gpusim", "foot_policy", "torque", f"torque_stance_and_squat_{args.name}.json"), result)
    print(png)
    for name in JOINTS:
        print("stance", name, {k: round(v, 3) for k, v in result["stance"][name].items()})
    for key, value in result["squat"].items():
        print(key, {n: ({k: round(v, 3) for k, v in d.items()} if isinstance(d, dict) else round(d, 3)) for n, d in value.items()})


if __name__ == "__main__":
    main()
