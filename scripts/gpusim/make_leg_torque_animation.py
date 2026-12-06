"""One leg animated side-on with its segments coloured by torque, beside the torque against time.

The policy runs one episode on the CPU LocomotionEnv. The leg (front-left by default) is drawn in the body frame seen from the
side (x forward, z up, origin at the shoulder), so the picture shows the leg's own range of motion whatever the body does. The
upper leg takes the hip joint's colour and the lower leg the knee joint's (largest |torque| / stall over each 20 ms period), the
shoulder dot the abduction joint's. Faint line: the path of the foot over the whole window; filled foot: on the floor (load above
0.5 N), hollow: in the air. Scale as in make_torque_animation: aqua light, orange 0.8 (the reward's margin), near black stall.
The panel below plots hip, knee and abduction torque against time with a cursor and the periods on the ground shaded.

    uv run --extra sim python scripts/gpusim/make_leg_torque_animation.py weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz --name level_seed0

Writes results/gpusim/foot_policy/torque/leg_torque_animation_<name>.gif (plays at half speed: 25 frames per second of 50 periods per second).
"""
import argparse

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, BLUE, GREY, INK, ORANGE, PURPLE
from mojito.results import repo_path, results_path
from mojito.robot import body

MARGIN = 0.8


def record(policy, seed, command, leg):
    env = LocomotionEnv(config_for(policy))
    observation = env.reset(seed, command=command)
    stall = env.servo.params.stall_torque
    peaks = np.zeros(12)
    original = env._physics_step

    def recording_step(joint_targets):
        original(joint_targets)
        np.maximum(peaks, np.abs(env.last_torques), out=peaks)

    env._physics_step = recording_step
    frames, done = [], False
    while not done:
        peaks[:] = 0.0
        observation, _, done, _ = env.step(policy.act(observation))
        legs = env.physics.legs_world()[leg]
        in_body = (legs - legs[0]) @ env.physics.body_rotation()  # rows R^T (p - shoulder): x forward, y left, z up
        frames.append({"points": in_body, "on": bool(env.physics.foot_loads()[leg] > 0.5),
                       "peaks": peaks[3 * leg:3 * leg + 3] / stall, "time": env.time})
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--name", required=True)
    parser.add_argument("--leg", default="FL", choices=body.LEG_NAMES)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--speed", type=float, default=0.2, help="commanded forward speed, m/s")
    parser.add_argument("--window", type=float, nargs=2, default=(2.0, 4.0))
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    policy = MLPPolicy.load(repo_path(args.weights))
    frames = record(policy, args.seed, (args.speed, 0.0, 0.0), body.LEG_NAMES.index(args.leg))
    frames = [f for f in frames if args.window[0] <= f["time"] <= args.window[1]]
    times = np.array([f["time"] for f in frames])
    peaks = np.array([f["peaks"] for f in frames])
    on = np.array([f["on"] for f in frames])
    points = np.array([f["points"] for f in frames]) * 1000  # mm
    path = points[:, 2, [0, 2]]
    low, high = points[:, :, [0, 2]].min(axis=(0, 1)), points[:, :, [0, 2]].max(axis=(0, 1))
    cmap = LinearSegmentedColormap.from_list("torque", [(0.0, "#f1f6f6"), (0.5, AQUA), (0.8, ORANGE), (1.0, INK)])
    norm = Normalize(0.0, 1.0)

    fig = plt.figure(figsize=(7, 8.6))
    side = fig.add_axes([0.1, 0.36, 0.72, 0.6])
    series = fig.add_axes([0.1, 0.07, 0.72, 0.22])
    bar = fig.add_axes([0.86, 0.36, 0.025, 0.6])
    fig.colorbar(ScalarMappable(norm, cmap), cax=bar, label="peak torque / stall")
    bar.axhline(MARGIN, color=INK, lw=1, ls="--")

    series.plot(times, peaks[:, 1], color=BLUE, lw=1.2, marker="^", markevery=(0, 6), label="hip")
    series.plot(times, peaks[:, 2], color=ORANGE, lw=1.2, marker="s", markevery=(3, 6), label="knee")
    series.plot(times, peaks[:, 0], color=PURPLE, lw=1.0, marker="o", markevery=(1, 6), label="abduction")
    series.axhline(MARGIN, color=INK, ls=":", lw=1)
    starts = times[on & np.r_[True, ~on[:-1]]]
    ends = times[on & np.r_[~on[1:], True]]
    for start, end in zip(starts, ends):
        series.axvspan(start, end, color="#e6e6e6", zorder=0)
    series.set_xlim(*args.window)
    series.set_ylim(0, 1.05)
    series.set_xlabel("time (s); grey = foot on the floor")
    series.set_ylabel("|torque| / stall")
    series.legend(fontsize=7, ncol=3, loc="upper right")
    cursor = series.axvline(times[0], color=INK, lw=1)

    def draw(i):
        side.clear()
        side.plot(path[:, 0], path[:, 1], color=GREY, lw=0.8, alpha=0.6, zorder=1)
        shoulder, knee, foot = points[i]
        for start, end, value in ((shoulder, knee, peaks[i, 1]), (knee, foot, peaks[i, 2])):
            side.add_collection(LineCollection([[start[[0, 2]], end[[0, 2]]]], colors=[cmap(norm(value))], linewidths=9, capstyle="round", zorder=3))
            side.add_collection(LineCollection([[start[[0, 2]], end[[0, 2]]]], colors=[INK], linewidths=11, capstyle="round", zorder=2))
        side.plot(*shoulder[[0, 2]], "o", ms=14, color=cmap(norm(peaks[i, 0])), mec=INK, zorder=4)
        side.plot(*knee[[0, 2]], "o", ms=6, color="white", mec=INK, zorder=4)
        side.plot(*foot[[0, 2]], "o", ms=9, color=INK if on[i] else "white", mec=INK, zorder=4)
        side.set_xlim(low[0] - 15, high[0] + 15)
        side.set_ylim(low[1] - 15, high[1] + 25)
        side.set_aspect("equal")
        side.set_xlabel("forward (mm), body frame")
        side.set_ylabel("up (mm), shoulder = 0")
        side.set_title(f"{args.leg} leg, side view, commanded {args.speed:.2f} m/s, t = {times[i]:.2f} s   "
                       f"hip {peaks[i, 1]:.2f}  knee {peaks[i, 2]:.2f}  abduction {peaks[i, 0]:.2f}", fontsize=8, color=INK)
        side.text(low[0] - 10, high[1] + 8, "foot filled = on the floor, hollow = in the air; grey line = foot path", fontsize=7, color=INK)
        cursor.set_xdata([times[i], times[i]])

    out = results_path("gpusim", "foot_policy", "torque", f"leg_torque_animation_{args.name}.gif")
    FuncAnimation(fig, draw, frames=len(frames), interval=40).save(out, writer=PillowWriter(fps=25))
    print(out, len(frames), "frames")


if __name__ == "__main__":
    main()
