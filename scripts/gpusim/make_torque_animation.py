"""An animated isometric view of one episode with each leg segment coloured by the torque its joint is carrying.

The policy runs one held-out episode (seed 10000 by default) on the CPU LocomotionEnv, the reference environment (the GPU
environment keeps no body poses). Per control period the largest |torque| / stall of each joint over the period's physics
steps is kept. The upper leg (shoulder to knee) takes its hip joint's colour, the lower leg (knee to foot) its knee joint's,
and the dot at the shoulder the abduction joint's; a hollow foot is off the floor. The scale is 0 to 1 of stall: aqua is
light, orange is 0.8 (the reward's margin threshold) and near black is stall. The bars under the robot give all twelve values.

    uv run --extra sim python scripts/gpusim/make_torque_animation.py weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz --name level_seed0

Writes results/gpusim/foot_policy/torque/torque_animation_<name>.gif.
"""
import argparse

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, GREY, INK, ORANGE
from mojito.results import repo_path, results_path
from mojito.robot import body

MARGIN = 0.8
VIEW = (35.264, -45)  # the isometric angles of mojito/sim/gait_plots.py


def record(policy, seed, command):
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
        frames.append({"legs": env.physics.legs_world(), "origin": env.physics.origin(), "R": env.physics.body_rotation(),
                       "loads": env.physics.foot_loads(), "peaks": peaks / stall, "time": env.time})
    return frames, env


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--name", required=True)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--speed", type=float, default=0.2, help="commanded forward speed, m/s")
    parser.add_argument("--every", type=int, default=2, help="draw every n-th control period (50 per second)")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    from mojito.sim.gait_plots import _body_outline
    policy = MLPPolicy.load(repo_path(args.weights))
    frames, env = record(policy, args.seed, (args.speed, 0.0, 0.0))
    frames = frames[::args.every]
    cmap = LinearSegmentedColormap.from_list("torque", [(0.0, "#f1f6f6"), (0.5, AQUA), (0.8, ORANGE), (1.0, INK)])
    norm = Normalize(0.0, 1.0)
    fig = plt.figure(figsize=(6.4, 6.6))
    ax = fig.add_axes([0.0, 0.3, 0.92, 0.66], projection="3d")
    bars = fig.add_axes([0.1, 0.06, 0.8, 0.17])
    fig.colorbar(ScalarMappable(norm, cmap), ax=ax, shrink=0.5, pad=0.0, label="peak torque / stall")
    span = 0.3

    def draw(i):
        frame = frames[i]
        ax.clear()
        centre = frame["origin"][:2]
        ax.computed_zorder = False
        ax.set_proj_type("ortho")
        ax.view_init(elev=VIEW[0], azim=VIEW[1])
        ax.set_xlim(centre[0] - span, centre[0] + span)
        ax.set_ylim(centre[1] - span, centre[1] + span)
        ax.set_zlim(0, span)
        ax.set_box_aspect((1, 1, 0.5), zoom=1.3)
        ax.set_axis_off()
        for x in np.arange(np.floor((centre[0] - span) / 0.1), np.ceil((centre[0] + span) / 0.1) + 1) * 0.1:
            ax.plot([x, x], [centre[1] - span, centre[1] + span], [0, 0], color="#cccccc", lw=0.6, zorder=0)
        for y in np.arange(np.floor((centre[1] - span) / 0.1), np.ceil((centre[1] + span) / 0.1) + 1) * 0.1:
            ax.plot([centre[0] - span, centre[0] + span], [y, y], [0, 0], color="#cccccc", lw=0.6, zorder=0)
        ax.plot(*_body_outline(frame).T, color=INK, lw=3, zorder=2)
        for leg in range(4):
            shoulder, knee, foot = frame["legs"][leg]
            abduction, hip, knee_torque = frame["peaks"][3 * leg:3 * leg + 3]
            for start, end, value in ((shoulder, knee, hip), (knee, foot, knee_torque)):
                ax.add_collection3d(Line3DCollection([[start, end]], colors=[cmap(norm(value))], linewidths=5, zorder=3))
            ax.plot(*shoulder, "o", ms=8, color=cmap(norm(abduction)), mec=INK, zorder=3)
            down = frame["loads"][leg] > 0.5
            ax.plot(*foot, "o", ms=6, color=INK if down else "white", mec=INK, zorder=3)
            ax.plot([foot[0]], [foot[1]], [0.0], ".", ms=3, color=GREY, zorder=0)
            ax.text(*(shoulder + [0, 0, 0.025]), body.LEG_NAMES[leg], fontsize=7, color=INK, zorder=4)
        ax.set_title(f"{args.name}, commanded {args.speed:.2f} m/s, t = {frame['time']:.2f} s", fontsize=9, color=INK, y=0.95)
        bars.clear()
        bars.bar(range(12), frame["peaks"], color=[cmap(norm(v)) for v in frame["peaks"]], edgecolor=INK, linewidth=0.5)
        bars.axhline(MARGIN, color=ORANGE, lw=1, ls="--")
        bars.set_ylim(0, 1.05)
        bars.set_xticks(range(12), [f"{leg}\n{joint}" for leg in body.LEG_NAMES for joint in ("abd", "hip", "knee")], fontsize=5.5)
        bars.set_ylabel("of stall", fontsize=7)
        bars.tick_params(axis="y", labelsize=6)

    path = results_path("gpusim", "foot_policy", "torque", f"torque_animation_{args.name}.gif")
    FuncAnimation(fig, draw, frames=len(frames), interval=1000 * 0.02 * args.every).save(path, writer=PillowWriter(fps=int(round(50 / args.every))))
    print(path, len(frames), "frames")


if __name__ == "__main__":
    main()
