"""Foot height and joint torque against time for one leg, and the torque over the swing, for a saved policy.

One held-out-style episode runs on the CPU LocomotionEnv. Per control period (20 ms) it keeps, for every leg, the foot height
relative to the leg's origin (the shoulder), measured along the body's up axis, the largest |torque| / stall of each joint over the
period, and whether the foot touches the floor (load above 0.5 N). The top panel is the foot height of one leg with a marker on
every period the foot is on the ground; the middle panel the hip and knee torque of that leg. The bottom panel pools every leg of
every episode (steady state, from 1 s): each swing (from lift-off to the next touchdown) is cut into ten equal parts and the mean
and 90th percentile of the largest joint torque in each part are drawn.

    uv run --extra sim python scripts/gpusim/plot_torque_against_time.py weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz --name level_seed0

Writes results/gpusim/foot_policy/torque/torque_against_time_<name>.{png,json}.
"""
import argparse

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, BLUE, INK, ORANGE, PURPLE
from mojito.results import repo_path, results_path, write_result
from mojito.robot import body

MARGIN = 0.8
STEADY_FROM = 1.0
SWING_PARTS = 10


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
    rows, done = [], False
    while not done:
        peaks[:] = 0.0
        observation, _, done, _ = env.step(policy.act(observation))
        legs = env.physics.legs_world()  # (4, 3 points, 3): shoulder, knee, foot
        up = env.physics.body_rotation()[:, 2]  # body up axis in the world
        height = (legs[:, 2] - legs[:, 0]) @ up
        rows.append((env.time, height, env.physics.foot_loads() > 0.5, peaks.copy() / stall))
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]),
            np.array([r[2] for r in rows]), np.array([r[3] for r in rows]))


def swing_profile(times, contact, peaks):
    """Largest joint torque of the leg in each tenth of its swings: list over parts of the pooled values."""
    pooled = [[] for _ in range(SWING_PARTS)]
    for leg in range(4):
        worst = peaks[:, 3 * leg:3 * leg + 3].max(axis=1)
        on = contact[:, leg]
        lift = np.flatnonzero(on[:-1] & ~on[1:]) + 1
        for start in lift:
            end = start
            while end < len(on) and not on[end]:
                end += 1
            if end >= len(on) or end - start < SWING_PARTS or times[start] < STEADY_FROM:
                continue
            for part, chunk in enumerate(np.array_split(worst[start:end], SWING_PARTS)):
                pooled[part].extend(chunk.tolist())
    return pooled


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--name", required=True)
    parser.add_argument("--leg", default="FL", choices=body.LEG_NAMES)
    parser.add_argument("--speed", type=float, default=0.2, help="commanded forward speed, m/s")
    parser.add_argument("--first-seed", type=int, default=10_000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--window", type=float, nargs=2, default=(2.0, 4.0), help="seconds shown in the time panels")
    args = parser.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from mojito import palette
    policy = MLPPolicy.load(repo_path(args.weights))
    leg = body.LEG_NAMES.index(args.leg)
    pooled = [[] for _ in range(SWING_PARTS)]
    shown = None
    for episode in range(args.episodes):
        times, height, contact, peaks = record(policy, args.first_seed + episode, (args.speed, 0.0, 0.0))
        if shown is None:
            shown = (times, height, contact, peaks)
        for part, values in enumerate(swing_profile(times, contact, peaks)):
            pooled[part].extend(values)
    times, height, contact, peaks = shown
    inside = (times >= args.window[0]) & (times <= args.window[1])
    t, h, on = times[inside], height[inside, leg] * 1000, contact[inside, leg]

    fig, axes = plt.subplots(3, 1, figsize=(9, 9.5))
    top, middle, bottom = axes
    top.plot(t, h, color=INK, lw=1.2, label="foot height above the shoulder (negative = below)")
    top.plot(t[on], h[on], "s", color=INK, ms=5, label="foot on the ground")
    top.plot(t[~on], h[~on], "o", mfc="white", mec=INK, ms=4, label="foot in the air")
    top.set_ylabel(f"{args.leg} foot height relative\nto its leg origin (mm)")
    top.legend(fontsize=8, loc="upper right")
    for name, column, colour, index in (("hip", 1, BLUE, 0), ("knee", 2, ORANGE, 1), ("abduction", 0, PURPLE, 2)):
        middle.plot(t, peaks[inside, 3 * leg + column], color=colour, lw=1.2, **palette.line_look(index, int(inside.sum()), 3), label=f"{name} torque / stall")
    middle.axhline(MARGIN, color=INK, ls=":", lw=1, label="reward margin 0.8")
    for start, end in zip(t[on & np.r_[True, ~on[:-1]]], t[on & np.r_[~on[1:], True]]):
        middle.axvspan(start, end, color="#e6e6e6", zorder=0)
    middle.plot(t[on], np.full(on.sum(), 1.0), "s", color=INK, ms=3, label="foot on the ground (grey bands)")
    middle.set_ylabel(f"{args.leg} largest |torque| / stall\nin each 20 ms period")
    middle.set_xlabel("time (s)")
    middle.set_ylim(0, 1.1)
    middle.legend(fontsize=8, loc="upper right", ncol=2)
    for axis in (top, middle):
        axis.set_xlim(*args.window)
        axis.grid(alpha=0.3)

    centres = (np.arange(SWING_PARTS) + 0.5) / SWING_PARTS * 100
    mean = np.array([np.mean(v) for v in pooled])
    high = np.array([np.percentile(v, 90) for v in pooled])
    share = np.array([np.mean(np.array(v) > MARGIN) for v in pooled])
    bottom.plot(centres, mean, color=BLUE, marker="o", label="mean of the leg's largest joint torque")
    bottom.plot(centres, high, color=ORANGE, marker="^", ls="--", label="90th percentile")
    bottom.plot(centres, share, color=AQUA, marker="s", ls=":", label="share of periods above 0.8")
    bottom.axhline(MARGIN, color=INK, ls=":", lw=1)
    bottom.set_xlabel("position in the swing (% from lift-off to touchdown)")
    bottom.set_ylabel("largest joint torque / stall")
    bottom.set_ylim(0, 1.1)
    bottom.legend(fontsize=8, loc="lower center", ncol=3)
    bottom.grid(alpha=0.3)
    swings = len(pooled[0])
    bottom.set_title(f"All four legs, {args.episodes} episodes, steady state; {swings} swing periods in the first tenth", fontsize=9, color=INK)
    fig.tight_layout()
    png = results_path("gpusim", "foot_policy", "torque", f"torque_against_time_{args.name}.png")
    fig.savefig(png, dpi=130)
    write_result(results_path("gpusim", "foot_policy", "torque", f"torque_against_time_{args.name}.json"), {
        "what": "swing profile of the largest joint torque / stall", "weights": args.weights, "speed": args.speed,
        "first_seed": args.first_seed, "episodes": args.episodes, "swing_parts": SWING_PARTS,
        "mean": mean.tolist(), "p90": high.tolist(), "share_above_0.8": share.tolist(),
        "samples_per_part": [len(v) for v in pooled]})
    print(png)
    for c, m, p, s in zip(centres, mean, high, share):
        print(f"{c:5.0f}%  mean {m:.3f}  p90 {p:.3f}  above 0.8 {s:.3f}")


if __name__ == "__main__":
    main()
