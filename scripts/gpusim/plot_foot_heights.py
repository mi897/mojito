"""Gait picture: the height of each foot target over time, for several saved policies side by side, on the CPU LocomotionEnv.

Every policy walks the same episode (the nominal robot, one command) in its own action mode and IK. What is drawn is what
the policy asks of each foot: the target's height above that foot's standing position, after the scripted trot and the
policy's offsets (residual) or as the policy places it (absolute). It is the command, not where the foot went.

    uv run --extra sim python scripts/gpusim/plot_foot_heights.py \
        expert=weights/locomotion_policy_ppo_gpu_margin_seed0.npz imitation=weights/locomotion_policy_foot_imitation_seed0.npz

Writes results/gpusim/foot_policy/gait/<name>.json (heights, and per leg their peak, mean and range from --plot-from on) and
.png; --no-plot writes the JSON alone, for any number of policies.
"""
import argparse

import matplotlib
import numpy as np

from mojito.locomotion.env import CONTROL_PERIOD, LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, BLUE, ORANGE, PURPLE, line_look, panel_style
from mojito.results import relative_to_root, repo_path, results_path, write_result

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LEG_NAMES = ("front left", "front right", "rear left", "rear right")
COLOURS = (BLUE, ORANGE, AQUA, PURPLE)
DASHES = ("-", "--", ":", "-.")  # the lines of policies that agree lie on one another


def foot_heights_mm(policy, command, seed: int, seconds: float) -> np.ndarray:
    """(steps, 4) height of each foot target above its standing position, mm, over the first `seconds` s of the episode."""
    env = LocomotionEnv(config_for(policy))
    observation = env.reset(seed, command=command, randomise=False)
    heights = []
    for _ in range(int(round(seconds / CONTROL_PERIOD))):
        observation, _, done, info = env.step(policy.act(observation))
        heights.append(1000.0 * (info["feet_target"][:, 2] - env.home[:, 2]))
        if done:
            break
    return np.array(heights)


def plot(heights: dict, path: str, start: float):
    """One panel per leg, one line per policy, from `start` s on (before it the gait is still blending in)."""
    plt.rcParams.update(panel_style(font_size=10, title_size=11, line_width=1.8))
    figure, axes = plt.subplots(4, 1, figsize=(8, 7), sharex=True, sharey=True)
    for index, (name, values) in enumerate(heights.items()):
        times = CONTROL_PERIOD * np.arange(1, len(values) + 1)
        shown = times >= start
        for leg, axis in enumerate(axes):
            look = {**line_look(index, int(shown.sum()), len(heights)), "linestyle": DASHES[index]}
            axis.plot(times[shown], values[shown, leg], color=COLOURS[index], ms=4.5, label=name, **look)
    for leg, axis in enumerate(axes):
        axis.set(title=LEG_NAMES[leg], ylabel="height (mm)")
    axes[-1].set_xlabel("time (s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, handlelength=3.5)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="label=weights.npz, at most four unless --no-plot")
    parser.add_argument("--no-plot", action="store_true", help="write the JSON only")
    parser.add_argument("--command", type=float, nargs=3, default=(0.15, 0.0, 0.0), help="vx, vy (m/s), yaw rate (rad/s)")
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--seconds", type=float, default=5.4)
    parser.add_argument("--plot-from", type=float, default=2.0, help="s; the figure starts here, the JSON holds everything")
    parser.add_argument("--name", default="foot_heights", help="file name (without ending) in results/gpusim/foot_policy/gait/")
    args = parser.parse_args()
    if len(args.policies) > len(COLOURS) and not args.no_plot:
        raise SystemExit(f"at most {len(COLOURS)} policies")
    weights = dict(entry.split("=", 1) for entry in args.policies)
    heights = {name: foot_heights_mm(MLPPolicy.load(repo_path(path)), tuple(args.command), args.seed, args.seconds)
               for name, path in weights.items()}
    after = int(round(args.plot_from / CONTROL_PERIOD))
    out = results_path("gpusim", "foot_policy", "gait", f"{args.name}.json")
    write_result(out, {
        "what": "Height of each foot target above its standing position over one episode on the nominal robot (the command to "
                "the leg, not the foot's measured position)",
        "weights": {name: relative_to_root(repo_path(path)) for name, path in weights.items()}, "command": list(args.command),
        "seed": args.seed, "control_period_s": CONTROL_PERIOD, "legs": LEG_NAMES, "summary_from_s": args.plot_from,
        "peak_height_mm": {name: values[after:].max(axis=0).tolist() for name, values in heights.items()},
        "mean_height_mm": {name: values[after:].mean(axis=0).tolist() for name, values in heights.items()},
        "range_mm": {name: np.ptp(values[after:], axis=0).tolist() for name, values in heights.items()},
        "height_mm": {name: np.round(values, 3).tolist() for name, values in heights.items()}})
    if not args.no_plot:
        plot(heights, out.replace(".json", ".png"), args.plot_from)
    for name, values in heights.items():
        print(f"{name}: peak foot height {np.round(values[after:].max(axis=0), 1).tolist()} mm")
    print(out)


if __name__ == "__main__":
    main()
