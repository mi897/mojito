"""Error maps of a planar arm's network over training: where in the workspace the tip misses, one saved checkpoint at a time.

    uv run --extra sim python scripts/learning/make_error_map_video.py --limb arm_two_link                 # GIF
    uv run --extra sim python scripts/learning/make_error_map_video.py --limb arm_two_link --format mp4
    uv run --extra sim python scripts/learning/make_error_map_video.py --limb arm_two_link --format png    # the checkpoint-ladder rungs side by side

Needs weights/checkpoints/<limb>/, results/learning/limbs/<limb>_training_log.json and, for png, checkpoint_ladder.json.
For every reachable cell of a grid over the x-z plane (mojito.learning.error_map) the network at the checkpoint is asked for joint
angles, and the map shows the distance between where those angles put the tip and the cell centre, on one logarithmic colour scale
for all checkpoints. Right of the map (gif, mp4): the median tip error on unseen poses as logged at training time. The map's own median
(over grid cells, which weights the workspace evenly, unlike the logged poses, which are sampled in joint space) is printed on the map
and differs from the logged one.

Writes results/learning/limbs/error_map_<limb>.gif|mp4 or error_map_ladder_<limb>.png. Pure geometry: no physics, nominal link lengths only.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

from mojito.learning.backend import load_model
from mojito.learning.error_map import reachable_grid, tip_error_mm
from mojito.palette import BLUE, LABEL_INK, ORANGE, line_look, panel_style
from mojito.results import repo_path, results_path

PLANAR_ARMS = ["arm_two_link", "arm_three_link", "arm_four_link", "arm_unequal_links"]
LOWEST_MM, HIGHEST_MM = 0.05, 300.0  # colour scale, shared by every checkpoint
COLOUR_MAP = "magma_r"  # light = small error, dark = large


def error_map(limb_name, checkpoint, targets, reachable):
    """Tip error in mm at every grid cell for one checkpoint; NaN where the arm cannot reach."""
    network = load_model(repo_path("weights", "checkpoints", limb_name, checkpoint), backend="numpy")
    limb, lengths = network.config, network.config.nominal
    errors = np.full(reachable.shape, np.nan)
    cells = targets[reachable]
    errors[reachable] = tip_error_mm(limb, lengths, network.predict(cells, lengths), cells)
    return errors


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limb", required=True, choices=PLANAR_ARMS)
    ap.add_argument("--format", choices=["gif", "mp4", "png"], default="gif")
    ap.add_argument("--frames-per-checkpoint", type=int, default=6)
    ap.add_argument("--frames-per-second", type=int, default=12)
    ap.add_argument("--cells", type=int, default=60)
    args = ap.parse_args()

    with open(results_path("learning", "limbs", f"{args.limb}_training_log.json")) as handle:
        log = json.load(handle)["log"]
    saved = [row for row in log if "checkpoint" in row]
    reference = load_model(repo_path("weights", "limbs", f"{args.limb}.npz"), backend="numpy")
    x_edges, z_edges, targets, reachable = reachable_grid(reference.config, reference.config.nominal, cells=args.cells)
    extent = [x_edges[0] * 1000, x_edges[-1] * 1000, z_edges[0] * 1000, z_edges[-1] * 1000]
    norm = LogNorm(vmin=LOWEST_MM, vmax=HIGHEST_MM)
    plt.rcParams.update(panel_style(font_size=10, title_size=12, line_width=1.8))

    def draw_map(axes, errors):
        image = axes.imshow(np.ma.masked_invalid(errors), origin="lower", extent=extent, cmap=COLOUR_MAP, norm=norm, interpolation="nearest")
        axes.set_aspect("equal"); axes.grid(False)
        axes.set_xticks([]); axes.set_yticks([])
        axes.plot([0], [0], "o", color=BLUE, ms=7)  # the shoulder
        return image

    if args.format == "png":
        with open(results_path("learning", "limbs", "checkpoint_ladder.json")) as handle:
            rungs = [rung for rung in json.load(handle)["limbs"][args.limb]["rungs"] if rung["step"] is not None]
        figure, all_axes = plt.subplots(1, len(rungs), figsize=(2.6 * len(rungs) + 0.8, 3.6), squeeze=False)
        for axes, rung in zip(all_axes[0], rungs):
            errors = error_map(args.limb, rung["checkpoint"], targets, reachable)
            image = draw_map(axes, errors)
            axes.set_title(f"step {rung['step']}", fontsize=10)
            axes.set_xlabel(f"logged median {rung['median_mm']:.2f} mm\nmap median {np.nanmedian(errors):.2f} mm", fontsize=8, color=LABEL_INK)
        figure.suptitle(f"{args.limb}: tip error over the workspace at each rung of the checkpoint ladder (first checkpoint at or below each level)", x=0.01, ha="left", fontsize=10)
        figure.colorbar(image, ax=all_axes[0].tolist(), label="tip error (mm)", shrink=0.8)
        path = results_path("learning", "limbs", f"error_map_ladder_{args.limb}.png")
        figure.savefig(path, dpi=110, bbox_inches="tight")
        print(path)
        return

    maps = [error_map(args.limb, row["checkpoint"], targets, reachable) for row in saved]
    steps = np.array([row["step"] for row in log])
    medians = np.array([row["median_mm"] for row in log])

    figure, (map_axes, curve_axes) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    image = draw_map(map_axes, maps[0])
    map_axes.set_title(f"{args.limb}: tip error by target")
    figure.colorbar(image, ax=map_axes, label="tip error (mm)", shrink=0.8)
    map_axes.set_xlabel("step 00000\nmap median 000.00 mm", color=LABEL_INK)  # two lines, so the layout leaves room below the map
    curve_axes.set_xscale("log"); curve_axes.set_yscale("log")
    curve_axes.set_xlim(steps.min(), steps.max() * 1.1)
    curve_axes.set_ylim(medians.min() * 0.7, medians.max() * 1.5)
    curve_axes.set_xlabel("training step")
    curve_axes.set_ylabel("median tip error on unseen poses (mm)")
    curve_axes.set_title("loss: tip error by forward kinematics")
    curve_line, = curve_axes.plot([], [], color=BLUE, **line_look(0, len(log), 1))
    curve_dot, = curve_axes.plot([], [], "o", color=ORANGE, ms=9, mfc="none", mew=2)
    figure.tight_layout()

    def draw(frame):
        checkpoint = frame // args.frames_per_checkpoint
        row = saved[checkpoint]
        image.set_data(np.ma.masked_invalid(maps[checkpoint]))
        map_axes.set_xlabel(f"step {row['step']}\nmap median {np.nanmedian(maps[checkpoint]):.2f} mm", color=LABEL_INK)
        seen = steps <= row["step"]
        curve_line.set_data(steps[seen], medians[seen])
        curve_dot.set_data([row["step"]], [row["median_mm"]])
        return image, curve_line, curve_dot

    total_frames = len(saved) * args.frames_per_checkpoint
    animation = FuncAnimation(figure, draw, frames=total_frames, blit=False)
    path = results_path("learning", "limbs", f"error_map_{args.limb}.{args.format}")
    writer = PillowWriter(fps=args.frames_per_second) if args.format == "gif" else FFMpegWriter(fps=args.frames_per_second)
    animation.save(path, writer=writer, dpi=80 if args.format == "gif" else 120)
    print(f"{path}: {len(saved)} checkpoints, {total_frames} frames, {total_frames / args.frames_per_second:.0f} s")


if __name__ == "__main__":
    main()
