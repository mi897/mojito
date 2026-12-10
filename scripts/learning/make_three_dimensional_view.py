"""Training in 3D for the limbs that do not move in a plane: the turret arm and the quadruped leg.

    uv run --extra sim python scripts/learning/make_three_dimensional_view.py --limb arm_turret --view limb
    uv run --extra sim python scripts/learning/make_three_dimensional_view.py --limb leg_three_joint --view error_map
    uv run --extra sim python scripts/learning/make_three_dimensional_view.py --limb leg_three_joint --view error_map --format png
    (add --format mp4 for video)

--view limb:       the limb drawn in 3D following a target along a closed tip path, one saved checkpoint at a time, next to the loss
                   curve (as scripts/learning/make_training_video.py does for planar arms).
--view error_map:  two slices through the workspace, a side view (x-z plane) and a top view (x-y plane), each coloured by the tip error
                   of the network at the checkpoint, next to the loss curve. --format png draws the checkpoint-ladder rungs instead.

Needs weights/checkpoints/<limb>/ and results/learning/limbs/<limb>_training_log.json (scripts/learning/train_limb_configurations.py), and
checkpoint_ladder.json for the png. Writes results/learning/limbs/three_dimensional_<view>_<limb>.gif|mp4|png.
Pure geometry: no physics, nominal link lengths only. A slice shows the workspace at one height or one side offset, not the whole volume
(see mojito.learning.error_map.reachable_slice). The leg here is the built-in leg in its own frame (x forward, y lateral, z up), placeholder dimensions.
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
from mojito.learning.error_map import SLICE_AXES, reachable_slice, tip_error_mm
from mojito.learning.limb_drawing import joint_positions
from mojito.learning.reachable_path import reachable_path
from mojito.palette import BLUE, LABEL_INK, ORANGE, line_look, panel_style
from mojito.results import repo_path, results_path

LIMBS = ["arm_turret", "leg_three_joint"]
LOWEST_MM, HIGHEST_MM = 0.05, 300.0  # colour scale shared by every checkpoint
COLOUR_MAP = "magma_r"  # light = small error, dark = large
AXIS_NAMES = "xyz"


def load_checkpoint(limb_name, checkpoint):
    return load_model(repo_path("weights", "checkpoints", limb_name, checkpoint), backend="numpy")


def slice_error(limb_name, checkpoint, targets, reachable):
    """Tip error in mm at every reachable cell of one slice for one checkpoint; NaN elsewhere."""
    network = load_checkpoint(limb_name, checkpoint)
    limb, lengths = network.config, network.config.nominal
    errors = np.full(reachable.shape, np.nan)
    cells = targets[reachable]
    errors[reachable] = tip_error_mm(limb, lengths, network.predict(cells, lengths), cells)
    return errors


def loss_curve(axes, log):
    steps = np.array([row["step"] for row in log])
    medians = np.array([row["median_mm"] for row in log])
    axes.set_xscale("log"); axes.set_yscale("log")
    axes.set_xlim(steps.min(), steps.max() * 1.1)
    axes.set_ylim(medians.min() * 0.7, medians.max() * 1.5)
    axes.set_xlabel("training step")
    axes.set_ylabel("median tip error on unseen poses (mm)")
    axes.set_title("loss: tip error by forward kinematics")
    line, = axes.plot([], [], color=BLUE, **line_look(0, len(log), 1))
    dot, = axes.plot([], [], "o", color=ORANGE, ms=9, mfc="none", mew=2)

    def update(row):
        seen = steps <= row["step"]
        line.set_data(steps[seen], medians[seen])
        dot.set_data([row["step"]], [row["median_mm"]])

    return update, (line, dot)


def save(animation, path, args, frames):
    writer = PillowWriter(fps=args.frames_per_second) if args.format == "gif" else FFMpegWriter(fps=args.frames_per_second)
    animation.save(path, writer=writer, dpi=80 if args.format == "gif" else 120)
    print(f"{path}: {frames} frames, {frames / args.frames_per_second:.0f} s")


def limb_view(args, log, saved):
    shapes, errors_mm = [], []
    for row in saved:
        network = load_checkpoint(args.limb, row["checkpoint"])
        limb, lengths = network.config, network.config.nominal
        _, path_tips = reachable_path(limb, lengths, args.path_points)
        shapes.append(joint_positions(limb, network.predict(path_tips, lengths), lengths) * 1000)
        errors_mm.append(np.linalg.norm(shapes[-1][:, -1] - path_tips * 1000, axis=1))
    target_mm = path_tips * 1000
    everything = np.concatenate([shape.reshape(-1, 3) for shape in shapes] + [target_mm])
    centre, half = (everything.max(axis=0) + everything.min(axis=0)) / 2, np.ptp(everything, axis=0).max() / 2 * 1.05

    plt.rcParams.update(panel_style(font_size=10, title_size=12, line_width=1.8))
    figure = plt.figure(figsize=(10, 4.8))
    scene = figure.add_subplot(1, 2, 1, projection="3d")
    curve_axes = figure.add_subplot(1, 2, 2)
    scene.plot(target_mm[:, 0], target_mm[:, 1], target_mm[:, 2], color=ORANGE, lw=1.4, ls=(0, (4, 3)), label="target path")
    limb_line, = scene.plot([], [], [], color=BLUE, lw=4, marker="o", ms=6, solid_capstyle="round", label="limb from the network")
    target_dot, = scene.plot([], [], [], "o", color=ORANGE, ms=11, mfc="none", mew=2, label="target")
    scene.set_xlim(centre[0] - half, centre[0] + half); scene.set_ylim(centre[1] - half, centre[1] + half); scene.set_zlim(centre[2] - half, centre[2] + half)
    scene.set_box_aspect((1, 1, 1))
    scene.view_init(elev=22, azim=-58)
    scene.set_xlabel("x (mm)"); scene.set_ylabel("y (mm)"); scene.set_zlabel("z (mm)")
    scene.set_title(f"{args.limb}: network at each checkpoint")
    figure.legend(*scene.get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3, fontsize=8, frameon=False, handlelength=1.5, columnspacing=1.0)
    readout = figure.text(0.04, 0.075, "", fontsize=10, color=LABEL_INK)
    update_curve, curve_artists = loss_curve(curve_axes, log)
    figure.tight_layout(rect=(0, 0.12, 1, 1))

    def draw(frame):
        checkpoint = frame // args.frames_per_checkpoint
        index = frame % args.path_points
        shape = shapes[checkpoint]
        limb_line.set_data_3d(shape[index, :, 0], shape[index, :, 1], shape[index, :, 2])
        target_dot.set_data_3d([target_mm[index, 0]], [target_mm[index, 1]], [target_mm[index, 2]])
        row = saved[checkpoint]
        readout.set_text(f"step {row['step']}   tip off target by {errors_mm[checkpoint][index]:.2f} mm now")
        scene.view_init(elev=22, azim=-58 + 0.5 * frame)  # a slow turn, so the third dimension is visible
        update_curve(row)
        return (limb_line, target_dot, readout, *curve_artists)

    frames = len(saved) * args.frames_per_checkpoint
    path = results_path("learning", "limbs", f"three_dimensional_limb_{args.limb}.{args.format}")
    save(FuncAnimation(figure, draw, frames=frames, blit=False), path, args, frames)
    plt.close(figure)


def error_map_view(args, log, saved):
    reference = load_model(repo_path("weights", "limbs", f"{args.limb}.npz"), backend="numpy")
    slices = {plane: reachable_slice(reference.config, reference.config.nominal, plane, cells=args.cells) for plane in SLICE_AXES}
    norm = LogNorm(vmin=LOWEST_MM, vmax=HIGHEST_MM)
    plt.rcParams.update(panel_style(font_size=10, title_size=12, line_width=1.8))

    def draw_slice(axes, plane, errors, titled=True):
        first_edges, second_edges, _, _, held_value = slices[plane]
        first, second, held = SLICE_AXES[plane]
        extent = [first_edges[0] * 1000, first_edges[-1] * 1000, second_edges[0] * 1000, second_edges[-1] * 1000]
        image = axes.imshow(np.ma.masked_invalid(errors), origin="lower", extent=extent, cmap=COLOUR_MAP, norm=norm, interpolation="nearest")
        axes.set_aspect("equal"); axes.grid(False)
        axes.set_xticks([]); axes.set_yticks([])
        axes.plot([0], [0], "o", color=BLUE, ms=6)  # the limb's base
        label = f"{plane} slice ({AXIS_NAMES[held]} = {held_value * 1000:.0f} mm)"
        axes.set_title(label, fontsize=10) if titled else axes.set_ylabel(label, fontsize=8, color=LABEL_INK)
        return image

    def maps_at(checkpoint):
        return {plane: slice_error(args.limb, checkpoint, slices[plane][2], slices[plane][3]) for plane in slices}

    def median_of(maps):
        return np.nanmedian(np.concatenate([errors[~np.isnan(errors)] for errors in maps.values()]))

    if args.format == "png":
        with open(results_path("learning", "limbs", "checkpoint_ladder.json")) as handle:
            rungs = [rung for rung in json.load(handle)["limbs"][args.limb]["rungs"] if rung["step"] is not None]
        figure, all_axes = plt.subplots(2, len(rungs), figsize=(2.4 * len(rungs) + 0.8, 5.6), squeeze=False)
        for column, rung in enumerate(rungs):
            maps = maps_at(rung["checkpoint"])
            for row_index, plane in enumerate(("side", "top")):
                image = draw_slice(all_axes[row_index, column], plane, maps[plane], titled=False)
                if column > 0:
                    all_axes[row_index, column].set_ylabel("")
            all_axes[0, column].set_title(f"step {rung['step']}", fontsize=10)
            all_axes[1, column].set_xlabel(f"logged median {rung['median_mm']:.2f} mm\nslice median {median_of(maps):.2f} mm", fontsize=8, color=LABEL_INK)
        figure.suptitle(f"{args.limb}: tip error over two slices of the workspace at each rung of the checkpoint ladder", x=0.01, ha="left", fontsize=10)
        figure.colorbar(image, ax=all_axes.ravel().tolist(), label="tip error (mm)", shrink=0.8)
        path = results_path("learning", "limbs", f"three_dimensional_error_map_ladder_{args.limb}.png")
        figure.savefig(path, dpi=110, bbox_inches="tight")
        print(path)
        return

    all_maps = [maps_at(row["checkpoint"]) for row in saved]
    figure = plt.figure(figsize=(11, 4.8))
    grid = figure.add_gridspec(1, 3, width_ratios=[1, 1, 1.4])
    side_axes, top_axes, curve_axes = (figure.add_subplot(grid[0, column]) for column in range(3))
    images = {"side": draw_slice(side_axes, "side", all_maps[0]["side"]), "top": draw_slice(top_axes, "top", all_maps[0]["top"])}
    figure.colorbar(images["top"], ax=[side_axes, top_axes], label="tip error (mm)", location="bottom", shrink=0.8, pad=0.12)
    update_curve, curve_artists = loss_curve(curve_axes, log)
    figure.suptitle(f"{args.limb}: tip error by target", x=0.01, ha="left", fontsize=11)

    def draw(frame):
        checkpoint = frame // args.frames_per_checkpoint
        row = saved[checkpoint]
        for plane, image in images.items():
            image.set_data(np.ma.masked_invalid(all_maps[checkpoint][plane]))
        top_axes.set_xlabel(f"step {row['step']}   slice median {median_of(all_maps[checkpoint]):.2f} mm", color=LABEL_INK)
        update_curve(row)
        return (*images.values(), *curve_artists)

    frames = len(saved) * args.frames_per_checkpoint
    path = results_path("learning", "limbs", f"three_dimensional_error_map_{args.limb}.{args.format}")
    save(FuncAnimation(figure, draw, frames=frames, blit=False), path, args, frames)
    plt.close(figure)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limb", required=True, choices=LIMBS)
    ap.add_argument("--view", required=True, choices=["limb", "error_map"])
    ap.add_argument("--format", choices=["gif", "mp4", "png"], default="gif", help="png is only for --view error_map")
    ap.add_argument("--frames-per-checkpoint", type=int, default=12)
    ap.add_argument("--path-points", type=int, default=48)
    ap.add_argument("--cells", type=int, default=50)
    ap.add_argument("--frames-per-second", type=int, default=12)
    args = ap.parse_args()
    if args.format == "png" and args.view != "error_map":
        ap.error("--format png needs --view error_map")
    with open(results_path("learning", "limbs", f"{args.limb}_training_log.json")) as handle:
        log = json.load(handle)["log"]
    saved = [row for row in log if "checkpoint" in row]
    (limb_view if args.view == "limb" else error_map_view)(args, log, saved)


if __name__ == "__main__":
    main()
