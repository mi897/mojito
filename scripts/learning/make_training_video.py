"""Training video of a planar arm: the loss curve growing next to the arm following a target, one saved checkpoint at a time.

    uv run --extra sim python scripts/learning/make_training_video.py --limb arm_two_link
    uv run --extra sim python scripts/learning/make_training_video.py --limb arm_three_link --format mp4

Needs weights/checkpoints/<limb>/ and results/learning/limbs/<limb>_training_log.json (scripts/learning/train_limb_configurations.py).
The target moves round a closed tip path made from joint angles through forward kinematics (mojito.learning.reachable_path), so
every point of it is reachable. At each checkpoint, in training order, the network at that point of training is asked for joint
angles for the same target positions and the arm is drawn with them. Left: arm, target path, target. Right: median tip error
(on unseen poses, as logged at training time) against training step, up to the current checkpoint.

Writes results/learning/limbs/training_video_<limb>.gif (or .mp4). Pure geometry: no physics. Planar arms only (all joint axes about y,
drawn in the x-z plane); the turret and the leg need a 3D view.
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter

from mojito.geometry import kinematics
from mojito.learning.backend import load_model
from mojito.learning.reachable_path import reachable_path
from mojito.palette import BLUE, LABEL_INK, ORANGE, line_look, panel_style
from mojito.results import repo_path, results_path

PLANAR_ARMS = ["arm_two_link", "arm_three_link", "arm_four_link", "arm_unequal_links"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limb", required=True, choices=PLANAR_ARMS)
    ap.add_argument("--format", choices=["gif", "mp4"], default="gif")
    ap.add_argument("--frames-per-checkpoint", type=int, default=12, help="video frames spent on each checkpoint")
    ap.add_argument("--path-points", type=int, default=48, help="points on the target path (one loop)")
    ap.add_argument("--frames-per-second", type=int, default=12)
    args = ap.parse_args()

    with open(results_path("learning", "limbs", f"{args.limb}_training_log.json")) as handle:
        log = json.load(handle)["log"]
    saved = [row for row in log if "checkpoint" in row]

    # Per checkpoint: arm joint positions for every point of the target path.
    shapes, errors_mm = [], []
    path_tips = None
    for row in saved:
        network = load_model(repo_path("weights", "checkpoints", args.limb, row["checkpoint"]), backend="numpy")
        limb, lengths = network.config, network.config.nominal
        if path_tips is None:
            _, path_tips = reachable_path(limb, lengths, args.path_points)
        joint_angles = network.predict(path_tips, lengths)
        shapes.append(np.asarray(kinematics.points(limb.chain, joint_angles, np.broadcast_to(lengths, (args.path_points, len(lengths))))) * 1000)
        errors_mm.append(np.linalg.norm(shapes[-1][:, -1] - path_tips * 1000, axis=1))
    target_mm = path_tips * 1000
    reach = max(np.abs(shape[:, :, [0, 2]]).max() for shape in shapes)

    plt.rcParams.update(panel_style(font_size=10, title_size=12, line_width=1.8))
    figure, (arm_axes, curve_axes) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw=dict(width_ratios=[1, 1.15]))
    arm_axes.grid(False)
    arm_axes.plot(target_mm[:, 0], target_mm[:, 2], color=ORANGE, lw=1.4, ls=(0, (4, 3)), label="target path")
    arm_line, = arm_axes.plot([], [], color=BLUE, lw=4, marker="o", ms=6, solid_capstyle="round", label="arm from the network")
    target_dot, = arm_axes.plot([], [], "o", color=ORANGE, ms=11, mfc="none", mew=2, label="target")
    arm_axes.set_xlim(-reach * 1.1, reach * 1.1)
    arm_axes.set_ylim(-reach * 1.1, reach * 0.35)
    arm_axes.set_aspect("equal")
    arm_axes.set_xticks([]); arm_axes.set_yticks([])
    arm_axes.set_title(f"{args.limb}: network at each checkpoint")
    arm_axes.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8, frameon=False, handlelength=1.5, columnspacing=1.0)
    readout = arm_axes.text(0.03, 0.04, "", transform=arm_axes.transAxes, fontsize=10, color=LABEL_INK)

    steps = np.array([row["step"] for row in log])
    medians = np.array([row["median_mm"] for row in log])
    curve_axes.set_xscale("log"); curve_axes.set_yscale("log")
    curve_axes.set_xlim(steps.min(), steps.max() * 1.1)
    curve_axes.set_ylim(medians.min() * 0.7, medians.max() * 1.5)
    curve_axes.set_xlabel("training step")
    curve_axes.set_ylabel("median tip error on unseen poses (mm)")
    curve_axes.set_title("loss: tip error by forward kinematics")
    curve_line, = curve_axes.plot([], [], color=BLUE, **line_look(0, len(log), 1))
    curve_dot, = curve_axes.plot([], [], "o", color=ORANGE, ms=9, mfc="none", mew=2)
    figure.tight_layout()

    total_frames = len(saved) * args.frames_per_checkpoint

    def draw(frame):
        checkpoint = frame // args.frames_per_checkpoint
        index = frame % args.path_points
        shape = shapes[checkpoint]
        arm_line.set_data(shape[index, :, 0], shape[index, :, 2])
        target_dot.set_data([target_mm[index, 0]], [target_mm[index, 2]])
        row = saved[checkpoint]
        readout.set_text(f"step {row['step']}\ntip off target by {errors_mm[checkpoint][index]:.2f} mm now")
        seen = steps <= row["step"]
        curve_line.set_data(steps[seen], medians[seen])
        curve_dot.set_data([row["step"]], [row["median_mm"]])
        return arm_line, target_dot, readout, curve_line, curve_dot

    animation = FuncAnimation(figure, draw, frames=total_frames, blit=False)
    path = results_path("learning", "limbs", f"training_video_{args.limb}.{args.format}")
    writer = PillowWriter(fps=args.frames_per_second) if args.format == "gif" else FFMpegWriter(fps=args.frames_per_second)
    animation.save(path, writer=writer, dpi=80 if args.format == "gif" else 120)
    plt.close(figure)
    print(f"{path}: {len(saved)} checkpoints, {total_frames} frames, {total_frames / args.frames_per_second:.0f} s")


if __name__ == "__main__":
    main()
