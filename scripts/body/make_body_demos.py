"""Whole-body demos driven by the trained leg network.

Every pose drawn here comes from the network's joint angles pushed through
forward kinematics. Nothing is drawn from the targets except the orange
markers, so any error the network makes is in the picture and in the numbers.

    results/body/posture_demo.gif   body twisting and turning with the feet planted
    results/body/trot_forward.gif   trot in a straight line
    results/body/trot_turn.gif      trot turning on the spot
    results/body/crawl_forward.gif  crawl with the body leaning away from the lifted foot
    results/body/body_metrics.json  tracking error, joint-limit margin, stability

    uv run --extra sim python scripts/body/make_body_demos.py [--weights weights/ik_leg.npz] [--only posture trot_forward ...]

With --only, the other entries of body_metrics.json are kept from the earlier run, and the provenance block describes
this (last) run only: its `entries_written` lists the entries it recomputed.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

import mojito  # noqa: E402
from mojito import palette  # noqa: E402
from mojito.learning.backend import add_backend_argument  # noqa: E402
from mojito.palette import AQUA, BLUE, GRID, LABEL_INK as INK2, ORANGE, line_look  # noqa: E402
from mojito.results import repo_path, results_path, write_result  # noqa: E402
from mojito.robot import body, gaits  # noqa: E402

plt.rcParams.update(palette.panel_style(font_size=9, title_size=9.5, line_width=1.8))


def smooth_bump(t, start, length):
    """One full sine wave between start and start+length, zero elsewhere."""
    x = (t - start) / length
    return np.where((x >= 0) & (x <= 1), np.sin(2 * np.pi * x), 0.0)


def posture_script(robot, fps=15):
    """Feet planted; the body rolls, pitches, twists, bobs, then does all of it at once."""
    t = np.arange(0, 12.0, 1 / fps)
    roll = np.radians(18) * smooth_bump(t, 0.0, 2.0)
    pitch = np.radians(14) * smooth_bump(t, 2.0, 2.0)
    yaw = np.radians(22) * smooth_bump(t, 4.0, 2.0)
    z = 0.03 * smooth_bump(t, 6.0, 2.0)
    # Finale: the body circles like a hula hoop.
    x = (t - 8.0) / 4.0
    env = np.where((x >= 0) & (x <= 1), np.sin(np.pi * x) ** 2, 0.0)
    roll = roll + np.radians(12) * env * np.sin(2 * np.pi * (t - 8.0))
    pitch = pitch + np.radians(10) * env * np.cos(2 * np.pi * (t - 8.0))
    yaw = yaw + np.radians(14) * env * np.sin(np.pi * (t - 8.0))
    offset = np.stack([np.zeros_like(t), np.zeros_like(t), z], axis=1)
    home = robot.stance()
    feet_world = np.broadcast_to(home, (len(t), 4, 3)).copy()
    targets = body.apply_posture(feet_world, offset, roll, pitch, yaw)
    return dict(
        t=t, fps=fps, targets=targets, feet_world=feet_world, contact=np.ones((len(t), 4), bool),
        position=offset, rpy=np.stack([roll, pitch, yaw], axis=1),
        title="Twisting and turning in place: feet planted, body pose commanded",
        inputs=("Commanded body rotation (deg)", [("roll", np.degrees(roll)), ("pitch", np.degrees(pitch)), ("yaw", np.degrees(yaw))]),
    )


def gait_script(robot, gait, velocity, yaw_rate, cycles, fps, title):
    t = np.arange(0, cycles * gait.period, 1 / fps)
    home = robot.stance()
    feet, contact, _ = gaits.foot_targets(gait, t, home, velocity, yaw_rate)
    sway = gaits.body_sway(gait, t, home)
    targets = body.apply_posture(feet, offset=sway)
    pos, yaw = gaits.body_path(t, velocity, yaw_rate)
    position = pos + np.einsum("tij,tj->ti", body.rotation(yaw=yaw), sway)
    feet_world = body.to_world(feet, pos, yaw=yaw)
    rpy = np.stack([np.zeros_like(yaw), np.zeros_like(yaw), yaw], axis=1)
    return dict(t=t, fps=fps, targets=targets, feet_world=feet_world, contact=contact, position=position, rpy=rpy,
                title=title, inputs=("Feet on the ground", None), gait=gait, velocity=velocity, yaw_rate=yaw_rate)


def measure(robot, reference, script):
    """Run the network on every frame and record how well it did."""
    joint_angles = robot.solve(script["targets"])  # the model's outputs: (T, 4, 3)
    error_mm = robot.tracking_error(script["targets"], joint_angles) * 1000
    script["joint_angles"], script["err_mm"] = joint_angles, error_mm
    n_frames = len(joint_angles)
    script["points_world"] = body.to_world(
        robot.joint_points(joint_angles).reshape(n_frames, 16, 3), script["position"], *script["rpy"].T).reshape(n_frames, 4, 4, 3)
    out = dict(
        frames=int(n_frames),
        all_targets_within_joint_limits=bool(robot.reachable(script["targets"]).all()),
        foot_error_mm=dict(median=float(np.median(error_mm)), p95=float(np.percentile(error_mm, 95)), max=float(error_mm.max())),
        joint_limit_margin_deg=float(np.degrees(robot.limit_margin(joint_angles).min())),
        max_joint_difference_from_exact_deg=float(np.degrees(np.abs(joint_angles - reference.solve(script["targets"])).max())),
    )
    if "gait" in script:
        gait = script["gait"]
        planted = script["contact"][1:] & script["contact"][:-1]
        actual_world = script["points_world"][:, :, 3]
        slip = np.linalg.norm(np.diff(actual_world, axis=0), axis=-1)[planted]
        margin = gaits.stability_margin(script["feet_world"][..., :2], script["contact"], script["position"][:, :2])
        out.update(
            gait=gait.name, period_s=gait.period, duty=gait.duty, velocity_m_s=list(script["velocity"]), yaw_rate_rad_s=script["yaw_rate"],
            feet_down_min=int(script["contact"].sum(1).min()),
            stance_foot_drift_mm_per_frame_max=float(slip.max() * 1000),
            body_centre_inside_support_mm_min=float(margin.min() * 1000),
        )
    return out


def animate(robot, script, path, dpi=80):
    n_frames = len(script["t"])
    fig = plt.figure(figsize=(10, 5.4))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.65, 1], left=0.0, right=0.97, top=0.9, bottom=0.1, hspace=0.75, wspace=0.08)
    ax = fig.add_subplot(gs[:, 0], projection="3d")
    ax_in, ax_q, ax_e = (fig.add_subplot(gs[i, 1]) for i in range(3))
    fig.suptitle(script["title"], x=0.02, ha="left", fontsize=11, fontweight="bold")

    # --- side panels (static curves, moving cursor) ---
    label, series = script["inputs"]
    ax_in.set_title(label)
    if series:
        for index, ((name, y), c) in enumerate(zip(series, (BLUE, ORANGE, AQUA))):
            ax_in.plot(script["t"], y, color=c, ms=4, label=name, **line_look(index, len(script["t"]), len(series)))
        ax_in.legend(frameon=False, ncol=3, loc="upper right", fontsize=8, handlelength=1.2, borderaxespad=0)
        lo, hi = ax_in.get_ylim(); ax_in.set_ylim(lo, hi + 0.35 * (hi - lo))
    else:
        dt = script["t"][1] - script["t"][0]
        for k in range(len(body.LEG_NAMES)):
            grounded = script["contact"][:, k]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], grounded.astype(int), [0]])))
            ax_in.broken_barh([(script["t"][a] if a < n_frames else script["t"][-1] + dt, (b - a) * dt) for a, b in zip(edges[::2], edges[1::2])],
                              (3 - k - 0.3, 0.6), color=BLUE, lw=0)
        ax_in.set_yticks(range(4)); ax_in.set_yticklabels(body.LEG_NAMES[::-1]); ax_in.set_ylim(-0.6, 3.6)
        ax_in.grid(False)
    ax_q.set_title("Model output: front-left joint angles (deg)")
    for j, (name, c) in enumerate(zip(("abduction", "hip", "knee"), (BLUE, ORANGE, AQUA))):
        ax_q.plot(script["t"], np.degrees(script["joint_angles"][:, 0, j]), color=c, ms=4, label=name, **line_look(j, len(script["t"]), 3))
    ax_q.legend(frameon=False, ncol=3, loc="upper right", fontsize=8, handlelength=1.2, borderaxespad=0)
    lo, hi = ax_q.get_ylim(); ax_q.set_ylim(lo, hi + 0.4 * (hi - lo))
    ax_e.set_title("Worst foot error across the four legs (mm)")
    ax_e.plot(script["t"], script["err_mm"].max(axis=1), color=BLUE)
    ax_e.set_ylim(0, max(0.5, script["err_mm"].max() * 1.25)); ax_e.set_xlabel("time (s)")
    cursors = [a.axvline(0, color=INK2, lw=1) for a in (ax_in, ax_q, ax_e)]
    for a in (ax_in, ax_q, ax_e):
        a.set_xlim(script["t"][0], script["t"][-1])

    # --- 3D scene ---
    ax.set_axis_off(); ax.set_proj_type("persp", focal_length=0.35)
    ax.computed_zorder = False  # painted by the zorder set per frame: far legs under the torso, near legs over it
    ax.view_init(elev=22, azim=-58); ax.set_box_aspect((1, 1, 0.62), zoom=1.45)
    half = 0.27
    grid_positions = np.arange(-2.0, 2.0001, 0.05)  # m, ground grid lines in x and in y
    grid_lines = [ax.plot([], [], [], color=GRID, lw=0.7, zorder=0)[0] for _ in range(2)]
    shadow = Poly3DCollection([np.zeros((4, 3))], facecolor="#e9e8e3", edgecolor="none")
    ax.add_collection3d(shadow)
    targets_on = ax.plot([], [], [], "o", color=ORANGE, ms=9, mfc="none", mew=1.8)[0]
    targets_off = ax.plot([], [], [], "o", color=ORANGE, ms=5, mfc="none", mew=1.2, alpha=0.6)[0]
    torso = Poly3DCollection([np.zeros((4, 3))], facecolor="#c9d6e6", edgecolor=INK2, linewidths=1.2, alpha=0.9)
    ax.add_collection3d(torso)
    torso.set_zorder(2); shadow.set_zorder(0)
    front_label = ax.text(0, 0, 0, "front", color=INK2, fontsize=8, ha="center", va="bottom")
    legs = [ax.plot([], [], [], color=BLUE, lw=3.2, marker="o", ms=4.5, solid_capstyle="round")[0] for _ in range(4)]
    readout = ax.text2D(0.03, 0.02, "", transform=ax.transAxes, color=INK2, fontsize=9)
    ax.text2D(0.03, 0.065, "blue: where the model's angles put the legs    orange: requested foot positions",
              transform=ax.transAxes, color=INK2, fontsize=8)
    order = [0, 1, 3, 2]  # FL, FR, RR, RL around the body
    centre0 = script["position"][0].copy()

    def draw(i):
        points = script["points_world"][i]  # (4 legs, 4 points, 3)
        centre = script["position"][i] if "gait" in script else centre0
        ax.set_xlim(centre[0] - half, centre[0] + half); ax.set_ylim(centre[1] - half, centre[1] + half)
        ax.set_zlim(-0.17, -0.17 + 2 * half * 0.62)
        # ground grid, clipped to the view
        xs = grid_positions[(grid_positions > centre[0] - half) & (grid_positions < centre[0] + half)]
        ys = grid_positions[(grid_positions > centre[1] - half) & (grid_positions < centre[1] + half)]
        seg_x = np.concatenate([[[x, centre[1] - half, -0.17], [x, centre[1] + half, -0.17], [np.nan] * 3] for x in xs])
        seg_y = np.concatenate([[[centre[0] - half, y, -0.17], [centre[0] + half, y, -0.17], [np.nan] * 3] for y in ys])
        for line, seg in zip(grid_lines, (seg_x, seg_y)):
            line.set_data_3d(seg[:, 0], seg[:, 1], seg[:, 2])
        shadow_corners = points[order, 0].copy()
        shadow_corners[:, 2] = -0.1695
        shadow.set_verts([shadow_corners])
        torso.set_verts([points[order, 0]])
        front = points[[0, 1], 0].mean(axis=0) + 0.6 * (points[[0, 1], 0].mean(axis=0) - points[[2, 3], 0].mean(axis=0)) * 0.12
        front_label.set_position_3d((front[0], front[1], front[2] + 0.012))
        view = np.array([np.cos(np.radians(22)) * np.cos(np.radians(-58)), np.cos(np.radians(22)) * np.sin(np.radians(-58)),
                         np.sin(np.radians(22))])  # toward the camera
        body_near = points[order, 0].mean(axis=0) @ view
        for line, leg_points in zip(legs, points):
            line.set_data_3d(leg_points[:, 0], leg_points[:, 1], leg_points[:, 2])
            line.set_zorder(3 if leg_points[0] @ view >= body_near else 1)  # shoulder nearer than the torso centre
        targets_world = body.to_world(script["targets"][i], script["position"][i], *script["rpy"][i])
        grounded = script["contact"][i]
        targets_on.set_data_3d(targets_world[grounded, 0], targets_world[grounded, 1], targets_world[grounded, 2])
        targets_off.set_data_3d(targets_world[~grounded, 0], targets_world[~grounded, 1], targets_world[~grounded, 2])
        readout.set_text(f"t = {script['t'][i]:5.2f} s    worst foot error {script['err_mm'][i].max():.2f} mm")
        for cursor in cursors:
            cursor.set_xdata([script["t"][i]] * 2)
        return []

    FuncAnimation(fig, draw, frames=n_frames, blit=False).save(path, writer=PillowWriter(fps=script["fps"]), dpi=dpi)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=repo_path("weights", "ik_leg.npz"))
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--no-gif", action="store_true", help="compute the metrics only")
    add_backend_argument(parser)
    args = parser.parse_args()
    robot = body.Robot(mojito.load_model(args.weights, backend=args.backend))
    reference = body.Robot(body.AnalyticSolver(), robot.lengths)

    demos = {
        "posture_demo": lambda: posture_script(robot),
        "trot_forward": lambda: gait_script(robot, gaits.TROT, (0.15, 0.0), 0.0, 2, 20, "Trot, straight ahead at 0.15 m/s"),
        "trot_turn": lambda: gait_script(robot, gaits.TROT, (0.0, 0.0), 1.2, 2, 20, "Trot, turning on the spot at 1.2 rad/s"),
        "crawl_forward": lambda: gait_script(robot, gaits.CRAWL, (0.04, 0.0), 0.0, 2, 20, "Crawl at 0.04 m/s, body leaning away from the lifted foot"),
    }
    metrics_path = results_path("body", "body_metrics.json")
    metrics = json.load(open(metrics_path)) if os.path.exists(metrics_path) else {}
    written = []
    for name, build in demos.items():
        if args.only and name not in args.only:
            continue
        written.append(name)
        script = build()
        metrics[name] = measure(robot, reference, script)
        if not args.no_gif:
            animate(robot, script, results_path("body", f"{name}.gif"))
        print(name, json.dumps(metrics[name]), flush=True)
    write_result(metrics_path, metrics, note={"entries_written": written})


if __name__ == "__main__":
    main()
