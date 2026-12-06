"""A proposed layout of the motors, and where the mass is then: all twelve servos in the body.

The simulated quadruped today (plot_mass_distribution.py) carries the hip-pitch servo in each hip link, the knee servo in each
thigh link and lumps the four abduction servos into the body's centre. This script moves them, by arithmetic on the same
model's masses (nothing is simulated):

  abduction servos   along the front and back walls of the body frame: the two front ones on the front wall, the two rear ones
                     on the rear wall, ABDUCTION_POSITION from the corner
  hip-pitch and knee servos of one leg   both at one point, in that leg's corner of the body (CORNER_INSET in from the walls)

A servo's mass is its 60 g, with the horn, screws and bracket (15 g) that go with it (results/body/mass_budget.json); the Hall
sensor boards (3 g each) stay on the joints they measure. What stays in a hip link is its 7.4 g link and the board; what stays
in a thigh is its 22.3 g tube and the board. The knee servo then needs a way to turn a knee that is no longer beside it (a
rod, a belt, a linkage): its mass is NOT included, so the legs here are lighter than any real build. The positions are
illustrative choices, not a design.

    uv run --extra sim python scripts/body/plot_mass_distribution_motors_in_body.py

Writes results/body/mass_distribution_motors_in_body.{json,png}.
"""
import json

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.palette import AQUA, BLUE, GREY, INK, ORANGE, PURPLE, panel_style
from mojito.results import repo_path, results_path, write_result

SERVO_KG, HORN_BRACKET_KG, HALL_KG = 0.060, 0.015, 0.003
CORNER_INSET = (15.0, 15.0)   # mm in from the front or back wall and from the side wall: where the hip and knee servos sit
ABDUCTION_POSITION = (15.0, 25.0)  # mm in from the front or back wall, and from the centre line sideways (a servo along the wall)
LEG_SIGNS = {"FL": (1, 1), "FR": (1, -1), "RL": (-1, 1), "RR": (-1, -1)}  # forward, left


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    budget = json.load(open(repo_path("results/body/mass_budget.json")))
    parts = {part["name"]: part["mass_each_kg"] for part in budget["parts"]}
    half_length, half_width = 150.0, 75.0  # mm: the shoulders are the body's corners (SIM_QUADRUPED 0.30 by 0.15 m)
    moved = SERVO_KG + HORN_BRACKET_KG
    assert abs(parts["servo, knee"] - SERVO_KG) < 1e-12 and abs(parts["horn, screws, bracket, knee"] - HORN_BRACKET_KG) < 1e-12

    env = LocomotionEnv()
    env.reset(10_000, randomise=False)
    model, data = env.physics.model, env.physics.data
    rotation, origin = env.physics.body_rotation(), env.physics.origin()

    def in_body(point):
        return (rotation.T @ (np.asarray(point) - origin)) * 1000

    def link(name):
        return in_body(data.body(name).xipos), float(model.body_mass[model.body(name).id])

    entries = []  # (name, kind, mass kg, position mm) after the move
    body_centre, body_mass = link("body")
    abduction_group = 4 * (SERVO_KG + HORN_BRACKET_KG + HALL_KG)  # the body lump's share that was the abduction servos
    entries.append(("body: frame, battery, electronics", "body", body_mass - abduction_group, body_centre))
    for leg, (forward, left) in LEG_SIGNS.items():
        entries.append((f"{leg} abduction servo", "abduction", SERVO_KG + HORN_BRACKET_KG + HALL_KG,
                        np.array([forward * (half_length - ABDUCTION_POSITION[0]), left * ABDUCTION_POSITION[1], 0.0])))
        corner = np.array([forward * (half_length - CORNER_INSET[0]), left * (half_width - CORNER_INSET[1]), 0.0])
        entries.append((f"{leg} hip-pitch servo", "hip", moved, corner))
        entries.append((f"{leg} knee servo", "knee", moved, corner))
        hip_position, hip_mass = link(f"{leg}_hip")
        thigh_position, thigh_mass = link(f"{leg}_thigh")
        entries.append((f"{leg} hip link", "leg", hip_mass - moved, hip_position))
        entries.append((f"{leg} thigh tube", "leg", thigh_mass - moved, thigh_position))
        for role in ("shank", "foot"):
            position, mass = link(f"{leg}_{role}")
            entries.append((f"{leg} {role}", "leg", mass, position))
    total = sum(mass for _, _, mass, _ in entries)
    centre = sum(mass * position for _, _, mass, position in entries) / total
    assert abs(total - float(model.body_subtreemass[1])) < 1e-9, (total, model.body_subtreemass[1])

    # what swings with the hip-pitch joint (thigh, shank, foot, and the hip link's remnant is on the shoulder axis): mass and its
    # moment of inertia about that joint's axis (the y direction), at the start pose, before and after the move
    def swing(after):
        mass_sum, inertia = 0.0, 0.0
        for leg in LEG_SIGNS:
            joint = in_body(data.body(f"{leg}_thigh").xpos)
            for role in ("thigh", "shank", "foot"):
                position, mass = link(f"{leg}_{role}")
                mass -= moved if (role == "thigh" and after) else 0.0
                mass_sum += mass
                inertia += mass * ((position[0] - joint[0]) ** 2 + (position[2] - joint[2]) ** 2) * 1e-6  # kg m^2
        return mass_sum / 4, inertia / 4
    before_swing, after_swing = swing(False), swing(True)
    in_body_now = sum(mass for _, kind, mass, _ in entries if kind in ("body", "abduction", "hip", "knee"))
    link_masses = {leg: sum(mass for name, kind, mass, _ in entries if name.startswith(leg) and kind == "leg") for leg in LEG_SIGNS}

    skeleton = np.array([[in_body(point) for point in leg] for leg in env.physics.legs_world()])  # (4, 3, 3): shoulder, knee, foot

    colours = {"body": INK, "abduction": AQUA, "hip": BLUE, "knee": ORANGE, "leg": PURPLE}
    labels = {"body": "body: frame, battery, electronics", "abduction": "abduction servo (60 g, horn, bracket, board)",
              "hip": "hip-pitch and knee servo of one leg, same position (2 x 75 g with horn, bracket)",
              "leg": "what stays in the legs: hip link, thigh tube, shank, foot (with joint boards)"}

    def area(mass):
        return 14000 * mass

    with plt.rc_context(panel_style(8, 10, 1.2)):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
        for ax, (a, b), title, axis_labels in ((axes[0], (0, 1), "from above (x forward, y left)", ("forward (mm)", "left (mm)")),
                                                (axes[1], (0, 2), "from the left side (x forward, z up)", ("forward (mm)", "up (mm)"))):
            ax.set_title(title)
            ax.grid(False)
            ax.add_patch(plt.Rectangle((-half_length, -half_width) if b == 1 else (-half_length, -12), 2 * half_length,
                                       2 * half_width if b == 1 else 24, fill=False, ec=INK, lw=1.5, zorder=1))
            for leg_index, leg in enumerate(LEG_SIGNS):
                ax.plot(skeleton[leg_index, :, a], skeleton[leg_index, :, b], "-", color=GREY, lw=2.5, zorder=1, solid_capstyle="round")
                corner = next(position for name, kind, _, position in entries if name == f"{leg} hip-pitch servo")
                for end in (skeleton[leg_index, 0], skeleton[leg_index, 1]):  # the drive from the corner to the hip joint and to the knee
                    ax.plot([corner[a], end[a]], [corner[b], end[b]], ":", color=INK, lw=1, zorder=2)
            drawn = []
            for name, kind, mass, position in entries:
                if kind in ("hip", "knee") and kind == "knee":
                    continue  # the knee servo sits exactly under the hip-pitch servo: drawn as one pair
                size = mass + (moved if kind == "hip" else 0.0)
                ax.scatter([position[a]], [position[b]], s=area(size), color=colours[kind], alpha=0.8 if kind != "body" else 0.35, zorder=3,
                           edgecolor=INK, linewidth=0.5)
                drawn.append((name, kind, size, position))
            if b == 1:
                for name, kind, size, position in drawn:
                    if kind in ("hip", "abduction"):
                        text = f"{name.split()[0]}: hip + knee {2 * moved * 1000:.0f} g" if kind == "hip" else f"abd {size * 1000:.0f}"
                        shift = (0, -22) if kind == "hip" and position[1] < 0 else (0, 14) if kind == "hip" else (0, -14 if position[1] < 0 else 10)
                        ax.annotate(text, (position[a], position[b]), xytext=shift if kind == "hip" else (-34 if position[0] < 0 else 34, 0), textcoords="offset points", ha="center", fontsize=7, zorder=5)
                ax.annotate(f"body {entries[0][2] * 1000:.0f} g", (0, 0), xytext=(0, -42), textcoords="offset points", ha="center", va="center", fontsize=8, zorder=5)
            ax.scatter([centre[a]], [centre[b]], marker="*", s=220, color="white", edgecolor=INK, linewidth=1.2, zorder=6)
            ax.set_xlabel(axis_labels[0])
            ax.set_ylabel(axis_labels[1])
            ax.set_aspect("equal")
        for kind in (key for key in colours if key != "knee"):
            axes[1].scatter([], [], s=70, color=colours[kind], edgecolor=INK, linewidth=0.5, label=labels[kind])
        axes[1].plot([], [], "-", color=GREY, lw=2.5, label="links (shoulder to knee to foot, as the model stands)")
        axes[1].plot([], [], ":", color=INK, lw=1, label="drive from the corner servos to the hip joint and the knee (not weighed)")
        axes[1].scatter([], [], marker="*", s=130, color="white", edgecolor=INK, label=f"centre of mass ({total:.3f} kg; hip-pitch and knee servo of a leg drawn as one)")
        fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5, frameon=False)
        fig.suptitle("Proposed layout: all twelve servos in the body (circle area proportional to mass); the knee transmission is not weighed", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0.12, 1, 0.97))
        path = results_path("body", "mass_distribution_motors_in_body")
        fig.savefig(path + ".png", dpi=120)
        plt.close(fig)

    write_result(path + ".json", {
        "what": "proposed motor layout (abduction servos on the front and back walls, hip-pitch and knee servos together in each corner of the body): masses and positions in the body frame at the model's start pose, by arithmetic on the model's link masses",
        "assumptions": {"corner_inset_mm": CORNER_INSET, "abduction_position_mm": ABDUCTION_POSITION, "moved_with_each_hip_or_knee_servo_kg": moved,
                        "hall_boards_stay_on_joints": True, "transmission_mass_kg": 0.0},
        "total_kg": total, "centre_of_mass_mm": {"before": [-20.0, 0.0, -21.2], "after": centre.round(1).tolist()},
        "mass_in_body_kg": {"before_body_lump_only": body_mass, "after": in_body_now},
        "mass_in_each_leg_kg": {"before": float(sum(link(f"FL_{role}")[1] for role in ("hip", "thigh", "shank", "foot"))), "after": link_masses},
        "swinging_mass_per_leg_about_hip_pitch": {"before": {"mass_kg": before_swing[0], "inertia_kg_m2": before_swing[1]},
                                                  "after": {"mass_kg": after_swing[0], "inertia_kg_m2": after_swing[1]}},
        "entries": [{"name": name, "mass_kg": mass, "position_mm": position.round(1).tolist()} for name, _, mass, position in entries]})
    print(f"total {total:.4f} kg, centre of mass {centre.round(1)} mm, in body {in_body_now:.3f} kg, per leg {link_masses['FL']:.4f} kg")
    print(f"swinging per leg about the hip-pitch axis: before {before_swing[0]:.4f} kg {before_swing[1]:.3e} kg m2, after {after_swing[0]:.4f} kg {after_swing[1]:.3e} kg m2")
    print(path + ".png")


if __name__ == "__main__":
    main()
