"""Where the mass is in the simulated robot: the lumped mass of each link at its mass centre, from above and from the side.

Read from the MuJoCo model of the standing quadruped (SimRobot, the model the simulator runs), in the body frame (x forward,
y left, z up, origin at the centre of the four shoulders). Each circle is one link's mass at its mass centre, with area
proportional to the mass; the grams are written beside it. The simulator does not place the servos one by one: a servo's
60 g is part of the link that carries it (abduction servos in the body, hip-pitch servos in the hip link, knee servos in the
thigh link; results/body/mass_budget.json lists the parts), and each link is one mass at its own centre. So the four abduction
servos appear inside the one body mass at the origin, and a knee servo at the middle of its thigh. Mass centres are those of the stand
pose the model starts in (the trot stands lower, so legs are shown straight down, not at the gait's knee bend).

    uv run --extra sim python scripts/body/plot_mass_distribution.py

Writes results/body/mass_distribution.{json,png}.
"""
import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.palette import AQUA, BLUE, GREY, INK, ORANGE, PURPLE, panel_style
from mojito.results import results_path, write_result
from mojito.robot import body

ROLES = (("hip", "hip-pitch servo, bracket, hip link", BLUE), ("thigh", "knee servo, thigh tube", ORANGE),
         ("shank", "shank tube", AQUA), ("foot", "foot pad", PURPLE))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    env = LocomotionEnv()
    env.reset(10_000, randomise=False)
    model, data = env.physics.model, env.physics.data
    rotation, origin = env.physics.body_rotation(), env.physics.origin()

    def in_body(point):
        return (rotation.T @ (np.asarray(point) - origin)) * 1000  # mm

    masses = {"body": (in_body(data.body("body").xipos), float(model.body_mass[model.body("body").id]))}
    rows = {"body": {"mass_kg": masses["body"][1], "mass_centre_mm": masses["body"][0].round(1).tolist()}}
    for leg in body.LEG_NAMES:
        for role, _, _ in ROLES:
            link = model.body(f"{leg}_{role}")
            masses[f"{leg}_{role}"] = (in_body(data.body(f"{leg}_{role}").xipos), float(model.body_mass[link.id]))
            rows[f"{leg}_{role}"] = {"mass_kg": masses[f"{leg}_{role}"][1], "mass_centre_mm": masses[f"{leg}_{role}"][0].round(1).tolist()}
    centre = in_body(data.subtree_com[1])
    legs = env.physics.legs_world()  # (4, 3, 3): shoulder, knee, foot
    skeleton = np.array([[in_body(point) for point in leg] for leg in legs])
    total = float(model.body_subtreemass[1])

    def area(mass):
        return 14000 * mass  # marker area in points squared

    with plt.rc_context(panel_style(8, 10, 1.2)):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.0, 1.0]})
        for ax, (a, b), title, labels in ((axes[0], (0, 1), "from above (x forward, y left)", ("forward (mm)", "left (mm)")),
                                           (axes[1], (0, 2), "from the left side (x forward, z up)", ("forward (mm)", "up (mm)"))):
            ax.set_title(title)
            ax.grid(False)
            for leg in range(4):
                ax.plot(skeleton[leg, :, a], skeleton[leg, :, b], "-", color=GREY, lw=1.5, zorder=1)
            ax.add_patch(plt.Rectangle((-150, -75) if b == 1 else (-150, -12), 300, 150 if b == 1 else 24, fill=False, ec=INK, lw=1.5, zorder=1))
            point, mass = masses["body"]
            ax.scatter([point[a]], [point[b]], s=area(mass), color=INK, alpha=0.35, zorder=2)
            ax.annotate(f"body {mass * 1000:.0f} g" + ("\n(frame, battery, electronics,\n4 abduction servos)" if b == 1 else ""), (point[a], point[b]),
                        xytext=(0, 0 if b == 1 else 30), textcoords="offset points", ha="center", va="center", fontsize=7, zorder=5)
            for leg_index, leg in enumerate(body.LEG_NAMES):
                for role, _, colour in ROLES:
                    point, mass = masses[f"{leg}_{role}"]
                    ax.scatter([point[a]], [point[b]], s=area(mass), color=colour, alpha=0.8, zorder=3, edgecolor=INK, linewidth=0.5)
                    if b == 1 or leg in ("FL", "RL"):
                        ax.annotate(f"{mass * 1000:.0f}", (point[a], point[b]), xytext=(-16, -12) if (b == 1 and role == "shank") else (7, 6),
                                    textcoords="offset points", fontsize=6.5, zorder=5)
                if b == 1:
                    ax.annotate(leg, (skeleton[leg_index, 0, a], skeleton[leg_index, 0, b]), xytext=(0, -16 if skeleton[leg_index, 0, b] < 0 else 12),
                                textcoords="offset points", ha="center", fontsize=8, color=INK, fontweight="bold")
            ax.scatter([centre[a]], [centre[b]], marker="*", s=220, color="white", edgecolor=INK, linewidth=1.2, zorder=6)
            ax.set_xlabel(labels[0])
            ax.set_ylabel(labels[1])
            ax.set_aspect("equal")
        for role, label, colour in ROLES:
            axes[1].scatter([], [], s=70, color=colour, edgecolor=INK, linewidth=0.5, label=f"{role} link: {label}")
        axes[1].scatter([], [], s=60, color=INK, alpha=0.35, label="body: frame, battery, electronics, abduction servos")
        axes[1].scatter([], [], marker="*", s=130, color="white", edgecolor=INK, label=f"centre of mass of the whole robot ({total:.3f} kg)")
        fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5, frameon=False)
        fig.suptitle("Mass distribution of the simulated quadruped: one lump per link, circle area proportional to mass (grams beside each)", x=0.01, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0.1, 1, 0.97))
        path = results_path("body", "mass_distribution")
        fig.savefig(path + ".png", dpi=120)
        plt.close(fig)
    write_result(path + ".json", {"what": "link masses and their mass centres in the body frame, from the MuJoCo model at the reset pose",
                                  "total_kg": total, "centre_of_mass_mm": centre.round(1).tolist(), "links": rows})
    print(path + ".png")


if __name__ == "__main__":
    main()
