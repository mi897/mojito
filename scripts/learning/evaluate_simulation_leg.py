"""Foot error of the leg IK network trained for the simulator's leg (placeholders.SIM_QUADRUPED): at the nominal lengths and
over legs whose lengths vary by the training tolerance. Targets are reachable foot positions spread evenly over each leg's
workspace (`leg.sample_joint_angles`), the error is the distance from the target to where the predicted angles put the
foot, through `leg.forward`.

    python scripts/learning/evaluate_simulation_leg.py      ->  results/learning/simulation_leg_ik.json and .png
"""
import argparse
import json

import matplotlib
import numpy as np

from mojito import load_model
from mojito.geometry.placeholders import SIM_QUADRUPED
from mojito.learning.backend import add_backend_argument
from mojito.palette import BLUE, ORANGE, line_look, panel_style
from mojito.results import repo_path, results_path, write_result
from mojito.robot import leg

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def foot_errors_mm(network, lengths, rng) -> np.ndarray:
    """(n,) foot error in mm for one reachable target per row of `lengths` (n, 3)."""
    targets = leg.forward(leg.sample_joint_angles(rng, lengths, network.config), lengths)
    return np.linalg.norm(leg.forward(network.predict(targets, lengths), lengths) - targets, axis=-1) * 1000


def error_summary(errors_mm) -> dict:
    return dict(median_mm=float(np.median(errors_mm)), percentile_95_mm=float(np.percentile(errors_mm, 95)),
                percentile_99_mm=float(np.percentile(errors_mm, 99)), max_mm=float(np.max(errors_mm)))


def plot(log, errors_by_name, path):
    """Two panels: validation error while training, and the share of fresh targets at or below each error."""
    plt.rcParams.update(panel_style(font_size=10, title_size=11, line_width=2))
    figure, (training, distribution) = plt.subplots(1, 2, figsize=(10, 3.6))
    steps = [entry["step"] for entry in log]
    for index, (key, label, colour) in enumerate((("median_mm", "median", BLUE), ("p95_mm", "95th percentile", ORANGE))):
        values = [entry[key] for entry in log]
        training.plot(steps, values, color=colour, ms=5, label=f"{label} (end {values[-1]:.2f} mm)", **line_look(index, len(steps), 2))
    training.set(yscale="log", xlabel="training step", ylabel="foot position error (mm)", title="Validation error during training")
    for index, ((label, errors), colour) in enumerate(zip(errors_by_name.items(), (BLUE, ORANGE))):
        percent_at_or_below = np.arange(1, len(errors) + 1) / len(errors) * 100
        distribution.plot(np.sort(errors), percent_at_or_below, color=colour, ms=5, label=label, **line_look(index, len(errors), 2))
    distribution.set(xscale="log", xlabel="foot position error (mm)", ylabel="% of targets at or below", title="Error on fresh targets")
    for axes in (training, distribution):
        axes.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="weights/ik_leg_simulation.npz")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--log", default="results/learning/training_log_simulation.json")
    add_backend_argument(parser)
    arguments = parser.parse_args()

    network = load_model(repo_path(arguments.weights), backend=arguments.backend)
    rng = np.random.default_rng(arguments.seed)
    nominal = np.tile(SIM_QUADRUPED.lengths, (arguments.samples, 1))
    errors = {"simulator leg": foot_errors_mm(network, nominal, rng),
              "lengths varied": foot_errors_mm(network, leg.sample_lengths(rng, arguments.samples, network.config), rng)}
    result = dict(
        weights=arguments.weights,
        network_nominal_lengths_m=np.asarray(network.config.nominal).tolist(),
        network_length_tolerance=float(network.config.length_tolerance),
        simulator_lengths_m=SIM_QUADRUPED.lengths.tolist(),
        n_samples=arguments.samples,
        seed=arguments.seed,
        nominal_leg=error_summary(errors["simulator leg"]),
        varied_legs=error_summary(errors["lengths varied"]),
    )
    path = write_result(results_path("learning", "simulation_leg_ik.json"), result)
    for name in ("nominal_leg", "varied_legs"):
        print(f"{name}: median {result[name]['median_mm']:.3f} mm, 95th percentile {result[name]['percentile_95_mm']:.3f} mm")
    with open(repo_path(arguments.log)) as file:
        plot(json.load(file)["log"], errors, results_path("learning", "simulation_leg_ik.png"))
    print(path)


if __name__ == "__main__":
    main()
