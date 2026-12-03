"""Foot error of the leg IK network trained for the simulator's leg (placeholders.SIM_QUADRUPED): at the nominal lengths and
over legs whose lengths vary by the training tolerance. Targets are reachable foot positions spread evenly over each leg's
workspace (`leg.sample_joint_angles`), the error is the distance from the target to where the predicted angles put the
foot, through `leg.forward`.

    python scripts/learning/evaluate_simulation_leg.py      ->  results/learning/simulation_leg_ik.json
"""
import argparse

import numpy as np

from mojito import load_model
from mojito.geometry.placeholders import SIM_QUADRUPED
from mojito.learning.backend import add_backend_argument
from mojito.results import repo_path, results_path, write_result
from mojito.robot import leg


def error_summary(network, lengths, rng) -> dict:
    """Foot error in mm for one reachable target per row of `lengths` (n, 3)."""
    targets = leg.forward(leg.sample_joint_angles(rng, lengths, network.config), lengths)
    errors_mm = np.linalg.norm(leg.forward(network.predict(targets, lengths), lengths) - targets, axis=-1) * 1000
    return dict(median_mm=float(np.median(errors_mm)), percentile_95_mm=float(np.percentile(errors_mm, 95)),
                percentile_99_mm=float(np.percentile(errors_mm, 99)), max_mm=float(np.max(errors_mm)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default="weights/ik_leg_simulation.npz")
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=12345)
    add_backend_argument(parser)
    arguments = parser.parse_args()

    network = load_model(repo_path(arguments.weights), backend=arguments.backend)
    rng = np.random.default_rng(arguments.seed)
    nominal = np.tile(SIM_QUADRUPED.lengths, (arguments.samples, 1))
    result = dict(
        weights=arguments.weights,
        network_nominal_lengths_m=np.asarray(network.config.nominal).tolist(),
        network_length_tolerance=float(network.config.length_tolerance),
        simulator_lengths_m=SIM_QUADRUPED.lengths.tolist(),
        n_samples=arguments.samples,
        seed=arguments.seed,
        nominal_leg=error_summary(network, nominal, rng),
        varied_legs=error_summary(network, leg.sample_lengths(rng, arguments.samples, network.config), rng),
    )
    path = write_result(results_path("learning", "simulation_leg_ik.json"), result)
    for name in ("nominal_leg", "varied_legs"):
        print(f"{name}: median {result[name]['median_mm']:.3f} mm, 95th percentile {result[name]['percentile_95_mm']:.3f} mm")
    print(path)


if __name__ == "__main__":
    main()
