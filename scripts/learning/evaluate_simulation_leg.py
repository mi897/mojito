"""Foot error of the leg IK network on the simulator's leg (placeholders.SIM_QUADRUPED), scaled down to the leg it was
trained on (`mojito/learning/scaled_solver.py`) and, for comparison, unscaled. Targets are reachable foot positions spread
evenly over the simulator leg's workspace (`leg.sample_joint_angles`, workspace_uniform), the error is the distance from the
target to where the predicted angles put the foot, through `leg.forward`.

    python scripts/learning/evaluate_simulation_leg.py      ->  results/learning/simulation_leg_ik.json
"""
import argparse

import numpy as np

from mojito.geometry.placeholders import SIM_QUADRUPED
from mojito.learning.backend import add_backend_argument
from mojito.learning.scaled_solver import DEFAULT_WEIGHTS, ScaledNetworkSolver, leg_scale
from mojito.results import results_path, write_result
from mojito.robot import leg


def error_summary(errors_mm) -> dict:
    return dict(median_mm=float(np.median(errors_mm)), percentile_95_mm=float(np.percentile(errors_mm, 95)),
                percentile_99_mm=float(np.percentile(errors_mm, 99)), max_mm=float(np.max(errors_mm)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=DEFAULT_WEIGHTS)
    parser.add_argument("--samples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=12345)
    add_backend_argument(parser)
    arguments = parser.parse_args()

    solver = ScaledNetworkSolver.load(arguments.weights, backend=arguments.backend)
    lengths = np.tile(SIM_QUADRUPED.lengths, (arguments.samples, 1))
    rng = np.random.default_rng(arguments.seed)
    targets = leg.forward(leg.sample_joint_angles(rng, lengths, solver.network.config), lengths)

    def errors_mm(joint_angles):
        return np.linalg.norm(leg.forward(joint_angles, lengths) - targets, axis=-1) * 1000

    scale = float(leg_scale(SIM_QUADRUPED.lengths, solver.nominal)[0])
    result = dict(
        weights=arguments.weights,
        network_nominal_lengths_m=solver.nominal.tolist(),
        network_length_tolerance=float(solver.network.config.length_tolerance),
        simulator_lengths_m=SIM_QUADRUPED.lengths.tolist(),
        scale=scale,
        n_samples=arguments.samples,
        seed=arguments.seed,
        scaled=error_summary(errors_mm(solver.predict(targets, lengths))),
        unscaled=error_summary(errors_mm(solver.network.predict(targets, lengths))),
        stage0_bar_scaled_mm=dict(median=1.0 * scale, percentile_95=2.0 * scale),
    )
    path = write_result(results_path("learning", "simulation_leg_ik.json"), result)
    print(f"scale {scale:.3f}; scaled: median {result['scaled']['median_mm']:.3f} mm, 95th percentile "
          f"{result['scaled']['percentile_95_mm']:.3f} mm; unscaled: median {result['unscaled']['median_mm']:.3f} mm -> {path}")


if __name__ == "__main__":
    main()
