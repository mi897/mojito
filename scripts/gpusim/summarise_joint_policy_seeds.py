"""Spread over training seeds of the joint-target and torque policies (evaluate_joint_policy_gpu.py, one file per seed).

Reads results/gpusim/joint_policy/evaluation/seed<N>.json and writes joint_policy_seeds_summary.json: per experiment, condition
and measure, the value of each seed and their mean, sample standard deviation, minimum and maximum; for the learned-gain policy
also the per-joint-kind gain multipliers (mean of each seed's mean). Five seeds give a rough spread only.

    uv run --extra sim python scripts/gpusim/summarise_joint_policy_seeds.py --seeds 0 1 2 3 4
"""
import argparse
import json

import numpy as np

from mojito.results import relative_to_root, results_path, write_result

EXPERIMENTS = ("joint_pd_fixed", "joint_pd_randomised", "joint_pd_learned", "torque")
MEASURES = ("fell_fraction", "mean_return", "mean_tracking_error_m_s", "mean_forward_speed_ratio", "mean_peak_torque_fraction",
            "largest_peak_torque_fraction", "mean_abs_roll_deg", "mean_abs_pitch_deg")


def spread(values) -> dict:
    values = np.asarray(values, dtype=float)
    return {"per_seed": values.tolist(), "mean": float(values.mean()), "standard_deviation": float(values.std(ddof=1)),
            "minimum": float(values.min()), "maximum": float(values.max())}


def summarise(evaluations: dict) -> dict:
    """`evaluations` maps seed -> the "results" of that seed's evaluation file."""
    seeds = sorted(evaluations)
    summary = {}
    for experiment in EXPERIMENTS:
        rows = {seed: evaluations[seed][f"{experiment}_seed{seed}"] for seed in seeds}
        summary[experiment] = {}
        for condition in rows[seeds[0]]:
            entry = {measure: spread([rows[seed][condition][measure] for seed in seeds]) for measure in MEASURES}
            if "learned_gain_multipliers" in rows[seeds[0]][condition]:
                entry["learned_gain_multipliers"] = {
                    gain: {joint: spread([rows[seed][condition]["learned_gain_multipliers"][gain][joint]["mean"] for seed in seeds])
                           for joint in rows[seeds[0]][condition]["learned_gain_multipliers"][gain]}
                    for gain in ("kp", "kd")}
            summary[experiment][condition] = entry
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    evaluations, worlds = {}, set()
    for seed in args.seeds:
        with open(results_path("gpusim", "joint_policy", "evaluation", f"seed{seed}.json"), encoding="utf-8") as handle:
            evaluation = json.load(handle)
        evaluations[seed] = evaluation["results"]
        worlds.add(evaluation["worlds"])
    if len(worlds) != 1:
        raise SystemExit("the seeds were evaluated on different numbers of worlds")
    path = results_path("gpusim", "joint_policy", "evaluation", "joint_policy_seeds_summary.json")
    write_result(path, {
        "what": "Mean, sample standard deviation, minimum and maximum over training seeds of each joint-target or torque policy's "
                "evaluation (evaluate_joint_policy_gpu.py: the same conditions for every policy). Placeholder robot, servo model and "
                "friction; simulation only. Five seeds give a rough spread only.",
        "seeds": args.seeds, "worlds": worlds.pop(), "summary": summarise(evaluations)})
    print("wrote", relative_to_root(path))


if __name__ == "__main__":
    main()
