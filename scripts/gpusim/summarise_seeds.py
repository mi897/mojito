"""Spread over training seeds of the GPU PPO held-out comparison (rollout.held_out_comparison, 40 episodes per row per seed).

Reads, per seed, results/gpusim/ppo/evaluation/ppo_gpu<_tag>_reeval_seed<N>.json when there is one (a policy re-evaluated after the
evaluation gained measures), else ppo_gpu<_tag>_eval_seed<N>.json, and the training time and sample count from
results/gpusim/ppo/training/ppo_gpu<_tag>_training_log_seed<N>.json, and writes ppo_gpu<_tag>_seeds_summary.json: per row
and measure, the value of each seed and their mean, sample standard deviation, minimum and maximum. The scripted-trot rows
do not depend on the policy, so their spread is zero; they are kept as the reference. Five seeds give a rough spread only.

    uv run --extra sim python scripts/gpusim/summarise_seeds.py --tag margin --seeds 0 1 2 3 4
"""
import argparse
import json
import os

import numpy as np

from mojito.results import relative_to_root, results_path, write_result

MEASURES = ("mean_return", "fell_fraction", "mean_tracking_error_m_s", "mean_peak_torque_fraction",
            "mean_step_peak_torque_fraction", "share_of_steps_above_margin", "mean_action_change")
OPTIONAL_MEASURES = ("mean_unreachable_share", "mean_pitch_deg", "mean_pitch_error_deg", "mean_roll_deg",
                     "mean_roll_error_deg")  # not in evaluations made before they were measured


def evaluation_file(folder, variant: str, seed: int) -> str:
    for kind in ("reeval", "eval"):
        path = results_path(*folder, f"{variant}_{kind}_seed{seed}.json")
        if os.path.exists(path):
            return path
    raise SystemExit(f"no evaluation for {variant} seed {seed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="")
    parser.add_argument("--group", default="ppo", help="folder under results/gpusim/, as train_ppo_gpu.py --group")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    variant = f"ppo_gpu_{args.tag}" if args.tag else "ppo_gpu"
    folder, training_folder = (("gpusim", *args.group.split("/"), name) for name in ("evaluation", "training"))
    files = {seed: evaluation_file(folder, variant, seed) for seed in args.seeds}
    evaluations = {}
    for seed, path in files.items():
        with open(path, encoding="utf-8") as handle:
            evaluations[seed] = json.load(handle)
    reward_weights = {json.dumps(evaluation["reward_weights"], sort_keys=True) for evaluation in evaluations.values()}
    if len(reward_weights) != 1:
        raise SystemExit("the seeds were evaluated with different reward weights")
    training = {}
    for seed in args.seeds:
        with open(results_path(*training_folder, f"{variant}_training_log_seed{seed}.json"), encoding="utf-8") as handle:
            log = json.load(handle)
        training[str(seed)] = {"training_seconds": log["training_seconds"], "samples": log["samples"], "n_worlds": log["settings"]["n_worlds"],
                               "iterations": log["iterations"], "device_name": log["device_name"]}
    rows = {}
    for row in evaluations[args.seeds[0]]["results"]:
        rows[row] = {}
        optional = [m for m in OPTIONAL_MEASURES if all(m in evaluations[seed]["results"][row] for seed in args.seeds)]
        for measure in (*MEASURES, *optional):
            values = [evaluations[seed]["results"][row][measure] for seed in args.seeds]
            rows[row][measure] = {"per_seed": values, "mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)),
                                  "min": float(np.min(values)), "max": float(np.max(values))}
    for row, measures in rows.items():
        print(f"{row:28s} " + "  ".join(f"{measure.replace('mean_', '')} {values['mean']:.3f}±{values['std']:.3f}"
                                         for measure, values in measures.items() if measure in MEASURES[2:6]))
    write_result(results_path(*folder, f"{variant}_seeds_summary.json"), {
        "what": "GPU PPO against the scripted trot on held-out CPU-environment episodes, spread over training seeds",
        "seeds": args.seeds, "files": {str(seed): relative_to_root(path) for seed, path in files.items()},
        "reward_weights": evaluations[args.seeds[0]]["reward_weights"], "training": training,
        "training_seconds_range": [min(t["training_seconds"] for t in training.values()), max(t["training_seconds"] for t in training.values())],
        "results": rows})


if __name__ == "__main__":
    main()
