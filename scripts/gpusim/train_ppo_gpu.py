"""Work package 7 on the GPU: PPO with thousands of MuJoCo Warp worlds (mojito/gpusim), then the same held-out comparison as
scripts/locomotion/train_policy.py, run on the CPU LocomotionEnv (float64 MuJoCo, the reference environment).

Writes, per seed: weights/locomotion_policy_ppo_gpu<_tag>_seed<seed>.npz (the MLPPolicy layout, loads without PyTorch),
results/gpusim/ppo/training/ppo_gpu<_tag>_training_log_seed<seed>.json and ppo_gpu<_tag>_learning_seed<seed>.png,
results/gpusim/ppo/evaluation/ppo_gpu<_tag>_eval_seed<seed>.json.
`--tag` names a variant (for example `margin`), so its files do not overwrite another variant's.
Progress is tracked live (mojito/training_progress.py; watch with scripts/tracking/watch_training.py), the evaluation as a
run of its own; `--verbose` also prints every iteration's line.
Needs an NVIDIA GPU, mujoco, PyTorch (CUDA build) and `--extra gpu-sim`. Placeholder robot, servo model and friction.

    uv run --extra sim --extra gpu-sim python scripts/gpusim/train_ppo_gpu.py [--iterations 500] [--worlds 4096] [--seed 0] [--tag margin]
"""
import argparse
import time
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mojito.gpusim.train import GPUPPOSettings, train
from mojito.locomotion.env import EnvConfig, RewardWeights
from mojito.locomotion.rollout import EVAL_SEEDS, FAST_COMMAND, print_comparison, tracked_comparison
from mojito.palette import BLUE, GREY, INK
from mojito.results import repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker

TRAINING, EVALUATION = ("gpusim", "ppo", "training"), ("gpusim", "ppo", "evaluation")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--worlds", type=int, default=GPUPPOSettings.n_worlds)
    parser.add_argument("--steps-per-world", type=int, default=GPUPPOSettings.steps_per_world)
    parser.add_argument("--learning-rate", "--lr", type=float, default=GPUPPOSettings.learning_rate)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="variant name put in every output file name")
    parser.add_argument("--torque-margin-weight", type=float, default=RewardWeights.torque_margin)
    parser.add_argument("--torque-margin-threshold", type=float, default=RewardWeights.torque_margin_threshold)
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out comparison on the CPU environment")
    parser.add_argument("--verbose", action="store_true", help="print every iteration's line as well as the progress line")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (torch.cuda.is_available() is False)")
    device_name = torch.cuda.get_device_name(0)
    print(f"torch {torch.__version__}, {device_name}")

    config = EnvConfig(reward=RewardWeights(torque_margin=args.torque_margin_weight, torque_margin_threshold=args.torque_margin_threshold))
    settings = GPUPPOSettings(n_worlds=args.worlds, steps_per_world=args.steps_per_world, learning_rate=args.learning_rate)
    variant = f"ppo_gpu_{args.tag}" if args.tag else "ppo_gpu"
    suffix = f"seed{args.seed}"
    started = time.time()
    with ProgressTracker(f"train_{variant}_{suffix}", total=args.iterations, unit="iterations",
                         settings={**vars(args), **asdict(settings), "device_name": device_name}) as tracker:
        tracker.note(f"{args.iterations} iterations on {settings.n_worlds} worlds (the first compiles the Warp kernels and captures "
                     "the CUDA graph); watch with scripts/tracking/watch_training.py")
        policy, history = train(config, settings, iterations=args.iterations, seed=args.seed, device="cuda",
                                log=print if args.verbose else (lambda line: None), tracker=tracker)
    training_seconds = time.time() - started
    policy.save(repo_path("weights", f"locomotion_policy_{variant}_{suffix}.npz"))
    run = {"torch": torch.__version__, "device_name": device_name, "training_seconds": training_seconds, "iterations": args.iterations,
           "seed": args.seed, "tag": args.tag, "settings": asdict(settings), "samples": history[-1]["samples"]}
    write_result(results_path(*TRAINING, f"{variant}_training_log_{suffix}.json"), {
        "what": "PPO on the GPU environment (MuJoCo Warp), residual foot-offset policy (docs/STAGE2.md, work package 7)",
        **run, "history": history})

    figure, axis = plt.subplots(figsize=(6, 3.5))
    rows = [row for row in history if row["mean_return"] is not None]
    axis.plot([row["samples"] for row in rows], [row["mean_return"] for row in rows], color=BLUE, label="training episodes (sampled actions)")
    if not args.no_eval:
        print(f"training took {training_seconds / 60:.1f} min; evaluating on the CPU environment (6 x 40 episodes)")
        evaluation = tracked_comparison(policy.to_numpy(), config, f"evaluate_{variant}_{suffix}")
        print_comparison(evaluation)
        write_result(results_path(*EVALUATION, f"{variant}_eval_{suffix}.json"), {
            "what": "GPU-trained PPO policy against the scripted trot on held-out episodes (40 seeds each) of the CPU environment",
            **run, "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "command_range": config.command_range,
            "fast_command": FAST_COMMAND, "randomisation": vars(config.randomisation), "reward_weights": vars(config.reward),
            "results": evaluation})
        # the CPU environment's return over 300 policy steps; training episodes also count 300, so the scales match
        axis.axhline(evaluation["scripted_trot_randomised"]["mean_return"], color=GREY, linestyle="--", label="scripted trot (held-out)")
    axis.set_xlabel("environment steps (valid samples)", color=INK)
    axis.set_ylabel("episode return", color=INK)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(results_path(*TRAINING, f"{variant}_learning_{suffix}.png"), dpi=150)


if __name__ == "__main__":
    main()
