"""Work package 7 on the GPU: PPO with thousands of MuJoCo Warp worlds (mojito/gpusim), then the same held-out comparison as
scripts/locomotion/train_policy.py, run on the CPU LocomotionEnv (float64 MuJoCo, the reference environment).

Writes, per seed: weights/locomotion_policy_ppo_gpu<_tag>_seed<seed>.npz (the MLPPolicy layout, loads without PyTorch),
results/gpusim/ppo/training/ppo_gpu<_tag>_training_log_seed<seed>.json and ppo_gpu<_tag>_learning_seed<seed>.png,
results/gpusim/ppo/evaluation/ppo_gpu<_tag>_eval_seed<seed>.json.
`--tag` names a variant (for example `margin`), so its files do not overwrite another variant's. `--group` names the
folder the files go to instead: weights/<group>/ and results/gpusim/<group>/{training,evaluation}/ (`ppo`, the default,
keeps the weights in weights/ itself). The foot-position policy (docs/STAGE2.md, package 7) is `--action absolute`, with
`--ik`, `--init` (start from a saved policy), `--value-warmup` and `--initial-std-mm` (mojito/gpusim/train.py).
Progress is tracked live (mojito/training_progress.py; watch with scripts/tracking/watch_training.py), the evaluation as a
run of its own; `--verbose` also prints every iteration's line.
Needs an NVIDIA GPU, mujoco, PyTorch (CUDA build) and `--extra gpu-sim`. Placeholder robot, servo model and friction.

    uv run --extra sim --extra gpu-sim python scripts/gpusim/train_ppo_gpu.py [--iterations 500] [--worlds 4096] [--seed 0] [--tag margin]
"""
import argparse
import math
import os
import time
from dataclasses import asdict, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mojito.gpusim.train import GPUPPOSettings, hidden_sizes, train
from mojito.locomotion.env import ACTION_MODES, IK_CHOICES, EnvConfig, RewardWeights
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, FAST_COMMAND, print_comparison, tracked_comparison
from mojito.palette import BLUE, GREY, INK
from mojito.results import relative_to_root, repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--worlds", type=int, default=GPUPPOSettings.n_worlds)
    parser.add_argument("--steps-per-world", type=int, default=GPUPPOSettings.steps_per_world)
    parser.add_argument("--learning-rate", "--lr", type=float, default=GPUPPOSettings.learning_rate)
    parser.add_argument("--policy-learning-rate", type=float, help="for the policy alone (default: --learning-rate)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tag", default="", help="variant name put in every output file name")
    parser.add_argument("--torque-margin-weight", type=float, default=RewardWeights.torque_margin)
    parser.add_argument("--torque-margin-threshold", type=float, default=RewardWeights.torque_margin_threshold)
    parser.add_argument("--smooth-weight", type=float, default=RewardWeights.smooth,
                        help="reward weight of the smoothness term: -weight * |action - previous action|^2")
    parser.add_argument("--attitude-weight", type=float, default=RewardWeights.attitude,
                        help="reward weight of tracking the roll and pitch set point (0: no such term)")
    parser.add_argument("--attitude-range-degrees", type=float, nargs=2, default=(0.0, 0.0), metavar=("ROLL", "PITCH"),
                        help="set points are drawn within plus and minus these (0 0: level)")
    parser.add_argument("--action", choices=ACTION_MODES, default=EnvConfig.action_mode)
    parser.add_argument("--ik", choices=IK_CHOICES, default=EnvConfig.ik)
    parser.add_argument("--init", help="weights file to start from (default: a new policy)")
    parser.add_argument("--hidden", type=int, nargs="+", default=list(GPUPPOSettings.hidden), help="layer sizes of a new policy")
    parser.add_argument("--initial-std-mm", type=float, help="exploration spread in mm of foot position (--action absolute)")
    parser.add_argument("--value-warmup", type=int, default=0, help="first iterations (of --iterations) that fit the value network only")
    parser.add_argument("--group", default="ppo", help="output folder under results/gpusim/ and weights/")
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out comparison on the CPU environment")
    parser.add_argument("--verbose", action="store_true", help="print every iteration's line as well as the progress line")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (torch.cuda.is_available() is False)")
    device_name = torch.cuda.get_device_name(0)
    print(f"torch {torch.__version__}, {device_name}")

    config = EnvConfig(reward=RewardWeights(torque_margin=args.torque_margin_weight, torque_margin_threshold=args.torque_margin_threshold,
                                            attitude=args.attitude_weight, smooth=args.smooth_weight),
                       attitude_command_range=tuple((-math.radians(limit), math.radians(limit)) for limit in args.attitude_range_degrees),
                       action_mode=args.action, ik=args.ik)
    settings = GPUPPOSettings(n_worlds=args.worlds, steps_per_world=args.steps_per_world, learning_rate=args.learning_rate,
                              hidden=tuple(args.hidden), initial_std_mm=args.initial_std_mm, policy_learning_rate=args.policy_learning_rate, value_warmup_iterations=args.value_warmup)
    init = None
    if args.init:
        init = repo_path(args.init)
        settings = replace(settings, hidden=hidden_sizes(MLPPolicy.load(init)))
    group = args.group.split("/")
    training, evaluation_folder = ("gpusim", *group, "training"), ("gpusim", *group, "evaluation")
    weights_folder = repo_path("weights", *([] if args.group == "ppo" else group))
    variant = f"ppo_gpu_{args.tag}" if args.tag else "ppo_gpu"
    suffix = f"seed{args.seed}"
    started = time.time()
    description = {"action_mode": args.action, "ik": args.ik, "initialised_from": relative_to_root(init) if init else None,
                   "initial_std_mm": args.initial_std_mm, "value_warmup_iterations": args.value_warmup,
                   "attitude_command_range_rad": config.attitude_command_range}
    os.makedirs(weights_folder, exist_ok=True)
    with ProgressTracker(f"train_{variant}_{suffix}", total=args.iterations, unit="iterations",
                         settings={**vars(args), **asdict(settings), "device_name": device_name}) as tracker:
        tracker.note(f"{args.iterations} iterations on {settings.n_worlds} worlds (the first compiles the Warp kernels and captures "
                     "the CUDA graph); watch with scripts/tracking/watch_training.py")
        policy, history = train(config, settings, iterations=args.iterations, seed=args.seed, device="cuda",
                                log=print if args.verbose else (lambda line: None), tracker=tracker, init=init)
    training_seconds = time.time() - started
    policy.save(os.path.join(weights_folder, f"locomotion_policy_{variant}_{suffix}.npz"))
    run = {"torch": torch.__version__, "device_name": device_name, "training_seconds": training_seconds, "iterations": args.iterations,
           "seed": args.seed, "tag": args.tag, **description, "settings": asdict(settings), "samples": history[-1]["samples"]}
    kind = "residual foot-offset" if args.action == "residual" else "foot-position"
    write_result(results_path(*training, f"{variant}_training_log_{suffix}.json"), {
        "what": f"PPO on the GPU environment (MuJoCo Warp), {kind} policy (docs/STAGE2.md, work package 7)",
        **run, "history": history})

    figure, axis = plt.subplots(figsize=(6, 3.5))
    rows = [row for row in history if row["mean_return"] is not None]
    axis.plot([row["samples"] for row in rows], [row["mean_return"] for row in rows], color=BLUE, label="training episodes (sampled actions)")
    if not args.no_eval:
        print(f"training took {training_seconds / 60:.1f} min; evaluating on the CPU environment (6 x 40 episodes)")
        evaluation = tracked_comparison(policy.to_numpy(), config, f"evaluate_{variant}_{suffix}")
        print_comparison(evaluation)
        write_result(results_path(*evaluation_folder, f"{variant}_eval_{suffix}.json"), {
            "what": "GPU-trained PPO policy against the scripted trot on held-out episodes (40 seeds each) of the CPU environment",
            **run, "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "command_range": config.command_range,
            "fast_command": FAST_COMMAND, "randomisation": vars(config.randomisation), "reward_weights": vars(config.reward),
            "results": evaluation})
        # the CPU environment's return over 300 policy steps; training episodes also count 300, so the scales match
        if args.action == "residual":  # across action modes returns do not compare: the smoothness term is on the action
            axis.axhline(evaluation["scripted_trot_randomised"]["mean_return"], color=GREY, linestyle="--", label="scripted trot (held-out)")
    axis.set_xlabel("environment steps (valid samples)", color=INK)
    axis.set_ylabel("episode return", color=INK)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(results_path(*training, f"{variant}_learning_{suffix}.png"), dpi=150)


if __name__ == "__main__":
    main()
