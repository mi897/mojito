"""Work package 7 on the GPU: PPO with thousands of MuJoCo Warp worlds (mojito/gpusim), then the same held-out comparison as
scripts/locomotion/train_policy.py, run on the CPU LocomotionEnv (float64 MuJoCo, the reference environment).

Writes, per seed: weights/loco_policy_ppo_gpu_seed<seed>.npz (the MLPPolicy layout, loads without PyTorch),
results/gpusim/ppo_gpu_training_log_seed<seed>.json, ppo_gpu_eval_seed<seed>.json and ppo_gpu_learning_seed<seed>.png.
Needs an NVIDIA GPU, mujoco, PyTorch (CUDA build) and `--extra gpu-sim`. Placeholder robot, servo model and friction.

    uv run --extra sim --extra gpu-sim python scripts/gpusim/train_ppo_gpu.py [--iterations 500] [--worlds 4096] [--seed 0]
"""
import argparse
import time
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mojito.gpusim.train import GPUPPOSettings, train
from mojito.locomotion.env import EnvConfig, LocomotionEnv, Randomisation
from mojito.locomotion.rollout import EVAL_SEEDS, summarise
from mojito.palette import BLUE, GREY, INK
from mojito.results import repo_path, results_path, write_result

FAST_COMMAND = (0.30, 0.0, 0.0)  # faster than the training range (0.05 to 0.25 m/s), as in train_policy.py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--worlds", type=int, default=GPUPPOSettings.n_worlds)
    parser.add_argument("--steps-per-world", type=int, default=GPUPPOSettings.steps_per_world)
    parser.add_argument("--learning-rate", "--lr", type=float, default=GPUPPOSettings.learning_rate)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out comparison on the CPU environment")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (torch.cuda.is_available() is False)")
    device_name = torch.cuda.get_device_name(0)
    print(f"torch {torch.__version__}, {device_name}")

    config = EnvConfig()
    settings = GPUPPOSettings(n_worlds=args.worlds, steps_per_world=args.steps_per_world, learning_rate=args.learning_rate)
    started = time.time()
    policy, history = train(config, settings, iterations=args.iterations, seed=args.seed, device="cuda")
    training_seconds = time.time() - started
    suffix = f"seed{args.seed}"
    policy.save(repo_path("weights", f"loco_policy_ppo_gpu_{suffix}.npz"))
    run = {"torch": torch.__version__, "device_name": device_name, "training_seconds": training_seconds, "iterations": args.iterations,
           "seed": args.seed, "settings": asdict(settings), "samples": history[-1]["samples"]}
    write_result(results_path("gpusim", f"ppo_gpu_training_log_{suffix}.json"), {
        "what": "PPO on the GPU environment (MuJoCo Warp), residual foot-offset policy (docs/STAGE2.md, work package 7)",
        **run, "history": history})

    figure, axis = plt.subplots(figsize=(6, 3.5))
    rows = [row for row in history if row["mean_return"] is not None]
    axis.plot([row["samples"] for row in rows], [row["mean_return"] for row in rows], color=BLUE, label="training episodes (sampled actions)")
    if not args.no_eval:
        numpy_policy = policy.to_numpy()
        env = LocomotionEnv(config)
        nominal = LocomotionEnv(EnvConfig(randomisation=Randomisation.none()))
        evaluation = {"scripted_trot_randomised": summarise(env, None), "policy_randomised": summarise(env, numpy_policy),
                      "scripted_trot_nominal": summarise(nominal, None, randomise=False),
                      "policy_nominal": summarise(nominal, numpy_policy, randomise=False),
                      "scripted_trot_fast_command": summarise(env, None, command=FAST_COMMAND),
                      "policy_fast_command": summarise(env, numpy_policy, command=FAST_COMMAND)}
        for name, row in evaluation.items():
            print(f"{name:30s} return {row['mean_return']:7.1f}  fell {row['fell_fraction']:.2f}  "
                  f"tracking error {row['mean_tracking_error_m_s']:.3f} m/s  peak torque {row['mean_peak_torque_fraction']:.2f}")
        write_result(results_path("gpusim", f"ppo_gpu_eval_{suffix}.json"), {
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
    figure.savefig(results_path("gpusim", f"ppo_gpu_learning_{suffix}.png"), dpi=150)


if __name__ == "__main__":
    main()
