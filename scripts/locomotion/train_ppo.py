"""Work package 7: train the residual foot-offset policy with PPO (PyTorch; network on CUDA when available, physics on CPU
worker processes), then compare it with the scripted trot on the same held-out episodes as `train_policy.py`.

Writes, per seed: weights/locomotion_policy_ppo_seed<seed>.npz (the `MLPPolicy` layout, loads without PyTorch),
results/locomotion/ppo_training_log_seed<seed>.json, ppo_eval_seed<seed>.json and ppo_learning_seed<seed>.png.
Needs mujoco and torch. Placeholder robot, servo model and friction throughout.

    uv run --extra sim python scripts/locomotion/train_ppo.py [--iterations 300] [--envs 8] [--device auto|cuda|cpu] [--seed 0]
"""
import argparse
import time
from dataclasses import asdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mojito.locomotion.env import EnvConfig, LocomotionEnv, Randomisation
from mojito.locomotion.ppo import PPOSettings, train
from mojito.locomotion.rollout import EVAL_SEEDS, summarise
from mojito.locomotion.torch_policy import resolve_device
from mojito.palette import BLUE, GREY, INK
from mojito.results import repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker

FAST_COMMAND = (0.30, 0.0, 0.0)  # faster than the training range (0.05 to 0.25 m/s), as in train_policy.py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=300)
    parser.add_argument("--envs", type=int, default=8, help="environments, one CPU worker process each")
    parser.add_argument("--steps-per-env", type=int, default=PPOSettings.steps_per_env)
    parser.add_argument("--learning-rate", "--lr", type=float, default=PPOSettings.learning_rate)
    parser.add_argument("--device", default="auto", help="auto (CUDA if available), cuda or cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-eval", action="store_true", help="skip the held-out comparison (a quick pipeline check)")
    args = parser.parse_args()
    device = resolve_device(args.device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    print(f"torch {torch.__version__}, device {device} ({device_name})")

    config = EnvConfig()
    settings = PPOSettings(n_envs=args.envs, steps_per_env=args.steps_per_env, learning_rate=args.learning_rate)
    started = time.time()
    with ProgressTracker(f"train_ppo_seed{args.seed}", total=args.iterations, unit="iterations",
                         settings={**vars(args), **asdict(settings)}) as tracker:
        policy, history = train(config, settings, iterations=args.iterations, seed=args.seed, device=str(device),
                                log=lambda line: None, tracker=tracker)
    training_seconds = time.time() - started
    suffix = f"seed{args.seed}"
    policy.save(repo_path("weights", f"locomotion_policy_ppo_{suffix}.npz"))
    run = {"torch": torch.__version__, "device": str(device), "device_name": device_name, "training_seconds": training_seconds,
           "iterations": args.iterations, "seed": args.seed, "settings": asdict(settings)}
    write_result(results_path("locomotion", f"ppo_training_log_{suffix}.json"), {
        "what": "PPO training of the residual foot-offset policy (docs/STAGE2.md, work package 7)", **run, "history": history})

    figure, axis = plt.subplots(figsize=(6, 3.5))
    rows = [row for row in history if row["mean_return"] is not None]
    axis.plot([row["samples"] for row in rows], [row["mean_return"] for row in rows], color=BLUE, label="training episodes (sampled actions)")
    if not args.no_eval:
        numpy_policy = policy.to_numpy()  # evaluate the deterministic mean through the NumPy policy, as the ES result is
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
        write_result(results_path("locomotion", f"ppo_eval_{suffix}.json"), {
            "what": "PPO policy against the scripted trot on held-out episodes (40 seeds each), placeholder robot and servo",
            **run, "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "command_range": config.command_range,
            "fast_command": FAST_COMMAND, "randomisation": vars(config.randomisation), "reward_weights": vars(config.reward),
            "results": evaluation})
        axis.axhline(evaluation["scripted_trot_randomised"]["mean_return"], color=GREY, linestyle="--", label="scripted trot (held-out)")
    axis.set_xlabel("environment steps", color=INK)
    axis.set_ylabel("episode return", color=INK)
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(results_path("locomotion", f"ppo_learning_{suffix}.png"), dpi=150)


if __name__ == "__main__":
    main()
