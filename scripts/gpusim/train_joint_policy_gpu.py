"""A neural-network policy that sets the joints itself: no scripted trot, no inverse kinematics (docs/STAGE2.md, "Joint-target policy").

Four experiments, each PPO from scratch on thousands of MuJoCo Warp worlds (`mojito/gpusim`), all with the same observation and reward:

    joint_pd_fixed        the policy sets 12 joint angles; the servo's position loop (the DS3218's own) has its nominal kp and kd
    joint_pd_randomised   the same, with kp and kd multiplied per episode by a random factor (default 0.5 to 2, log-uniform), so the
                          policy must work for whatever gains the real servo has
    joint_pd_learned      the same, and the policy also outputs a multiplier of kp and of kd for every joint (36 outputs; 1/4 to 4
                          times), on top of the randomised ones: what gains would it pick? (A DS3218's gains cannot be set; this
                          shows what they are worth in simulation.)
    torque                no position loop: the policy sets the joint torques as fractions of the stall torque (12 outputs).
                          Not deployable on the DS3218 (no torque input); it is for the later DC-motor robot and as an answer to
                          "does it need PD at all?". The first 0.5 s stand is still held by the position loop, then the policy
                          takes over, starting from the measured holding torque (--no-warm-start to start from zero torque).

Writes weights/joint_policy/<experiment>_seed<seed>.npz (the MLPPolicy layout, loads without PyTorch; every --checkpoint-every
iterations too), results/gpusim/joint_policy/training/<experiment>_training_log_seed<seed>.json and the learning plot. Progress is
tracked live (mojito/training_progress.py; scripts/tracking/watch_training.py). Evaluate with evaluate_joint_policy_gpu.py.
Needs an NVIDIA GPU, mujoco, PyTorch (CUDA build) and `--extra gpu-sim`. Placeholder robot, servo model and friction.

    uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment joint_pd_fixed --iterations 1500
"""
import argparse
import os
import time
from dataclasses import asdict, replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from mojito import palette
from mojito.gpusim.train import GPUPPOSettings, hidden_sizes, train
from mojito.locomotion.env import EnvConfig, Randomisation, RewardWeights
from mojito.locomotion.policy import MLPPolicy
from mojito.results import relative_to_root, repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker

EXPERIMENTS = ("joint_pd_fixed", "joint_pd_randomised", "joint_pd_learned", "torque")


def environment_config(experiment: str, gain_range, reward: RewardWeights, forward_speed=None) -> EnvConfig:
    """The `EnvConfig` of an experiment (the module docstring). `forward_speed` (low, high) m/s narrows the commanded forward
    speed (default: the environment's 0.05 to 0.25), for example to start with slow commands and continue wider with --init."""
    randomised = replace(Randomisation(), kp_scale=tuple(gain_range), kd_scale=tuple(gain_range))
    command_range = EnvConfig.command_range if forward_speed is None else (tuple(forward_speed), *EnvConfig.command_range[1:])
    common = dict(reward=reward, command_range=command_range)
    if experiment == "joint_pd_fixed":
        return EnvConfig(action_mode="joint_target", **common)
    if experiment == "joint_pd_randomised":
        return EnvConfig(action_mode="joint_target", randomisation=randomised, **common)
    if experiment == "joint_pd_learned":
        return EnvConfig(action_mode="joint_target", learn_gains=True, randomisation=randomised, **common)
    return EnvConfig(action_mode="torque", **common)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--iterations", type=int, default=1500)
    parser.add_argument("--worlds", type=int, default=GPUPPOSettings.n_worlds)
    parser.add_argument("--steps-per-world", type=int, default=GPUPPOSettings.steps_per_world)
    parser.add_argument("--learning-rate", "--lr", type=float, default=GPUPPOSettings.learning_rate)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128, 128], help="layer sizes of the policy and value networks")
    parser.add_argument("--initial-std-rad", type=float, default=0.15, help="exploration in rad of joint angle (joint-angle experiments)")
    parser.add_argument("--initial-log-std", type=float, default=-1.0, help="log of the exploration std of a torque policy, in stall fractions")
    parser.add_argument("--initial-gain-log-std", type=float, default=-1.0, help="the same for the gain outputs (action units)")
    parser.add_argument("--gain-range", type=float, nargs=2, default=(0.5, 2.0), metavar=("LOW", "HIGH"),
                        help="the per-episode multiplier of kp and kd in the randomised and learned experiments")
    parser.add_argument("--forward-speed", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="commanded forward speed range in m/s (default 0.05 0.25); a narrower start, then --init with the default, is a curriculum")
    parser.add_argument("--no-warm-start", action="store_true", help="torque: start from zero torque instead of the measured holding torque")
    parser.add_argument("--torque-margin-weight", type=float, default=RewardWeights.torque_margin)
    parser.add_argument("--init", help="weights file to continue from (the same experiment's)")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="iterations between saved checkpoints (0: only at the end)")
    parser.add_argument("--device", default="cuda", help="cuda for real runs; cpu only for a smoke test (a few worlds, a few iterations)")
    parser.add_argument("--tag", default="", help="added to the output names")
    parser.add_argument("--verbose", action="store_true", help="print every iteration's line as well as the progress line")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (torch.cuda.is_available() is False); --device cpu --worlds 4 --iterations 2 is a smoke test")
    device_name = torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu"
    print(f"torch {torch.__version__}, {device_name}")

    config = environment_config(args.experiment, args.gain_range, RewardWeights(torque_margin=args.torque_margin_weight), args.forward_speed)
    settings = GPUPPOSettings(
        n_worlds=args.worlds, steps_per_world=args.steps_per_world, learning_rate=args.learning_rate, hidden=tuple(args.hidden),
        initial_log_std=args.initial_log_std, initial_gain_log_std=args.initial_gain_log_std,
        initial_std_rad=args.initial_std_rad if config.action_mode == "joint_target" else None,
        torque_warm_start=config.action_mode == "torque" and not args.no_warm_start)
    init = None
    if args.init:
        init = repo_path(args.init)
        settings = replace(settings, hidden=hidden_sizes(MLPPolicy.load(init)))
    name = f"{args.experiment}{'_' + args.tag if args.tag else ''}_seed{args.seed}"
    weights_folder = repo_path("weights", "joint_policy")
    os.makedirs(weights_folder, exist_ok=True)
    weights_path = os.path.join(weights_folder, f"{name}.npz")

    def save_checkpoint(policy, iteration):
        policy.save(os.path.join(weights_folder, f"{name}_checkpoint.npz"))

    started = time.time()
    with ProgressTracker(f"train_joint_{name}", total=args.iterations, unit="iterations",
                         settings={**vars(args), **asdict(settings), "device_name": device_name}) as tracker:
        tracker.note(f"{args.experiment}: {args.iterations} iterations on {settings.n_worlds} worlds (the first compiles the Warp kernels "
                     "and captures the CUDA graph); watch with scripts/tracking/watch_training.py")
        policy, history = train(config, settings, iterations=args.iterations, seed=args.seed, device=args.device,
                                log=print if args.verbose else (lambda line: None), tracker=tracker, init=init,
                                checkpoint=save_checkpoint if args.checkpoint_every else None, checkpoint_every=args.checkpoint_every or 1)
    training_seconds = time.time() - started
    policy.save(weights_path)
    write_result(results_path("gpusim", "joint_policy", "training", f"{name}_training_log.json"), {
        "what": f"PPO from scratch on the GPU environment (MuJoCo Warp): {args.experiment}. The policy sets the joints itself (no scripted "
                "trot, no inverse kinematics). Placeholder robot, servo model and friction (docs/STAGE2.md, 'Joint-target policy').",
        "experiment": args.experiment, "torch": torch.__version__, "device_name": device_name, "training_seconds": training_seconds,
        "iterations": args.iterations, "seed": args.seed, "weights": relative_to_root(weights_path), "settings": asdict(settings),
        "action_mode": config.action_mode, "learn_gains": config.learn_gains, "randomisation": vars(config.randomisation),
        "reward_weights": vars(config.reward), "samples": history[-1]["samples"], "history": history})

    rows = [row for row in history if row["mean_return"] is not None]
    figure, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    panels = (("mean_return", "episode return", palette.BLUE), ("mean_tracking_error_m_s", "tracking error, m/s", palette.ORANGE),
              ("fell_fraction", "fraction of episodes that fell", palette.PURPLE), ("mean_peak_torque_fraction", "peak torque / stall", palette.AQUA))
    for index, (axis, (key, label, colour)) in enumerate(zip(axes.ravel(), panels)):
        axis.plot([row["samples"] for row in rows], [row[key] for row in rows], color=colour, **palette.line_look(index, len(rows), 4))
        axis.set_ylabel(label, color=palette.INK)
    for axis in axes[1]:
        axis.set_xlabel("environment steps (valid samples)", color=palette.INK)
    figure.suptitle(f"{args.experiment}, seed {args.seed}", color=palette.INK)
    figure.tight_layout()
    figure.savefig(results_path("gpusim", "joint_policy", "training", f"{name}_learning.png"), dpi=150)
    print(f"training took {training_seconds / 60:.1f} min; weights {relative_to_root(weights_path)}")


if __name__ == "__main__":
    main()
