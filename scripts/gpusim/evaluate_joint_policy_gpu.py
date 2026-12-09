"""Evaluate joint-target and torque policies (train_joint_policy_gpu.py) on the GPU environment, with two baselines.

Every policy runs one 6 s episode in each of `--worlds` worlds (deterministic: the policy's mean action), under two conditions:
    nominal      the placeholder robot and servo exactly (no randomisation)
    randomised   mass, friction, servo strength, latency, and kp and kd times a random factor in `--gain-range` (log-uniform)
The same conditions for every policy, so a policy trained with fixed gains and one trained with random gains are compared on
equal terms. Baselines: `stand_still` (a joint-target policy that always outputs zero: holds the standing pose) and `scripted_trot`
(the foot-offset environment with a zero residual: the hand-built trot through closed-form IK). Reported per run: episode return,
planar tracking error (m/s), the ratio of mean forward speed to the command, the fraction that fell, the mean and the largest peak
torque as a share of stall, and the body's mean absolute roll and pitch. Policies with learned gains also report the multipliers
they chose (mean, spread, 5th and 95th percentile) per joint kind.

Returns of different action modes differ in the smoothness term (it is on the action), so compare tracking error, falls and torque
first. Writes results/gpusim/joint_policy/evaluation/<name>.json. Needs mujoco, PyTorch, mujoco-warp; a GPU for thousands of worlds
(`--device cpu` works with a few).

    uv run --extra sim --extra gpu-sim python scripts/gpusim/evaluate_joint_policy_gpu.py --weights weights/joint_policy/joint_pd_fixed_seed0.npz --worlds 512
"""
import argparse
import os
from dataclasses import replace

import numpy as np
import torch

from mojito.gpusim.env import BatchedLocomotionEnv
from mojito.locomotion.env import GAIN_RANGE, N_ACTIONS, EnvConfig, Randomisation
from mojito.locomotion.torch_policy import TorchMLPPolicy
from mojito.results import relative_to_root, repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker

JOINT_KINDS = ("abduction", "hip_pitch", "knee")


def conditions(gain_range) -> dict:
    randomised = replace(Randomisation(), kp_scale=tuple(gain_range), kd_scale=tuple(gain_range))
    return {"nominal": Randomisation.none(), "randomised": randomised}


@torch.no_grad()
def run(config: EnvConfig, act, n_worlds: int, seed: int, device: str) -> dict:
    """One episode in each of n_worlds worlds of `config`; `act(observations)` -> (n, config.n_actions) actions."""
    env = BatchedLocomotionEnv(n_worlds, config, seed=seed, device=device)
    torch.manual_seed(seed)
    zeros = lambda: torch.zeros(n_worlds, device=env.torch_device)  # noqa: E731
    total, error, steps, peak, peak_sum, roll_abs, pitch_abs, forward = (zeros() for _ in range(8))
    fell = torch.zeros(n_worlds, dtype=torch.bool, device=env.torch_device)
    finished = torch.zeros_like(fell)
    commands = None
    learned = []
    observations = env.observation()
    for _ in range(env.n_stand_steps + env.n_episode_steps + 2):
        result = env.step(act(observations))
        observations = result.observations
        live = result.valid & ~finished
        if commands is None and bool(result.valid.any()):
            commands = result.commands.clone()  # each world's first episode command (it does not change within an episode)
        weight = live.to(torch.float32)
        total += result.rewards * weight
        error += weight * torch.linalg.norm(result.velocity_body[:, :2] - result.commands[:, :2], dim=-1)
        forward += weight * result.velocity_body[:, 0]
        steps += weight
        peak = torch.maximum(peak, weight * result.peak_torque_fraction)
        peak_sum += weight * result.peak_torque_fraction
        roll, pitch = result.attitude[:, 0], result.attitude[:, 1]
        roll_abs += weight * torch.rad2deg(roll.abs())
        pitch_abs += weight * torch.rad2deg(pitch.abs())
        fell |= result.terminated & live
        if config.learn_gains and bool(live.any()):
            learned.append(torch.cat([env.physics.kp_scale / env.episode_kp_scale[:, None],
                                      env.physics.kd_scale / env.episode_kd_scale[:, None]], dim=-1)[live].cpu())
        finished |= (result.terminated | result.truncated) & live
        if bool(finished.all()):
            break
    count = steps.clamp(min=1)
    moving = commands[:, 0] > 0.05
    out = {
        "worlds": n_worlds, "episode_steps_mean": float(steps.mean()), "fell_fraction": float(fell.float().mean()),
        "mean_return": float(total.mean()), "mean_tracking_error_m_s": float((error / count).mean()),
        "mean_forward_speed_ratio": float(((forward / count)[moving] / commands[moving, 0]).mean()),
        "mean_peak_torque_fraction": float((peak_sum / count).mean()), "largest_peak_torque_fraction": float(peak.max()),
        "mean_abs_roll_deg": float((roll_abs / count).mean()), "mean_abs_pitch_deg": float((pitch_abs / count).mean()),
    }
    if learned:
        samples = torch.cat(learned).numpy()  # (n, 24): kp multipliers then kd multipliers, of the joints in steps taken by the policy
        out["learned_gain_multipliers"] = {}
        for gain, offset in (("kp", 0), ("kd", N_ACTIONS)):
            per_joint = samples[:, offset:offset + N_ACTIONS].reshape(-1, 4, 3)
            out["learned_gain_multipliers"][gain] = {kind: {
                "mean": float(per_joint[..., index].mean()), "std": float(per_joint[..., index].std()),
                "p05": float(np.percentile(per_joint[..., index], 5)), "p95": float(np.percentile(per_joint[..., index], 95))}
                for index, kind in enumerate(JOINT_KINDS)}
        out["learned_gain_multiplier_range_allowed"] = [1.0 / GAIN_RANGE, GAIN_RANGE]
    return out


def policy_runner(path: str, device: str):
    policy = TorchMLPPolicy.load(path, device=device)
    n_outputs = policy.weights[-1].shape[1]
    if policy.action_mode not in ("joint_target", "torque") or n_outputs not in (N_ACTIONS, 3 * N_ACTIONS):
        raise SystemExit(f"{path}: action_mode {policy.action_mode!r} with {n_outputs} outputs is not a joint-target or torque policy")
    config = EnvConfig(action_mode=policy.action_mode, learn_gains=n_outputs == 3 * N_ACTIONS)
    return config, (lambda observations: policy.mean_action(observations))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", nargs="+", default=[], help="weights files of joint_target or torque policies")
    parser.add_argument("--worlds", type=int, default=512)
    parser.add_argument("--seed", type=int, default=1000, help="environment seed (training used small seeds)")
    parser.add_argument("--gain-range", type=float, nargs=2, default=(0.5, 2.0), metavar=("LOW", "HIGH"))
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--name", default="evaluation", help="output file name")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU; --device cpu --worlds 8 works for a check")
    runs = []
    if not args.no_baselines:
        runs.append(("stand_still", EnvConfig(action_mode="joint_target"), lambda observations: torch.zeros(len(observations), N_ACTIONS, device=observations.device)))
        runs.append(("scripted_trot", EnvConfig(action_mode="residual"), lambda observations: torch.zeros(len(observations), N_ACTIONS, device=observations.device)))
    for path in args.weights:
        config, act = policy_runner(repo_path(path), args.device)
        runs.append((os.path.splitext(os.path.basename(path))[0], config, act))
    results = {}
    with ProgressTracker(f"evaluate_joint_policies_{args.name}", total=2 * len(runs), unit="runs", settings=vars(args)) as tracker:
        for name, config, act in runs:
            results[name] = {}
            for condition, randomisation in conditions(args.gain_range).items():
                results[name][condition] = run(replace(config, randomisation=randomisation), act, args.worlds, args.seed, args.device)
                tracker.update(done=sum(len(value) for value in results.values()))
    write_result(results_path("gpusim", "joint_policy", "evaluation", f"{args.name}.json"), {
        "what": "joint-target and torque policies against two baselines on the GPU environment, deterministic actions, one 6 s episode per world, "
                "nominal and randomised conditions (the module docstring). Placeholder robot, servo model and friction.",
        "worlds": args.worlds, "seed": args.seed, "gain_range": list(args.gain_range), "weights": [relative_to_root(repo_path(p)) for p in args.weights],
        "results": results})
    print(f"{'policy':34s} {'condition':10s} {'fell':>5s} {'track err':>9s} {'speed ratio':>11s} {'peak torque (mean/max)':>23s} {'|roll|/|pitch|':>15s} {'return':>8s}")
    for name, by_condition in results.items():
        for condition, r in by_condition.items():
            print(f"{name:34s} {condition:10s} {r['fell_fraction']:5.2f} {r['mean_tracking_error_m_s']:9.3f} {r['mean_forward_speed_ratio']:11.2f} "
                  f"{r['mean_peak_torque_fraction']:11.2f} / {r['largest_peak_torque_fraction']:.2f} {r['mean_abs_roll_deg']:7.1f}/{r['mean_abs_pitch_deg']:.1f} {r['mean_return']:8.1f}")
            if "learned_gain_multipliers" in r:
                for gain, kinds in r["learned_gain_multipliers"].items():
                    print("    learned", gain, "multiplier per joint:", {kind: f"{v['mean']:.2f} (5-95%: {v['p05']:.2f}-{v['p95']:.2f})" for kind, v in kinds.items()})


if __name__ == "__main__":
    main()
