"""Run a policy in `LocomotionEnv` for one episode and score it, and summarise a policy over the held-out episodes."""
from __future__ import annotations

import numpy as np

from .env import LocomotionEnv


def rollout(env: LocomotionEnv, policy, seed: int, command=None, randomise: bool = True) -> dict:
    """One episode. `policy` is None for the scripted trot (zero action) or anything with `.act(observation)`.

    Returns return, steps, fell, mean tracking error (m/s, planar velocity against the command), peak torque fraction (the
    largest of the episode), the mean over steps of each step's peak, the share of steps whose peak is above the reward's
    torque-margin threshold, mean action smoothness (|action change|^2) and the mean body velocity.
    """
    observation = env.reset(seed, command=command, randomise=randomise)
    total, errors, velocities, jerk, step_peaks = 0.0, [], [], [], []
    previous = np.zeros(12)
    done, info = False, {}
    while not done:
        action = np.zeros(12) if policy is None else policy.act(observation)
        observation, reward, done, info = env.step(action)
        total += reward
        errors.append(np.linalg.norm(info["velocity_body"][:2] - env.command[:2]))
        velocities.append(info["velocity_body"])
        jerk.append(float(np.sum((np.asarray(action) - previous) ** 2)))
        previous = np.asarray(action)
        step_peaks.append(info["peak_torque_fraction"])
    return {"return": total, "steps": env.step_count, "fell": info["fell"], "tracking_error_m_s": float(np.mean(errors)),
            "peak_torque_fraction": max(step_peaks), "mean_step_peak_torque_fraction": float(np.mean(step_peaks)),
            "share_of_steps_above_margin": float(np.mean(np.array(step_peaks) > env.config.reward.torque_margin_threshold)),
            "action_change": float(np.mean(jerk)), "mean_velocity_m_s": np.mean(velocities, axis=0).tolist(),
            "command": env.command.tolist(), "domain": dict(env.domain)}


EVAL_SEEDS = range(10_000, 10_040)  # held-out episodes: training draws its seeds from separate random streams


def summarise(env: LocomotionEnv, policy, seeds=EVAL_SEEDS, on_episode=None, **rollout_options) -> dict:
    """Means over the episodes `seeds` of `rollout`: return, falls, tracking error, peak torque fraction, action change."""
    runs = []
    for seed in seeds:
        runs.append(rollout(env, policy, seed, **rollout_options))
        if on_episode is not None:
            on_episode(runs[-1])
    return {"episodes": len(runs), "mean_return": float(np.mean([r["return"] for r in runs])),
            "fell_fraction": float(np.mean([r["fell"] for r in runs])),
            "mean_tracking_error_m_s": float(np.mean([r["tracking_error_m_s"] for r in runs])),
            "mean_peak_torque_fraction": float(np.mean([r["peak_torque_fraction"] for r in runs])),
            "mean_step_peak_torque_fraction": float(np.mean([r["mean_step_peak_torque_fraction"] for r in runs])),
            "share_of_steps_above_margin": float(np.mean([r["share_of_steps_above_margin"] for r in runs])),
            "mean_action_change": float(np.mean([r["action_change"] for r in runs]))}


FAST_COMMAND = (0.30, 0.0, 0.0)  # faster than the training range (0.05 to 0.25 m/s)


def held_out_comparison(policy, config, on_episode=None) -> dict:
    """The policy against the scripted trot on the EVAL_SEEDS episodes: randomised as `config` says, on the nominal robot, and
    at FAST_COMMAND. `policy` has `.act(observation)` (an `MLPPolicy`); the environment is the CPU `LocomotionEnv`."""
    from .env import EnvConfig, LocomotionEnv, Randomisation
    env = LocomotionEnv(config)
    nominal = LocomotionEnv(EnvConfig(**{**vars(config), "randomisation": Randomisation.none()}))
    return {"scripted_trot_randomised": summarise(env, None, on_episode=on_episode),
            "policy_randomised": summarise(env, policy, on_episode=on_episode),
            "scripted_trot_nominal": summarise(nominal, None, on_episode=on_episode, randomise=False),
            "policy_nominal": summarise(nominal, policy, on_episode=on_episode, randomise=False),
            "scripted_trot_fast_command": summarise(env, None, on_episode=on_episode, command=FAST_COMMAND),
            "policy_fast_command": summarise(env, policy, on_episode=on_episode, command=FAST_COMMAND)}


N_COMPARISON_EPISODES = 6 * len(EVAL_SEEDS)


def tracked_comparison(policy, config, name: str) -> dict:
    """`held_out_comparison` as a tracked run (`training_progress`) of its own, counted in episodes."""
    from ..training_progress import ProgressTracker
    with ProgressTracker(name, total=N_COMPARISON_EPISODES, unit="episodes") as tracker:
        count = 0

        def on_episode(run):
            nonlocal count
            count += 1
            tracker.update(done=count, episode_return=run["return"], tracking_error_m_s=run["tracking_error_m_s"],
                           peak_torque_fraction=run["peak_torque_fraction"], fell=float(run["fell"]))

        return held_out_comparison(policy, config, on_episode)


def print_comparison(evaluation: dict) -> None:
    for name, row in evaluation.items():
        print(f"{name:30s} return {row['mean_return']:7.1f}  fell {row['fell_fraction']:.2f}  "
              f"tracking error {row['mean_tracking_error_m_s']:.3f} m/s  peak torque {row['mean_peak_torque_fraction']:.2f}  "
              f"step peak {row['mean_step_peak_torque_fraction']:.2f}  steps above margin {row['share_of_steps_above_margin']:.3f}")
