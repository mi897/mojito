"""Run a policy in `LocomotionEnv` for one episode and score it, and summarise a policy over the held-out episodes."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .env import EnvConfig, LocomotionEnv, Randomisation


class PolicyMismatch(ValueError):
    """The policy's actions do not mean what the environment takes them to mean (`policy.py`)."""


def config_for(policy, config: EnvConfig | None = None) -> EnvConfig:
    """`config` (default EnvConfig()) with the action mode and IK of `policy`; None is the scripted trot, a zero residual."""
    return replace(config or EnvConfig(), action_mode=getattr(policy, "action_mode", "residual"), ik=getattr(policy, "ik", "analytic"))


def rollout(env: LocomotionEnv, policy, seed: int, command=None, randomise: bool = True, attitude=None) -> dict:
    """One episode. `policy` is None for the scripted trot (zero action) or anything with `.act(observation)`; its
    `action_mode` and `ik` (residual and closed-form if it has none) must be the environment's, else PolicyMismatch.

    Returns return, steps, fell, mean tracking error (m/s, planar velocity against the command), peak torque fraction (the
    largest of the episode), the mean over steps of each step's peak, the share of steps whose peak is above the reward's
    torque-margin threshold, mean action smoothness (|action change|^2), the mean body velocity, and the body's roll and pitch
    in degrees: their means over the steps (positive pitch is nose down) and the means of |angle - set point|.
    """
    wanted = config_for(policy, env.config)
    if (wanted.action_mode, wanted.ik) != (env.config.action_mode, env.config.ik):
        who = "the scripted trot" if policy is None else "the policy"
        raise PolicyMismatch(f"{who} needs action_mode={wanted.action_mode!r}, ik={wanted.ik!r}; the environment has "
                             f"action_mode={env.config.action_mode!r}, ik={env.config.ik!r} (rollout.config_for builds the right one)")
    observation = env.reset(seed, command=command, randomise=randomise, attitude=attitude)
    total, errors, velocities, jerk, step_peaks, unreachable = 0.0, [], [], [], [], []
    previous = np.zeros(12)
    attitudes = []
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
        unreachable.append(info["unreachable_share"])
        attitudes.append((info["roll_rad"], info["pitch_rad"]))
    attitudes = np.degrees(attitudes)
    roll_error, pitch_error = np.mean(np.abs(attitudes - np.degrees(env.attitude_command)), axis=0)
    return {"return": total, "steps": env.step_count, "fell": info["fell"], "tracking_error_m_s": float(np.mean(errors)),
            "peak_torque_fraction": max(step_peaks), "mean_step_peak_torque_fraction": float(np.mean(step_peaks)),
            "share_of_steps_above_margin": float(np.mean(np.array(step_peaks) > env.config.reward.torque_margin_threshold)),
            "action_change": float(np.mean(jerk)), "unreachable_share": float(np.mean(unreachable)), "mean_velocity_m_s": np.mean(velocities, axis=0).tolist(),
            "mean_roll_deg": float(attitudes[:, 0].mean()), "mean_pitch_deg": float(attitudes[:, 1].mean()),
            "roll_error_deg": float(roll_error), "pitch_error_deg": float(pitch_error),
            "attitude_command_deg": np.degrees(env.attitude_command).tolist(), "command": env.command.tolist(), "domain": dict(env.domain)}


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
            "mean_action_change": float(np.mean([r["action_change"] for r in runs])),
            "mean_unreachable_share": float(np.mean([r["unreachable_share"] for r in runs])),
            **{f"mean_{key.removeprefix('mean_')}": float(np.mean([r[key] for r in runs]))
               for key in ("mean_roll_deg", "mean_pitch_deg", "roll_error_deg", "pitch_error_deg")}}


FAST_COMMAND = (0.30, 0.0, 0.0)  # faster than the training range (0.05 to 0.25 m/s)


def held_out_comparison(policy, config, on_episode=None) -> dict:
    """The policy against the scripted trot on the EVAL_SEEDS episodes: randomised as `config` says, on the nominal robot, and
    at FAST_COMMAND. `policy` has `.act(observation)` (an `MLPPolicy`); the environment is the CPU `LocomotionEnv`, in the
    policy's action mode and IK, and the scripted trot's in the residual mode with the closed-form IK. Across action modes the
    returns and action changes are not comparable (the smoothness term is on the action)."""
    rows = {}
    for suffix, settings, options in (("randomised", config, {}),
                                      ("nominal", replace(config, randomisation=Randomisation.none()), {"randomise": False}),
                                      ("fast_command", config, {"command": FAST_COMMAND})):
        for name, controller in (("scripted_trot", None), ("policy", policy)):
            rows[f"{name}_{suffix}"] = summarise(LocomotionEnv(config_for(controller, settings)), controller, on_episode=on_episode,
                                                 **options)
    return rows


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
              f"step peak {row['mean_step_peak_torque_fraction']:.2f}  steps above margin {row['share_of_steps_above_margin']:.3f}  "
              f"pitch {row['mean_pitch_deg']:+.2f} deg (error {row['mean_pitch_error_deg']:.2f})  roll error {row['mean_roll_error_deg']:.2f}")
