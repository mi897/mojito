"""Imitation of a residual expert by a foot-position (absolute) policy on the GPU environment: behaviour cloning, then DAgger
(plan: docs/STAGE2.md, package 7, step 5).

The environment runs in the absolute action mode, so its observation is already what the student sees. The expert was
trained in the residual mode, and one part of its observation differs: the previous action, which for the expert is its own
previous residual. `ExpertLabeller` keeps that beside the environment and puts it back before asking the expert, whoever is
driving. The expert's foot target is then written as an absolute action, the label:

    expert_feet = scripted_trot_target + ACTION_SCALE expert_action
    label       = (expert_feet - standing_feet) / FOOT_HALF_RANGE,   clipped to [-1, 1]

Behaviour cloning drives the environment with the label; DAgger drives it with the student's action; the labels are made the
same way in both. Only the action is copied, never ground truth. `tests/gpusim/test_imitation.py` checks the expert's view
against a residual environment.
"""
from __future__ import annotations

import math

import torch

from ..locomotion.env import ACTION_SCALE, CONTROL_PERIOD, N_ACTIONS, PREVIOUS_ACTION_SLICE, RAMP_TIME
from . import kinematics
from .env import BatchedLocomotionEnv


class ExpertLabeller:
    """The residual expert's answer for every world of an absolute-mode `BatchedLocomotionEnv`.

    expert   a residual-mode `TorchMLPPolicy` on the environment's device
    Use `label()` before each environment step and `advance(result)` after it."""

    def __init__(self, env: BatchedLocomotionEnv, expert):
        if env.config.action_mode != "absolute" or expert.action_mode != "residual":
            raise ValueError("ExpertLabeller needs an absolute-mode environment and a residual expert")
        self.env, self.expert = env, expert
        self.reset()

    def reset(self) -> None:
        """Forget the expert's previous actions (all worlds start a new episode)."""
        self.previous_action = torch.zeros(self.env.n_worlds, N_ACTIONS, device=self.env.torch_device)
        self._action = None

    def expert_observation(self):
        """(n, N_OBSERVATIONS) the environment's observation with the expert's own previous action in it."""
        observation = self.env.observation().clone()
        observation[:, PREVIOUS_ACTION_SLICE] = self.previous_action
        return observation

    @torch.no_grad()
    def label(self):
        """(labels (n, 12) in [-1, 1], expert foot targets (n, 4, 3) in m) at the environment's current state."""
        env = self.env
        self._action = torch.clamp(self.expert.mean_action(self.expert_observation()), -1.0, 1.0)
        policy_time = (env.step_in_episode - env.n_stand_steps).clamp(min=0).to(torch.float32) * CONTROL_PERIOD
        scripted = kinematics.commanded_feet(env.config.gait, env.home, policy_time, RAMP_TIME, env.commands[:, :2], env.commands[:, 2])
        feet = scripted + ACTION_SCALE * self._action.reshape(-1, 4, 3)
        labels = ((feet - env.home) / env.foot_half_range).reshape(-1, N_ACTIONS)
        return torch.clamp(labels, -1.0, 1.0), feet

    def advance(self, result) -> None:
        """After `env.step`: remember the expert's action where the step was a policy step, forget it where an episode ended."""
        previous = torch.where(result.valid[:, None], self._action, self.previous_action)
        ended = result.terminated | result.truncated
        self.previous_action = torch.where(ended[:, None], torch.zeros_like(previous), previous)


def _behaviour(result) -> dict:
    """How the robots behaved in one environment step, over the worlds that were policy steps: functions, read lazily."""
    def mean(values):  # None (nothing to report) while every world is still standing
        return lambda: values[result.valid].mean() if result.valid.any() else None

    return {"step_tracking_error_m_s": mean(torch.linalg.norm(result.velocity_body[:, :2] - result.commands[:, :2], dim=-1)),
            "step_peak_torque_fraction": mean(result.peak_torque_fraction),
            "step_fallen_worlds": lambda: result.terminated.sum()}


@torch.no_grad()
def collect(env: BatchedLocomotionEnv, labeller: ExpertLabeller, n_steps: int, student=None, on_progress=None):
    """`n_steps` environment steps, driven by the expert (`student` None: behaviour cloning) or by the student's mean action
    (DAgger). Returns (observations (m, N_OBSERVATIONS), labels (m, 12)) of the policy steps, on the device.

    on_progress(done, total, metrics), here and in `fit` and `evaluate_episode`, is called often; metrics are functions, to be
    read only when wanted (reading one synchronises with the GPU)."""
    observations, labels = [], []
    for step in range(n_steps):
        observation = env.observation()
        label, _ = labeller.label()
        result = env.step(label if student is None else student.mean_action(observation))
        labeller.advance(result)
        observations.append(observation[result.valid])
        labels.append(label[result.valid])
        if on_progress is not None:
            on_progress(step + 1, n_steps, _behaviour(result))
    return torch.cat(observations), torch.cat(labels)


def fit(student, observations, labels, epochs: int, batch_size: int, learning_rate: float, generator, on_progress=None) -> float:
    """Regress the student's mean action on the labels: Adam on mean((action - label)^2), the learning rate falling along a
    half cosine to 1% of `learning_rate`. Returns the mean loss of the last epoch."""
    optimiser = torch.optim.Adam([*student.weights, *student.biases], lr=learning_rate)
    n_samples = observations.shape[0]
    batch_size = min(batch_size, n_samples)
    n_updates = epochs * (n_samples // batch_size)
    update, last = 0, 0.0
    for _ in range(epochs):
        order = torch.randperm(n_samples, generator=generator, device=observations.device)
        total, count = torch.zeros((), device=observations.device), 0
        for start in range(0, n_samples - batch_size + 1, batch_size):
            index = order[start:start + batch_size]
            for group in optimiser.param_groups:
                group["lr"] = learning_rate * (0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * update / n_updates)))
            loss = torch.mean((student.mean_action(observations[index]) - labels[index]) ** 2)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total, count, update = total + loss.detach(), count + 1, update + 1
            if on_progress is not None:
                on_progress(update, n_updates, {"imitation_loss": loss.detach(), "learning_rate": optimiser.param_groups[0]["lr"]})
        last = float(total) / count
    return last


@torch.no_grad()
def foot_errors_mm(env: BatchedLocomotionEnv, student, observations, labels):
    """(m, 4) distance in mm between the student's foot target and the expert's, per sample and foot."""
    difference = (student.mean_action(observations) - labels).reshape(-1, 4, 3) * env.foot_half_range
    return torch.linalg.norm(difference, dim=-1) * 1000.0


@torch.no_grad()
def evaluate_episode(env: BatchedLocomotionEnv, labeller: ExpertLabeller, seed: int, student=None, on_progress=None) -> dict:
    """One full episode in every world from the same seeded start each call, driven by the student (None: the expert).

    Measures, over each world's first episode: the planar velocity tracking error (m/s), the share of worlds that fell, and
    how far the driver's foot target is from the expert's in the states it reaches (mm). Returns the numbers and the states."""
    env.generator.manual_seed(seed)
    env.reset(torch.ones(env.n_worlds, dtype=torch.bool, device=env.torch_device))
    labeller.reset()
    running = torch.ones(env.n_worlds, dtype=torch.bool, device=env.torch_device)
    error_sum, steps, fell = 0.0, 0, 0
    observations, labels = [], []
    n_steps = env.n_stand_steps + env.n_episode_steps
    for step in range(n_steps):
        observation = env.observation()
        label, _ = labeller.label()
        result = env.step(label if student is None else student.mean_action(observation))
        labeller.advance(result)
        sample = running & result.valid
        error_sum += float(torch.linalg.norm(result.velocity_body[sample, :2] - result.commands[sample, :2], dim=-1).sum())
        steps += int(sample.sum())
        fell += int((running & result.terminated).sum())
        observations.append(observation[sample])
        labels.append(label[sample])
        running = running & ~(result.terminated | result.truncated)
        if on_progress is not None:
            on_progress(step + 1, n_steps, _behaviour(result))
    observations, labels = torch.cat(observations), torch.cat(labels)
    measures = {"tracking_error_m_s": error_sum / steps, "fell_fraction": fell / env.n_worlds, "policy_steps": steps}
    if student is not None:
        errors = foot_errors_mm(env, student, observations, labels)
        measures.update(foot_error_median_mm=float(errors.median()), foot_error_mean_mm=float(errors.mean()),
                        foot_error_percentile_95_mm=float(torch.quantile(errors.flatten()[:10_000_000], 0.95)))
    return {**measures, "observations": observations, "labels": labels}
