"""Proximal policy optimisation (Schulman et al. 2017) for the residual foot-offset policy: environments step on CPU worker
processes (`vec_env.VecEnv`), the network forward passes and updates run on `device` (CUDA when available).

Advantages are generalised advantage estimates (GAE, Schulman et al. 2016). With reward r_t, value V, discount gamma and
GAE factor lambda:

    delta_t     = r_t + gamma (1 - terminated_t) V(next_observation_t) - V(observation_t)
    advantage_t = delta_t + gamma lambda (1 - done_t) advantage_{t+1},     done_t = terminated_t or truncated_t

where next_observation_t is the observation after the step, or, when the episode ended at t, the last observation of that
episode (a time-limit end, `truncated`, is bootstrapped through its value; a fall, `terminated`, is not). The recursion equals
the direct sum advantage_t = sum_l (gamma lambda)^l delta_{t+l} up to the episode end, which `tests/locomotion/test_ppo.py`
checks.

The policy loss is the clipped surrogate, with probability ratio rho = pi_new(a | o) / pi_old(a | o) and normalised advantage A:

    policy_loss = -mean(min(rho A, clip(rho, 1 - clip_range, 1 + clip_range) A))
    loss        = policy_loss + value_weight mean((V(o) - return)^2) - entropy_weight mean(entropy),   return = advantage + V_old
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from .env import N_ACTIONS, N_OBSERVATIONS, EnvConfig
from .torch_policy import TorchMLPPolicy, ValueNetwork, resolve_device
from .vec_env import VecEnv


@dataclass
class PPOSettings:
    n_envs: int = 8
    steps_per_env: int = 256        # control steps per environment per iteration (batch = n_envs * steps_per_env)
    gamma: float = 0.99             # per 0.02 s control step: a horizon of about 100 steps, 2 s
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    epochs: int = 5
    n_minibatches: int = 4
    learning_rate: float = 3e-4
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    max_gradient_norm: float = 0.5
    initial_log_std: float = -1.0   # exploration std 0.37 of the action range: about 7 mm of foot offset (ACTION_SCALE 20 mm)
    hidden: tuple = (64, 64)


def gae(rewards, values, next_values, terminated, done, gamma: float, gae_lambda: float):
    """Advantages (T, N) from the recursion in the module docstring. All inputs (T, N); `next_values` is V of the observation
    after each step (the episode's last observation where it ended); `terminated` and `done` are booleans."""
    rewards, values, next_values = (np.asarray(array, float) for array in (rewards, values, next_values))
    not_terminated = 1.0 - np.asarray(terminated, float)
    not_done = 1.0 - np.asarray(done, float)
    deltas = rewards + gamma * not_terminated * next_values - values
    advantages = np.zeros_like(deltas)
    running = np.zeros(deltas.shape[1:])
    for step in reversed(range(deltas.shape[0])):
        running = deltas[step] + gamma * gae_lambda * not_done[step] * running
        advantages[step] = running
    return advantages


def clipped_surrogate_loss(new_log_probs, old_log_probs, advantages, clip_range: float):
    """policy_loss = -mean(min(rho A, clip(rho, 1 - c, 1 + c) A)), rho = exp(new - old) (module docstring)."""
    ratio = torch.exp(new_log_probs - old_log_probs)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range)
    return -torch.mean(torch.minimum(ratio * advantages, clipped_ratio * advantages))


def train(config: EnvConfig | None = None, settings: PPOSettings | None = None, iterations: int = 200, seed: int = 0,
          device: str = "auto", log=print, tracker=None):
    """Returns (policy, history). history lists, per iteration, the episodes that finished in it (mean return, length, falls,
    tracking error), the losses, the exploration std and the wall time split between stepping and updating (s)."""
    settings = settings or PPOSettings()
    device = resolve_device(device)
    torch.manual_seed(seed)
    policy = TorchMLPPolicy(N_OBSERVATIONS, N_ACTIONS, hidden=settings.hidden, seed=seed, device=str(device),
                            initial_log_std=settings.initial_log_std)
    value_network = ValueNetwork(N_OBSERVATIONS, hidden=settings.hidden, seed=seed + 1, device=str(device))
    optimiser = torch.optim.Adam([*policy.parameters(), *value_network.parameters()], lr=settings.learning_rate)
    n_steps, n_envs = settings.steps_per_env, settings.n_envs
    batch_size = n_steps * n_envs
    history = []

    def tensor(array):
        return torch.as_tensor(np.asarray(array), dtype=torch.float32, device=device)

    with VecEnv(n_envs, config, seed=seed) as envs:
        observations = envs.reset()
        for iteration in range(iterations):
            started = time.time()
            buffer = {name: np.zeros((n_steps, n_envs) + shape) for name, shape in
                      (("observations", (N_OBSERVATIONS,)), ("actions", (N_ACTIONS,)), ("log_probs", ()), ("values", ()),
                       ("next_values", ()), ("rewards", ()), ("terminated", ()), ("done", ()))}
            finished = []
            if tracker:
                tracker.phase(f"stepping, iteration {iteration + 1}", total=n_steps, unit="steps")
            for step in range(n_steps):
                with torch.no_grad():
                    observation_tensor = tensor(observations)
                    distribution = policy.distribution(observation_tensor)
                    actions = distribution.sample()
                    log_probs = distribution.log_prob(actions).sum(-1)
                    values = value_network(observation_tensor)
                next_observations, rewards, terminated, truncated, final_observations, episodes = envs.step(actions.cpu().numpy())
                with torch.no_grad():
                    next_values = value_network(tensor(final_observations)).cpu().numpy()
                buffer["observations"][step] = observations
                buffer["actions"][step] = actions.cpu().numpy()
                buffer["log_probs"][step] = log_probs.cpu().numpy()
                buffer["values"][step] = values.cpu().numpy()
                buffer["next_values"][step] = next_values
                buffer["rewards"][step] = rewards
                buffer["terminated"][step] = terminated
                buffer["done"][step] = terminated | truncated
                finished += episodes
                observations = next_observations
                if tracker:
                    tracker.update(done=iteration + 0.9 * (step + 1) / n_steps, phase_done=step + 1, step_reward_mean=rewards.mean())
            collected = time.time()

            advantages = gae(buffer["rewards"], buffer["values"], buffer["next_values"], buffer["terminated"], buffer["done"],
                             settings.gamma, settings.gae_lambda)
            returns = advantages + buffer["values"]
            flat = {name: tensor(array.reshape((batch_size,) + array.shape[2:])) for name, array in
                    (("observations", buffer["observations"]), ("actions", buffer["actions"]), ("log_probs", buffer["log_probs"]),
                     ("advantages", advantages), ("returns", returns))}
            losses = []
            minibatch_size = batch_size // settings.n_minibatches
            n_updates = settings.epochs * len(range(0, batch_size, minibatch_size))
            if tracker:
                tracker.phase(f"updating, iteration {iteration + 1}", total=n_updates, unit="updates")
            for _ in range(settings.epochs):
                order = torch.randperm(batch_size, device=device)
                for start in range(0, batch_size, minibatch_size):
                    index = order[start:start + minibatch_size]
                    advantage = flat["advantages"][index]
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                    distribution = policy.distribution(flat["observations"][index])
                    new_log_probs = distribution.log_prob(flat["actions"][index]).sum(-1)
                    policy_loss = clipped_surrogate_loss(new_log_probs, flat["log_probs"][index], advantage, settings.clip_range)
                    value_loss = torch.mean((value_network(flat["observations"][index]) - flat["returns"][index]) ** 2)
                    entropy = distribution.entropy().sum(-1).mean()
                    loss = policy_loss + settings.value_weight * value_loss - settings.entropy_weight * entropy
                    optimiser.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_([*policy.parameters(), *value_network.parameters()], settings.max_gradient_norm)
                    optimiser.step()
                    losses.append((policy_loss.item(), value_loss.item(), entropy.item()))
                    if tracker:
                        tracker.update(done=iteration + 0.9 + 0.1 * len(losses) / n_updates, phase_done=len(losses),
                                       policy_loss=losses[-1][0], value_loss=losses[-1][1], entropy=losses[-1][2])
            updated = time.time()

            losses = np.mean(losses, axis=0)
            row = {"iteration": iteration, "samples": (iteration + 1) * batch_size, "episodes": len(finished),
                   "mean_return": float(np.mean([e["return"] for e in finished])) if finished else None,
                   "mean_steps": float(np.mean([e["steps"] for e in finished])) if finished else None,
                   "fell_fraction": float(np.mean([e["fell"] for e in finished])) if finished else None,
                   "mean_tracking_error_m_s": float(np.mean([e["tracking_error_m_s"] for e in finished])) if finished else None,
                   "policy_loss": float(losses[0]), "value_loss": float(losses[1]), "entropy": float(losses[2]),
                   "action_std": float(policy.log_std.exp().mean().item()),
                   "collect_seconds": collected - started, "update_seconds": updated - collected}
            history.append(row)
            if tracker:
                tracker.update(done=iteration + 1, **{key: value for key, value in row.items()
                                                      if key not in ("iteration", "policy_loss", "value_loss", "entropy")})
            shown = "    -   " if row["mean_return"] is None else f"{row['mean_return']:8.2f}"
            log(f"iteration {iteration:4d}  episodes {len(finished):3d}  mean return {shown}  value loss {losses[1]:8.3f}  "
                f"std {row['action_std']:.3f}  collect {row['collect_seconds']:5.1f} s  update {row['update_seconds']:5.2f} s")
    return policy, history

