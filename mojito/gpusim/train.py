"""PPO on `BatchedLocomotionEnv`: environments, rollout buffer, network and updates all on the GPU.

The same algorithm as `locomotion/ppo.py` (GAE, clipped surrogate, value loss; equations there) with the same policy
(`TorchMLPPolicy`, saved in `MLPPolicy`'s layout) and value network. What changes is the scale and the validity mask: a step
taken while a world stands after a reset is not a sample (`StepResult.valid` False). For GAE such a step counts as an
episode end with reward 0, so no advantage flows across it, and it is left out of the loss and the advantage statistics.
`tests/gpusim/test_train.py` checks the masked GAE against `locomotion.ppo.gae` on the valid steps.

Training can start from a saved policy (`init`), for example the imitation clone. Two settings keep PPO from undoing it:
`value_warmup_iterations` first fits only the value network on rollouts of the unchanged policy, and `initial_std_mm`
states the exploration spread in foot space (absolute mode), per action: std = initial_std_mm / (1000 FOOT_HALF_RANGE).

Joint-angle and torque policies (`action_mode` "joint_target" and "torque", optionally with learned gains) start from scratch:
nothing scripted is in the loop. `initial_std_rad` states the exploration in joint angle (joint_target), per action:
std = initial_std_rad / JOINT_HALF_RANGE of the joint; `initial_gain_log_std` is that of the gain outputs. `torque_warm_start`
sets a torque policy's mean output to the torque the position loop measured holding the stand (`stall fraction` per joint), so
its first action holds the pose instead of letting go; the weights are otherwise random. The policy has `config.n_actions` outputs
(12, or 36 with learned gains).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch

from ..locomotion.env import FOOT_HALF_RANGE, JOINT_HALF_RANGE, N_ACTIONS, N_OBSERVATIONS, EnvConfig
from ..locomotion.ppo import clipped_surrogate_loss
from ..locomotion.rollout import PolicyMismatch
from ..locomotion.torch_policy import TorchMLPPolicy, ValueNetwork
from .env import BatchedLocomotionEnv


@dataclass
class GPUPPOSettings:
    n_worlds: int = 4096
    steps_per_world: int = 24       # control steps per world per iteration: a batch of n_worlds x 24 (98 304 at 4096 worlds)
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    epochs: int = 5
    n_minibatches: int = 4
    learning_rate: float = 3e-4
    policy_learning_rate: float | None = None  # for the policy alone (None: learning_rate, which the value network keeps)
    value_weight: float = 0.5
    entropy_weight: float = 0.0
    max_gradient_norm: float = 0.5
    initial_log_std: float = -1.0   # exploration std of every action, in action units, unless initial_std_mm is given
    initial_std_mm: float | None = None  # exploration std in mm of foot position (absolute mode only; module docstring)
    value_warmup_iterations: int = 0     # first iterations that fit the value network only; the policy does not change
    hidden: tuple = (64, 64)             # not used with `init`, whose own layers are kept
    initial_std_rad: float | None = None     # exploration std in rad of joint angle (action_mode joint_target; module docstring)
    initial_gain_log_std: float = -1.0       # exploration std of the gain outputs, in action units (learned gains)
    torque_warm_start: bool = False          # a torque policy starts by holding the pose (module docstring)


def gae(rewards, values, next_values, terminated, done, gamma: float, gae_lambda: float):
    """`locomotion.ppo.gae` on tensors (T, n): delta_t = r_t + gamma (1 - terminated_t) V'_t - V_t,
    advantage_t = delta_t + gamma lambda (1 - done_t) advantage_{t+1}."""
    deltas = rewards + gamma * (~terminated).to(rewards.dtype) * next_values - values
    not_done = (~done).to(rewards.dtype)
    advantages = torch.zeros_like(deltas)
    running = torch.zeros_like(deltas[0])
    for step in reversed(range(deltas.shape[0])):
        running = deltas[step] + gamma * gae_lambda * not_done[step] * running
        advantages[step] = running
    return advantages


def _step_metrics(result) -> dict:
    """How the robots behaved in one environment step, over the worlds that were policy steps: functions, read lazily."""
    def mean(values):  # None (nothing to report) while every world is still standing
        return lambda: values[result.valid].mean() if result.valid.any() else None

    return {"step_reward_mean": mean(result.rewards), "step_peak_torque_fraction": mean(result.peak_torque_fraction),
            "step_tracking_error_m_s": mean(torch.linalg.norm(result.velocity_body[:, :2] - result.commands[:, :2], dim=-1)),
            "step_fallen_worlds": lambda: result.terminated.sum(),
            "step_pitch_deg": mean(torch.rad2deg(result.attitude[:, 1])),
            "step_attitude_error_deg": mean(torch.rad2deg(torch.linalg.norm(result.attitude - result.attitude_commands, dim=-1)))}


def hidden_sizes(policy) -> tuple:
    return tuple(weight.shape[1] for weight in policy.weights[:-1])


def initial_policy(config: EnvConfig, settings: GPUPPOSettings, seed: int, device: str, init=None, hold_torque=None) -> TorchMLPPolicy:
    """The policy PPO starts from: new (a zero action), or the weights file `init`, which must be of the environment's action
    mode. Its IK becomes the environment's: in either IK an action means the same foot positions, only the solver differs.
    The exploration spread is set from `settings` in both cases."""
    if init is None:
        policy = TorchMLPPolicy(N_OBSERVATIONS, config.n_actions, hidden=settings.hidden, seed=seed, device=device,
                                action_mode=config.action_mode, ik=config.ik)
    else:
        policy = TorchMLPPolicy.load(init, device=device)
        if policy.action_mode != config.action_mode:
            raise PolicyMismatch(f"{init} has action_mode={policy.action_mode!r}; the environment has {config.action_mode!r}")
        if policy.weights[-1].shape[1] != config.n_actions:
            raise PolicyMismatch(f"{init} has {policy.weights[-1].shape[1]} outputs; the environment has {config.n_actions} (learn_gains?)")
        policy.ik = config.ik
    with torch.no_grad():
        if settings.initial_std_mm is None:
            policy.log_std.fill_(settings.initial_log_std)
        else:
            if config.action_mode != "absolute":
                raise ValueError("initial_std_mm is a spread of absolute foot positions: it needs action_mode='absolute'")
            half_range_mm = [1000.0 * half_range for half_range in FOOT_HALF_RANGE]
            std = [settings.initial_std_mm / half_range_mm[index % 3] for index in range(N_ACTIONS)]
            policy.log_std.copy_(policy.as_tensor([math.log(value) for value in std]))
        if settings.initial_std_rad is not None:
            if config.action_mode != "joint_target":
                raise ValueError("initial_std_rad is a spread of joint angles: it needs action_mode='joint_target'")
            std = [settings.initial_std_rad / JOINT_HALF_RANGE[index % 3] for index in range(N_ACTIONS)]
            log_std = [math.log(value) for value in std] + [settings.initial_gain_log_std] * (config.n_actions - N_ACTIONS)
            policy.log_std.copy_(policy.as_tensor(log_std))
        elif config.n_actions > N_ACTIONS:
            policy.log_std[N_ACTIONS:] = settings.initial_gain_log_std
        if hold_torque is not None:  # the output layer's bias is the mean action while the weights are small
            policy.biases[-1].copy_(hold_torque.to(policy.biases[-1].dtype))
    return policy


def train(config: EnvConfig | None = None, settings: GPUPPOSettings | None = None, iterations: int = 500, seed: int = 0,
          device: str = "cuda", log=print, on_iteration=None, tracker=None, init=None, checkpoint=None, checkpoint_every: int = 50):
    """Returns (policy, history), starting from `initial_policy` (`init`: a weights file, or None). history has, per iteration, the episodes that ended in it (count, mean return, falls,
    tracking error, peak torque fraction), losses, exploration std, samples so far and the time spent stepping and updating.
    `log` gets each iteration's line of text, `on_iteration` (if given) its history row, and `checkpoint(policy, iteration)` is called
    every `checkpoint_every` iterations (a long run keeps its progress)."""
    settings = settings or GPUPPOSettings()
    torch.manual_seed(seed)
    env = BatchedLocomotionEnv(settings.n_worlds, config, seed=seed, device=device, stagger_first_episodes=True)
    hold_torque = env.stand_torque_fraction() if settings.torque_warm_start else None
    policy = initial_policy(env.config, settings, seed, device, init, hold_torque)
    value_network = ValueNetwork(N_OBSERVATIONS, hidden=hidden_sizes(policy), seed=seed + 1, device=device)
    parameters = [*policy.parameters(), *value_network.parameters()]
    policy_rate = settings.learning_rate if settings.policy_learning_rate is None else settings.policy_learning_rate
    optimiser = torch.optim.Adam([{"params": list(policy.parameters()), "lr": policy_rate},
                                  {"params": list(value_network.parameters())}], lr=settings.learning_rate)
    n_steps, n_worlds = settings.steps_per_world, settings.n_worlds

    def buffer(*shape, dtype=torch.float32):
        return torch.zeros((n_steps, n_worlds) + shape, dtype=dtype, device=device)

    observations_buffer, actions_buffer = buffer(N_OBSERVATIONS), buffer(env.n_actions)
    log_probs, values, next_values, rewards = buffer(), buffer(), buffer(), buffer()
    valid, terminated, done = buffer(dtype=torch.bool), buffer(dtype=torch.bool), buffer(dtype=torch.bool)
    episode_return = torch.zeros(n_worlds, device=device)
    episode_error = torch.zeros(n_worlds, device=device)
    episode_peak = torch.zeros(n_worlds, device=device)
    episode_steps = torch.zeros(n_worlds, device=device)
    episode_pitch = torch.zeros(n_worlds, device=device)
    episode_attitude_error = torch.zeros(n_worlds, device=device)
    observations = env.observation()
    history, samples = [], 0
    for iteration in range(iterations):
        started = time.perf_counter()
        warming_up = iteration < settings.value_warmup_iterations
        stage = f"value warm-up, iteration {iteration + 1}" if warming_up else f"iteration {iteration + 1}"
        finished = []
        if tracker:
            tracker.phase(f"stepping, {stage}", total=n_steps, unit="steps")
        for step in range(n_steps):
            with torch.no_grad():
                distribution = policy.distribution(observations)
                actions = distribution.sample()
                log_probs[step] = distribution.log_prob(actions).sum(-1)
                values[step] = value_network(observations)
                result = env.step(actions)
                next_values[step] = value_network(result.final_observations)
            observations_buffer[step], actions_buffer[step] = observations, actions
            rewards[step], valid[step] = result.rewards, result.valid
            terminated[step] = result.terminated | ~result.valid
            done[step] = result.terminated | result.truncated | ~result.valid
            # episode statistics of the valid steps; read out when an episode ends
            weight = result.valid.to(torch.float32)
            episode_return += result.rewards
            episode_error += weight * torch.linalg.norm(result.velocity_body[:, :2] - result.commands[:, :2], dim=-1)
            episode_peak = torch.maximum(episode_peak, weight * result.peak_torque_fraction)
            episode_steps += weight
            episode_pitch += weight * torch.rad2deg(result.attitude[:, 1])
            episode_attitude_error += weight * torch.rad2deg(torch.linalg.norm(result.attitude - result.attitude_commands, dim=-1))
            ended = result.terminated | result.truncated
            finished.append(torch.stack([episode_return, episode_error / episode_steps.clamp(min=1), episode_peak, episode_steps,
                                         result.terminated.to(torch.float32), episode_pitch / episode_steps.clamp(min=1),
                                         episode_attitude_error / episode_steps.clamp(min=1)], dim=-1)[ended])
            for tensor in (episode_return, episode_error, episode_peak, episode_steps, episode_pitch, episode_attitude_error):
                tensor.masked_fill_(ended, 0.0)
            observations = result.observations
            if tracker:  # metrics as functions: the GPU is only asked when the tracker writes
                tracker.update(done=iteration + 0.9 * (step + 1) / n_steps, phase_done=step + 1,
                               **_step_metrics(result))
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)  # so the collect time is the stepping, not queued work
        collected = time.perf_counter()

        advantages = gae(rewards, values, next_values, terminated, done, settings.gamma, settings.gae_lambda)
        returns = advantages + values
        mask = valid.reshape(-1)
        flat_observations = observations_buffer.reshape(-1, N_OBSERVATIONS)[mask]
        flat_actions = actions_buffer.reshape(-1, env.n_actions)[mask]
        flat_log_probs, flat_advantages, flat_returns = log_probs.reshape(-1)[mask], advantages.reshape(-1)[mask], returns.reshape(-1)[mask]
        n_samples = flat_observations.shape[0]
        samples += n_samples
        minibatch_size = max(n_samples // settings.n_minibatches, 1)
        losses = torch.zeros(4, device=device)
        n_updates = 0
        if tracker:
            total_updates = settings.epochs * len(range(0, n_samples - minibatch_size + 1, minibatch_size))
            tracker.phase(f"updating, {stage}", total=total_updates, unit="updates")
        for _ in range(settings.epochs):
            order = torch.randperm(n_samples, device=device)
            for start in range(0, n_samples - minibatch_size + 1, minibatch_size):
                index = order[start:start + minibatch_size]
                advantage = flat_advantages[index]
                advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
                distribution = policy.distribution(flat_observations[index])
                new_log_probs = distribution.log_prob(flat_actions[index]).sum(-1)
                policy_loss = clipped_surrogate_loss(new_log_probs, flat_log_probs[index], advantage, settings.clip_range)
                value_loss = torch.mean((value_network(flat_observations[index]) - flat_returns[index]) ** 2)
                entropy = distribution.entropy().sum(-1).mean()
                loss = settings.value_weight * value_loss
                if not warming_up:  # during the warm-up the policy gets no gradient, so Adam leaves it as it is
                    loss = loss + policy_loss - settings.entropy_weight * entropy
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, settings.max_gradient_norm)
                optimiser.step()
                with torch.no_grad():  # KL divergence from the policy that collected the data, estimated as mean((rho - 1) - log rho)
                    log_ratio = new_log_probs - flat_log_probs[index]
                    approximate_kl = torch.mean(torch.expm1(log_ratio) - log_ratio)
                losses += torch.stack([policy_loss.detach(), value_loss.detach(), entropy.detach(), approximate_kl])
                n_updates += 1
                if tracker:
                    tracker.update(done=iteration + 0.9 + 0.1 * n_updates / total_updates, phase_done=n_updates,
                                   policy_loss=policy_loss.detach(), value_loss=value_loss.detach(), entropy=entropy.detach(),
                                   approximate_kl=approximate_kl)
        episodes = torch.cat(finished).cpu().numpy()  # (episodes, 7): return, tracking error, peak torque, steps, fell, pitch, attitude error
        losses = (losses / max(n_updates, 1)).cpu().numpy()
        updated = time.perf_counter()
        row = {"iteration": iteration, "value_warmup": warming_up, "samples": samples, "episodes": int(len(episodes)),
               "mean_return": float(episodes[:, 0].mean()) if len(episodes) else None,
               "mean_tracking_error_m_s": float(episodes[:, 1].mean()) if len(episodes) else None,
               "mean_peak_torque_fraction": float(episodes[:, 2].mean()) if len(episodes) else None,
               "mean_steps": float(episodes[:, 3].mean()) if len(episodes) else None,
               "fell_fraction": float(episodes[:, 4].mean()) if len(episodes) else None,
               "mean_pitch_deg": float(episodes[:, 5].mean()) if len(episodes) else None,
               "mean_attitude_error_deg": float(episodes[:, 6].mean()) if len(episodes) else None,
               "policy_loss": float(losses[0]), "value_loss": float(losses[1]), "entropy": float(losses[2]),
               "approximate_kl": float(losses[3]),
               "action_std": float(policy.log_std.exp().mean().item()),
               "collect_seconds": collected - started, "update_seconds": updated - collected}
        history.append(row)
        if tracker:
            tracker.update(done=iteration + 1, samples_per_second=n_samples / (updated - started),
                           **{key: row[key] for key in ("samples", "episodes", "mean_return", "mean_tracking_error_m_s",
                                                        "mean_peak_torque_fraction", "mean_steps", "fell_fraction", "mean_pitch_deg",
                                                        "mean_attitude_error_deg", "action_std",
                                                        "collect_seconds", "update_seconds") if row[key] is not None})
        shown = "    -   " if row["mean_return"] is None else f"{row['mean_return']:8.2f}"
        fell = "  -  " if row["fell_fraction"] is None else f"{row['fell_fraction']:.3f}"
        log(f"iteration {iteration:4d}  samples {samples:10d}  episodes {row['episodes']:5d}  return {shown}  fell {fell}  "
            f"std {row['action_std']:.3f}  collect {row['collect_seconds']:5.2f} s  update {row['update_seconds']:5.2f} s")
        if on_iteration is not None:
            on_iteration(row)
        if checkpoint is not None and (iteration + 1) % checkpoint_every == 0:
            checkpoint(policy, iteration)
    return policy, history

