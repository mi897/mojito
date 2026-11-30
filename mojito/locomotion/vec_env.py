"""Several `LocomotionEnv`s stepped in parallel, one per worker process (the physics is MuJoCo on the CPU).

`step(actions)` takes (n_envs, N_ACTIONS) and returns (observations, rewards, terminated, truncated, final_observations,
finished_episodes). An environment whose episode ended is reset at once with the next seed from its own stream, so the
returned observation is already the new episode's first one; `final_observations[i]` is the last observation of the episode
that ended (needed to bootstrap the value of a time-limit end), and `finished_episodes` lists the scores of every episode that
ended in this step. `terminated` is a fall, `truncated` the time limit.

Workers are started with 'spawn', so they never inherit a CUDA context from the trainer, and they do not import PyTorch.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np

from .env import EnvConfig, LocomotionEnv


def _worker(connection, config, seed):
    env = LocomotionEnv(config)
    rng = np.random.default_rng(seed)

    def reset():
        episode = {"return": 0.0, "steps": 0, "tracking_error_sum": 0.0, "peak_torque_fraction": 0.0}
        return env.reset(int(rng.integers(1 << 30))), episode

    observation, episode = reset()
    while True:
        command, payload = connection.recv()
        if command == "reset":
            observation, episode = reset()
            connection.send(observation)
        elif command == "step":
            observation, reward, done, info = env.step(payload)
            episode["return"] += reward
            episode["steps"] += 1
            episode["tracking_error_sum"] += float(np.linalg.norm(info["velocity_body"][:2] - env.command[:2]))
            episode["peak_torque_fraction"] = max(episode["peak_torque_fraction"], info["peak_torque_fraction"])
            terminated, truncated = info["fell"], done and not info["fell"]
            final_observation, finished = observation, None
            if done:
                finished = {"return": episode["return"], "steps": episode["steps"], "fell": terminated,
                            "tracking_error_m_s": episode["tracking_error_sum"] / episode["steps"],
                            "peak_torque_fraction": episode["peak_torque_fraction"]}
                observation, episode = reset()
            connection.send((observation, reward, terminated, truncated, final_observation, finished))
        elif command == "close":
            connection.close()
            return


class VecEnv:
    """`n_envs` environments in `n_envs` processes. Environment i draws its episode seeds from default_rng(seed + i)."""

    def __init__(self, n_envs: int, config: EnvConfig | None = None, seed: int = 0):
        context = mp.get_context("spawn")
        self.n_envs = n_envs
        self.connections, self.processes = [], []
        for index in range(n_envs):
            parent, child = context.Pipe()
            process = context.Process(target=_worker, args=(child, config or EnvConfig(), seed * 1000 + index), daemon=True)
            process.start()
            child.close()
            self.connections.append(parent)
            self.processes.append(process)

    def reset(self) -> np.ndarray:
        for connection in self.connections:
            connection.send(("reset", None))
        return np.stack([connection.recv() for connection in self.connections])

    def step(self, actions):
        for connection, action in zip(self.connections, actions):
            connection.send(("step", np.asarray(action, float)))
        results = [connection.recv() for connection in self.connections]
        observations, rewards, terminated, truncated, final_observations, finished = zip(*results)
        return (np.stack(observations), np.array(rewards), np.array(terminated), np.array(truncated), np.stack(final_observations),
                [episode for episode in finished if episode is not None])

    def close(self) -> None:
        for connection in self.connections:
            try:
                connection.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
