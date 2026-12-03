"""How far the expert's foot targets go from the standing feet, per axis: what the action range of the foot-position policy
(`env.FOOT_HALF_RANGE`) has to cover.

The expert is a residual policy, so its foot target is scripted_trot_target + ACTION_SCALE action; the excursion is that
target minus the standing feet. Randomised episodes on the CPU environment with seeds that are not the held-out ones, and
one episode at each corner of the command ranges. Also reported: the share of the chosen action box the legs cannot reach
(targets drawn uniformly in the box).

    python scripts/locomotion/measure_expert_feet.py   ->  results/locomotion/expert_foot_excursion.json
"""
import argparse
import itertools

import numpy as np

from mojito.locomotion.env import ACTION_SCALE, FOOT_HALF_RANGE, EnvConfig, LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.results import repo_path, results_path, write_result

EXPERT_WEIGHTS = "weights/locomotion_policy_ppo_gpu_margin_seed0.npz"


def episode_excursions(env, policy, seed, command=None) -> np.ndarray:
    """(steps, 4, 3) expert foot target minus standing feet, m, over one episode."""
    observation = env.reset(seed, command=command)
    excursions, done = [], False
    while not done:
        action = np.clip(policy.act(observation), -1.0, 1.0)
        excursions.append(env.scripted_feet(env.time) + ACTION_SCALE * action.reshape(4, 3) - env.home)
        observation, _, done, _ = env.step(action)
    return np.array(excursions)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=EXPERT_WEIGHTS)
    parser.add_argument("--episodes", type=int, default=60)
    arguments = parser.parse_args()
    config = EnvConfig()
    env, policy = LocomotionEnv(config), MLPPolicy.load(repo_path(arguments.weights))
    runs = [episode_excursions(env, policy, seed) for seed in range(arguments.episodes)]
    corners = list(itertools.product(*config.command_range))
    runs += [episode_excursions(env, policy, arguments.episodes + index, command) for index, command in enumerate(corners)]
    excursions = np.concatenate(runs).reshape(-1, 3)
    largest = np.abs(excursions).max(axis=0)
    env.reset(0, randomise=False)
    box = env.home + np.random.default_rng(0).uniform(-1.0, 1.0, (200_000, 4, 3)) * np.asarray(FOOT_HALF_RANGE)
    result = dict(foot_half_range_m=list(FOOT_HALF_RANGE),
                  unreachable_share_of_box=float(1.0 - env.kinematics.reachable(box).mean()), weights=arguments.weights, random_episodes=arguments.episodes, command_corner_episodes=len(corners),
                  command_range=config.command_range, n_foot_targets=len(excursions), axes=["x", "y", "z"],
                  minimum_m=excursions.min(axis=0).tolist(), maximum_m=excursions.max(axis=0).tolist(),
                  largest_absolute_m=largest.tolist(),
                  percentile_99_9_absolute_m=np.percentile(np.abs(excursions), 99.9, axis=0).tolist())
    path = write_result(results_path("locomotion", "expert_foot_excursion.json"), result)
    print("largest excursion from standing, mm (x, y, z):", np.round(largest * 1000, 1), "->", path)


if __name__ == "__main__":
    main()
