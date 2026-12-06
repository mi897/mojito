"""What the tracking error is made of, and how level the body is: forward, lateral and turning errors, roll and pitch of
saved policies, on the CPU LocomotionEnv.

The held-out comparison's tracking error is the mean over all steps of |planar body velocity - commanded| (rollout.rollout),
which says nothing about direction or turning. Here each policy runs the same randomised held-out episodes
(rollout.EVAL_SEEDS) and, per step: that planar error; the forward error vx - command, signed (negative is too slow) and
absolute; the absolute lateral error; the absolute yaw-rate error (ground truth, about the world vertical); the body's pitch
(signed, positive is nose down) and roll, and their distances from the set point (level here), in degrees. Each is averaged
over an episode's steps, start-up from standing included, then over the episodes.

    uv run --extra sim python scripts/gpusim/tracking_breakdown.py \
        imitation=weights/locomotion_policy_foot_imitation_seed0.npz expert=weights/locomotion_policy_ppo_gpu_margin_seed0.npz

Writes results/gpusim/foot_policy/evaluation/<name>.json.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, config_for
from mojito.results import relative_to_root, repo_path, results_path, write_result

MEASURES = ("planar_error_m_s", "forward_error_signed_m_s", "forward_error_m_s", "lateral_error_m_s", "yaw_rate_error_rad_s",
            "pitch_deg", "pitch_error_deg", "roll_deg", "roll_error_deg")


def episode_errors(env: LocomotionEnv, policy, seed: int) -> dict:
    """MEASURES of one randomised episode, each the mean over its steps."""
    observation = env.reset(seed)
    rows, done = [], False
    while not done:
        observation, _, done, info = env.step(policy.act(observation))
        error = info["velocity_body"][:2] - env.command[:2]
        roll, pitch = np.degrees([info["roll_rad"], info["pitch_rad"]])
        roll_set, pitch_set = np.degrees(env.attitude_command)
        rows.append((np.linalg.norm(error), error[0], abs(error[0]), abs(error[1]), abs(env.true_yaw_rate() - env.command[2]),
                     pitch, abs(pitch - pitch_set), roll, abs(roll - roll_set)))
    return dict(zip(MEASURES, np.mean(rows, axis=0).tolist()))


def run_one(job):
    label, path, seed = job
    policy = MLPPolicy.load(path)
    return label, episode_errors(LocomotionEnv(config_for(policy)), policy, seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="label=weights.npz")
    parser.add_argument("--name", default="tracking_breakdown", help="file name (without ending) of the result")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    weights = {label: repo_path(path) for label, path in (entry.split("=", 1) for entry in args.policies)}
    jobs = [(label, path, seed) for label, path in weights.items() for seed in EVAL_SEEDS]
    with Pool(args.processes) as pool:
        episodes = pool.map(run_one, jobs)
    rows = {label: {measure: float(np.mean([e[measure] for who, e in episodes if who == label])) for measure in MEASURES}
            for label in weights}
    for label, row in rows.items():
        print(f"{label:24s} " + "  ".join(f"{measure} {value:+.4f}" for measure, value in row.items()))
    write_result(results_path("gpusim", "foot_policy", "evaluation", f"{args.name}.json"), {
        "what": "Parts of the velocity tracking error, and body pitch and roll, on the randomised held-out episodes of the CPU environment: means over "
                "all steps of each episode (start-up included), then over episodes",
        "weights": {label: relative_to_root(path) for label, path in weights.items()},
        "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "results": rows})


if __name__ == "__main__":
    main()
