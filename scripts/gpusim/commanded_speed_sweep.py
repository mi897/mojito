"""Commanded against achieved forward speed, scripted trot and a saved policy side by side, on the CPU LocomotionEnv.

For each commanded forward speed (lateral and yaw commands zero), both run the same held-out episodes (rollout.EVAL_SEEDS,
the randomised robot of EnvConfig). The achieved speed of an episode is its mean forward body velocity over all its steps,
start-up from standing included. Needs mujoco only (the policy loads as an MLPPolicy).

    uv run --extra sim python scripts/gpusim/commanded_speed_sweep.py weights/locomotion_policy_ppo_gpu_margin_seed4.npz
"""
import argparse
from multiprocessing import Pool

import numpy as np

from mojito.locomotion.env import EnvConfig, LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, config_for, rollout
from mojito.results import relative_to_root, results_path, write_result

COMMANDED_SPEEDS = tuple(round(0.05 + 0.025 * i, 3) for i in range(11))  # 0.05 to 0.30 m/s; training covered 0.05 to 0.25


def run_one(job):
    """One episode: (controller, commanded speed, seed) -> (controller, speed, mean forward velocity, fell, mean pitch in deg)."""
    controller, speed, seed, weights = job
    policy = None if controller == "scripted_trot" else MLPPolicy.load(weights)
    result = rollout(LocomotionEnv(config_for(policy)), policy, seed, command=(speed, 0.0, 0.0))
    return controller, speed, result["mean_velocity_m_s"][0], bool(result["fell"]), result["mean_pitch_deg"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--out", default="commanded_speed_sweep.json", help="file name in results/gpusim/<group>/evaluation/")
    parser.add_argument("--group", default="ppo", help="folder under results/gpusim/")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    jobs = [(controller, speed, seed, args.weights) for controller in ("scripted_trot", "policy")
            for speed in COMMANDED_SPEEDS for seed in EVAL_SEEDS]
    with Pool(args.processes) as pool:
        episodes = pool.map(run_one, jobs)
    rows = {}
    for controller in ("scripted_trot", "policy"):
        rows[controller] = []
        for speed in COMMANDED_SPEEDS:
            achieved = np.array([v for c, s, v, _, _ in episodes if c == controller and s == speed])
            falls = sum(f for c, s, _, f, _ in episodes if c == controller and s == speed)
            pitch = float(np.mean([p for c, s, _, _, p in episodes if c == controller and s == speed]))
            rows[controller].append({"commanded_m_s": speed, "achieved_mean_m_s": float(achieved.mean()),
                                     "achieved_std_m_s": float(achieved.std(ddof=1)), "ratio": float(achieved.mean() / speed),
                                     "episodes": len(achieved), "falls": int(falls), "pitch_mean_deg": pitch})
            print(f"{controller:14s} commanded {speed:.3f}  achieved {achieved.mean():.4f} +- {achieved.std(ddof=1):.4f} m/s"
                  f"  ratio {achieved.mean() / speed:.3f}  falls {falls}  pitch {pitch:+.2f} deg")
    config = EnvConfig()
    write_result(results_path("gpusim", *args.group.split("/"), "evaluation", args.out), {
        "what": "Commanded against achieved forward speed (mean forward body velocity over each episode, start-up included), "
                "scripted trot and a saved policy on the same held-out episodes of the randomised CPU environment",
        "weights": relative_to_root(args.weights), "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop],
        "training_command_range": config.command_range, "randomisation": vars(config.randomisation), "results": rows})


if __name__ == "__main__":
    main()
