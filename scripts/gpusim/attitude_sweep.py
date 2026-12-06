"""Does the body go where the attitude set point says? Saved policies at fixed roll and pitch set points, on the CPU
LocomotionEnv.

One axis at a time (the other set point 0), each set point on the same randomised held-out episodes (rollout.EVAL_SEEDS,
velocity commands as those episodes draw them): the achieved roll and pitch (means over all steps of each episode, start-up
from standing included, then over episodes), the tracking error, the share of steps above the torque margin and the falls.
`--limit` is how far the set points go; beyond a policy's training range it is extrapolating.

    uv run --extra sim python scripts/gpusim/attitude_sweep.py setpoints_seed0=weights/foot_policy/setpoints/<file>.npz

Writes results/gpusim/foot_policy/evaluation/<name>.json.
"""
import argparse
from multiprocessing import Pool

import numpy as np

from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, config_for, rollout
from mojito.results import relative_to_root, repo_path, results_path, write_result

AXES = ("roll", "pitch")


def set_points(limit_degrees: float, count: int) -> list:
    """(axis, set point in degrees): `count` values from -limit to +limit on each axis."""
    return [(axis, float(value)) for axis in AXES for value in np.linspace(-limit_degrees, limit_degrees, count)]


def run_one(job):
    label, path, axis, value, seed = job
    policy = MLPPolicy.load(path)
    attitude = np.radians([value, 0.0] if axis == "roll" else [0.0, value])
    return job, rollout(LocomotionEnv(config_for(policy)), policy, seed, attitude=attitude)


def summarise_point(runs: list, axis: str, value: float) -> dict:
    mean = lambda key: float(np.mean([run[key] for run in runs]))  # noqa: E731
    return {"axis": axis, "set_point_deg": value, "roll_mean_deg": mean("mean_roll_deg"), "pitch_mean_deg": mean("mean_pitch_deg"),
            "roll_error_deg": mean("roll_error_deg"), "pitch_error_deg": mean("pitch_error_deg"),
            "tracking_error_m_s": mean("tracking_error_m_s"), "share_of_steps_above_margin": mean("share_of_steps_above_margin"),
            "unreachable_share": mean("unreachable_share"), "episodes": len(runs), "falls": int(sum(run["fell"] for run in runs))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="label=weights.npz")
    parser.add_argument("--limit", type=float, default=5.0, help="largest set point, degrees")
    parser.add_argument("--count", type=int, default=5, help="set points per axis")
    parser.add_argument("--name", default="attitude_sweep", help="file name (without ending) of the result")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    weights = {label: repo_path(path) for label, path in (entry.split("=", 1) for entry in args.policies)}
    points = set_points(args.limit, args.count)
    jobs = [(label, path, axis, value, seed) for label, path in weights.items() for axis, value in points for seed in EVAL_SEEDS]
    with Pool(args.processes) as pool:
        episodes = pool.map(run_one, jobs)
    rows = {}
    for label in weights:
        rows[label] = [summarise_point([run for job, run in episodes if (job[0], job[2], job[3]) == (label, axis, value)], axis, value)
                       for axis, value in points]
        for row in rows[label]:
            print(f"{label:24s} {row['axis']:5s} set {row['set_point_deg']:+5.1f}  roll {row['roll_mean_deg']:+5.2f}  "
                  f"pitch {row['pitch_mean_deg']:+5.2f}  tracking {row['tracking_error_m_s']:.4f} m/s  "
                  f"above margin {row['share_of_steps_above_margin']:.3f}  falls {row['falls']}")
    write_result(results_path("gpusim", "foot_policy", "evaluation", f"{args.name}.json"), {
        "what": "Achieved body roll and pitch against fixed set points (one axis at a time, the other 0) on the randomised "
                "held-out episodes of the CPU environment: means over all steps of each episode, then over episodes",
        "weights": {label: relative_to_root(path) for label, path in weights.items()},
        "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "results": rows})


if __name__ == "__main__":
    main()
