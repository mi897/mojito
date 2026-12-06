"""Where in the gait the servos work hardest: per-joint torque against gait phase and foot contact, for saved policies.

Each policy runs the held-out randomised episodes (rollout.EVAL_SEEDS) on the CPU LocomotionEnv. For every control period
the script keeps, for each of the 12 joints, the largest |torque| / stall over the period's physics steps (the quantity the
reward's torque margin looks at), the gait phase (time / gait period, 8 bins), which feet touched the floor at the end of
the period, and the time. The first START_UP_SECONDS of an episode (the ramp from standing) are reported apart.

    uv run --extra sim python scripts/gpusim/torque_by_gait_phase.py level=weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz

Writes results/gpusim/foot_policy/torque/<name>.json.
"""
import argparse
from dataclasses import replace
from multiprocessing import Pool

import numpy as np

from mojito.geometry.placeholders import MOTOR_LAYOUTS
from mojito.locomotion.env import LocomotionEnv
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, config_for
from mojito.results import repo_path, results_path, write_result

START_UP_SECONDS = 1.0
N_PHASE_BINS = 8
JOINT_NAMES = [f"{leg} {joint}" for leg in ("FL", "FR", "RL", "RR") for joint in ("abduction", "hip", "knee")]


def episode_rows(label, path, seed, motor_layout):
    policy = MLPPolicy.load(path)
    env = LocomotionEnv(replace(config_for(policy), motor_layout=motor_layout))
    observation = env.reset(seed)
    stall = env.servo.params.stall_torque
    peaks = np.zeros(12)
    original = env._physics_step

    def recording_step(joint_targets):
        original(joint_targets)
        np.maximum(peaks, np.abs(env.last_torques), out=peaks)

    env._physics_step = recording_step
    rows, errors, done, info = [], [], False, {}
    while not done:
        peaks[:] = 0.0
        time = env.time
        observation, _, done, info = env.step(policy.act(observation))
        errors.append(float(np.linalg.norm(info["velocity_body"][:2] - env.command[:2])))
        phase = (time / env.config.gait.period) % 1.0
        rows.append([time, phase, *(peaks / stall), *(env.physics.foot_loads() > 0.0)])
    return label, np.array(rows), bool(info["fell"]), float(np.mean(errors))


def run_one(job):
    return episode_rows(*job)


def summarise(rows):
    """Means and shares over the steps in `rows` (n, 18): time, phase, 12 joint peaks, 4 contacts."""
    peaks, contact = rows[:, 2:14], rows[:, 14:18]
    step_peak = peaks.max(axis=1)
    by_phase = [rows[(rows[:, 1] * N_PHASE_BINS).astype(int) == bin_] for bin_ in range(N_PHASE_BINS)]
    leg_share = [[float((rows[:, 2 + 3 * leg + joint] > 0.8).mean()) for joint in range(3)] for leg in range(4)]
    swing, stance = contact == 0, contact == 1
    leg_peak = peaks.reshape(-1, 4, 3)
    # contact changes: a leg whose contact differs from the previous period's (rows are in time order within an episode)
    consecutive = np.r_[False, rows[1:, 0] > rows[:-1, 0]]
    changed = np.zeros((len(rows), 4), bool)
    changed[1:] = contact[1:] != contact[:-1]
    changed &= consecutive[:, None]
    after = np.zeros_like(changed)  # the period after a change
    after[1:] = changed[:-1] & consecutive[1:, None]
    near_change = changed | after
    settled = ~near_change & consecutive[:, None]
    transition = {name: {"mean_peak": float(leg_peak[:, :, index][near_change].mean()), "share_above_0.8": float((leg_peak[:, :, index][near_change] > 0.8).mean()),
                         "mean_peak_otherwise": float(leg_peak[:, :, index][settled].mean()), "share_above_0.8_otherwise": float((leg_peak[:, :, index][settled] > 0.8).mean())}
                  for index, name in enumerate(("abduction", "hip", "knee"))}
    return {"steps": len(rows), "leg_steps_at_or_after_a_contact_change": float(near_change.mean()), "contact_change_by_joint_type": transition, "mean_step_peak": float(step_peak.mean()), "share_above_0.8": float((step_peak > 0.8).mean()),
            "mean_peak_by_joint": dict(zip(JOINT_NAMES, peaks.mean(axis=0).round(4).tolist())),
            "share_above_0.8_by_joint": dict(zip(JOINT_NAMES, (peaks > 0.8).mean(axis=0).round(4).tolist())),
            "share_above_0.8_by_joint_type": {name: float((peaks.reshape(-1, 4, 3)[:, :, index] > 0.8).any(axis=1).mean())
                                              for index, name in enumerate(("abduction", "hip", "knee"))},
            "mean_peak_by_joint_type": {name: float(leg_peak[:, :, index].mean()) for index, name in enumerate(("abduction", "hip", "knee"))},
            "share_of_exceedances_by_joint_type": {name: float(((leg_peak[:, :, index] > 0.8).sum()) / max(1, (leg_peak > 0.8).sum()))
                                                   for index, name in enumerate(("abduction", "hip", "knee"))},
            "by_phase_bin": [{"phase_from": bin_ / N_PHASE_BINS, "mean_step_peak": float(part[:, 2:14].max(axis=1).mean()),
                              "share_above_0.8": float((part[:, 2:14].max(axis=1) > 0.8).mean()),
                              "knee_mean_peak": float(part[:, 2:14].reshape(-1, 4, 3)[:, :, 2].mean()),
                              "hip_mean_peak": float(part[:, 2:14].reshape(-1, 4, 3)[:, :, 1].mean())}
                             for bin_, part in enumerate(by_phase)],
            "mean_peak_in_stance_by_joint_type": {name: float(leg_peak[:, :, index][stance].mean()) for index, name in enumerate(("abduction", "hip", "knee"))},
            "mean_peak_in_swing_by_joint_type": {name: float(leg_peak[:, :, index][swing].mean()) for index, name in enumerate(("abduction", "hip", "knee"))},
            "share_above_0.8_in_stance_by_joint_type": {name: float((leg_peak[:, :, index][stance] > 0.8).mean()) for index, name in enumerate(("abduction", "hip", "knee"))},
            "share_above_0.8_in_swing_by_joint_type": {name: float((leg_peak[:, :, index][swing] > 0.8).mean()) for index, name in enumerate(("abduction", "hip", "knee"))},
            "share_of_leg_steps_in_stance": float(stance.mean()), "leg_share_above_0.8": leg_share}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("policies", nargs="+", help="label=weights.npz (several with the same label are pooled)")
    parser.add_argument("--name", default="torque_by_gait_phase")
    parser.add_argument("--motor-layout", choices=MOTOR_LAYOUTS, default="in_links", help="where the servos are in the simulated robot")
    parser.add_argument("--first-seed", type=int, default=EVAL_SEEDS.start,
                        help="first of the 40 episode seeds (default the held-out set; 20000 is the screening set used to choose between arms)")
    parser.add_argument("--processes", type=int, default=None)
    args = parser.parse_args()
    jobs = [(label, repo_path(path), seed, args.motor_layout) for label, path in (entry.split("=", 1) for entry in args.policies) for seed in range(args.first_seed, args.first_seed + len(EVAL_SEEDS))]
    with Pool(args.processes) as pool:
        episodes = pool.map(run_one, jobs)
    result = {}
    for label in dict.fromkeys(label for label, *_ in episodes):
        rows = np.concatenate([part for who, part, *_ in episodes if who == label])
        result[label] = {"episodes": sum(who == label for who, *_ in episodes),
                         "fell_fraction": float(np.mean([fell for who, _, fell, _ in episodes if who == label])),
                         "mean_tracking_error_m_s": float(np.mean([error for who, _, _, error in episodes if who == label])),
                         "steady": summarise(rows[rows[:, 0] >= START_UP_SECONDS]),
                         "start_up": summarise(rows[rows[:, 0] < START_UP_SECONDS])}
    write_result(results_path("gpusim", "foot_policy", "torque", f"{args.name}.json"),
                 {"what": "joint torque peaks against gait phase and contact", "motor_layout": args.motor_layout, "start_up_seconds": START_UP_SECONDS, "eval_seeds": [args.first_seed, args.first_seed + len(EVAL_SEEDS)], "policies": result})


if __name__ == "__main__":
    main()
