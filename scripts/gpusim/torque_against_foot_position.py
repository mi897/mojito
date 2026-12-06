"""Joint torque against foot position for a saved policy, measured on thousands of GPU worlds, drawn as maps.

The policy runs 6 s episodes in `--worlds` randomised worlds of BatchedLocomotionEnv (the training environment, commands drawn
as in training). For every control period of every world the script keeps the foot targets the policy gave (body frame, m,
relative to the stance position) and each joint's largest |torque| / stall over the period's physics steps. Periods while a world
stands (the first 0.5 s) are left out. Then, per leg, the foot's forward and vertical position are binned (5 mm, in millimetres) and each bin shows
the mean peak torque of the hip and of the knee, and the share of its periods in which any joint of the leg was above
the reward's margin threshold (0.8 of stall). Bins with fewer than `--minimum-samples` periods are left blank.

The positions are the policy's commanded foot positions, not the measured feet.

    uv run --extra sim --extra gpu-sim python scripts/gpusim/torque_against_foot_position.py \
        weights/foot_policy/level/locomotion_policy_ppo_gpu_foot_level_seed0.npz --name level_seed0

Writes results/gpusim/foot_policy/torque/torque_against_foot_position_<name>.{json,png}.
"""
import argparse
from dataclasses import replace

import numpy as np
import torch

from mojito.geometry.placeholders import MOTOR_LAYOUTS
from mojito.gpusim.env import BatchedLocomotionEnv
from mojito.locomotion.env import EnvConfig
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import config_for
from mojito.palette import AQUA, INK, ORANGE, panel_style
from mojito.results import repo_path, results_path, write_result

BIN_MILLIMETRES = 5.0
MARGIN = 0.8
LEGS = ("front left", "front right", "rear left", "rear right")


def policy_actions(policy, device):
    layers = [(torch.as_tensor(w, dtype=torch.float32, device=device), torch.as_tensor(b, dtype=torch.float32, device=device))
              for w, b in zip(policy.weights, policy.biases)]

    def act(observation):
        for weight, bias in layers:
            observation = torch.tanh(observation @ weight + bias)
        return observation
    return act


def measure(policy, worlds, seed, device="cuda", motor_layout="in_links"):
    config = replace(config_for(policy, EnvConfig()), motor_layout=motor_layout)
    env = BatchedLocomotionEnv(worlds, config, seed=seed, device=device)
    act = policy_actions(policy, env.torch_device)
    observation = env.reset(torch.ones(worlds, dtype=torch.bool, device=env.torch_device))
    feet_rows, peak_rows = [], []
    for _ in range(env.n_stand_steps + env.n_episode_steps):
        actions = act(observation)
        policy_time = (env.step_in_episode - env.n_stand_steps).clamp(min=0).to(torch.float32) * 0.02
        feet = env.foot_command(torch.clamp(actions, -1, 1), policy_time) - env.home
        stall = (env.unit_stall_torque * env.torque_scales)[:, None]
        result = env.step(actions)
        peaks = env.physics.torque_peak / stall  # the period just taken, before the next period zeroes it
        valid = result.valid
        feet_rows.append(feet[valid].cpu().numpy())
        peak_rows.append(peaks[valid].cpu().numpy())
        observation = result.observations
    return np.concatenate(feet_rows), np.concatenate(peak_rows)


def binned(x, z, values, minimum):
    """Mean of `values` in 5 mm bins of (x, z): (grid, x edges, z edges), NaN where fewer than `minimum` samples."""
    x_edges = np.arange(np.floor(x.min() / BIN_MILLIMETRES), np.ceil(x.max() / BIN_MILLIMETRES) + 1) * BIN_MILLIMETRES
    z_edges = np.arange(np.floor(z.min() / BIN_MILLIMETRES), np.ceil(z.max() / BIN_MILLIMETRES) + 1) * BIN_MILLIMETRES
    count, _, _ = np.histogram2d(x, z, [x_edges, z_edges])
    total, _, _ = np.histogram2d(x, z, [x_edges, z_edges], weights=values)
    with np.errstate(invalid="ignore", divide="ignore"):
        grid = np.where(count >= minimum, total / count, np.nan)
    return grid, x_edges, z_edges


def draw(feet, peaks, path, title, minimum):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    colours = LinearSegmentedColormap.from_list("torque", [(0.0, "#f1f6f6"), (0.5, AQUA), (0.8, ORANGE), (1.0, INK)])
    joint_peaks = peaks.reshape(-1, 4, 3)
    rows = (("hip: mean peak torque / stall", lambda leg: joint_peaks[:, leg, 1], 0.0, 1.0),
            ("knee: mean peak torque / stall", lambda leg: joint_peaks[:, leg, 2], 0.0, 1.0),
            (f"any joint of the leg above {MARGIN}: share of periods", lambda leg: (joint_peaks[:, leg].max(axis=1) > MARGIN).astype(float), 0.0, 1.0))
    with plt.rc_context(panel_style(8, 9, 1.2)):
        fig, axes = plt.subplots(len(rows), 4, figsize=(13, 8), sharex=True, sharey=True, layout="constrained")
        for row, (label, values, low, high) in enumerate(rows):
            for leg in range(4):
                ax = axes[row, leg]
                x, z = feet[:, leg, 0] * 1000, feet[:, leg, 2] * 1000
                grid, x_edges, z_edges = binned(x, z, values(leg), minimum)
                image = ax.pcolormesh(x_edges, z_edges, grid.T, cmap=colours, vmin=low, vmax=high)
                ax.grid(False)
                ax.set_title(f"{LEGS[leg]}: {label}" if row == 0 else label if leg == 0 else "", fontsize=8)
                if leg == 0:
                    ax.set_ylabel("foot height from stance (mm)")
                if row == len(rows) - 1:
                    ax.set_xlabel("foot forward from stance (mm)")
            fig.colorbar(image, ax=axes[row, :], shrink=0.9, pad=0.01)
        fig.suptitle(title, x=0.01, ha="left", fontsize=10)
        fig.savefig(path, dpi=120)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("--name", required=True)
    parser.add_argument("--worlds", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--motor-layout", choices=MOTOR_LAYOUTS, default="in_links")
    parser.add_argument("--minimum-samples", type=int, default=30)
    args = parser.parse_args()
    policy = MLPPolicy.load(repo_path(args.weights))
    feet, peaks = measure(policy, args.worlds, args.seed, motor_layout=args.motor_layout)
    joint_peaks = peaks.reshape(-1, 4, 3)
    path = results_path("gpusim", "foot_policy", "torque", f"torque_against_foot_position_{args.name}")
    draw(feet, peaks, path + ".png", f"{args.name}: torque against commanded foot position, {args.worlds} GPU worlds, {len(peaks):,} periods", args.minimum_samples)
    summary = {"periods": len(peaks), "share_any_joint_above_margin": float((peaks.max(axis=1) > MARGIN).mean()),
               "mean_peak_by_leg_and_joint": joint_peaks.mean(axis=0).round(4).tolist(),
               "foot_range_mm": {axis: [float(feet[:, :, i].min() * 1000), float(feet[:, :, i].max() * 1000)] for i, axis in enumerate("xyz")}}
    write_result(path + ".json", {"what": "peak joint torque per control period against commanded foot position (GPU worlds)", "weights": args.weights,
                                  "worlds": args.worlds, "seed": args.seed, "motor_layout": args.motor_layout, "bin_mm": BIN_MILLIMETRES, "margin": MARGIN, "summary": summary})
    print(summary["share_any_joint_above_margin"], summary["foot_range_mm"])


if __name__ == "__main__":
    main()
