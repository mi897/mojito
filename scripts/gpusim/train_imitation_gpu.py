"""Teach a foot-position policy to imitate the residual expert, on the GPU: behaviour cloning, then DAgger
(`mojito/gpusim/imitation.py`; plan: docs/STAGE2.md, package 7, step 5).

Behaviour cloning drives the worlds with the expert and fits the student to the expert's foot targets; each DAgger round
drives them with the student, labels the states it reaches with the expert, adds them to the data and refits. After every
fit the student drives a full episode on a separate set of worlds. The final student is then evaluated on the CPU
LocomotionEnv on the held-out episodes, beside the expert and the scripted trot.

    uv run --extra sim --extra torch-gpu --extra gpu-sim python scripts/gpusim/train_imitation_gpu.py --seed 0

Writes weights/locomotion_policy_foot_imitation_seed<N>.npz and results/gpusim/imitation/foot_imitation_seed<N>.json, .png.
"""
import argparse
import time

import matplotlib
import numpy as np
import torch

from mojito.gpusim import imitation
from mojito.gpusim.env import BatchedLocomotionEnv
from mojito.locomotion.env import FOOT_HALF_RANGE, IK_CHOICES, N_ACTIONS, N_OBSERVATIONS, EnvConfig, LocomotionEnv, Randomisation
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, FAST_COMMAND, N_COMPARISON_EPISODES, config_for, held_out_comparison, print_comparison, summarise
from mojito.locomotion.torch_policy import TorchMLPPolicy
from mojito.palette import BLUE, ORANGE, line_look, panel_style
from mojito.results import relative_to_root, repo_path, results_path, write_result
from mojito.training_progress import ProgressTracker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXPERT_WEIGHTS = "weights/locomotion_policy_ppo_gpu_margin_seed0.npz"
EVALUATION_SEED = 5000  # the GPU episodes used after every fit (not a training seed)


def path_ik_errors_mm(env, labeller, n_steps) -> dict:
    """Foot error of the environment's IK along the expert's own foot path: its targets, solved, and put back through the
    closed-form forward kinematics. Reachable targets only."""
    env.generator.manual_seed(EVALUATION_SEED)
    env.reset(torch.ones(env.n_worlds, dtype=torch.bool, device=env.torch_device))
    labeller.reset()
    geometry = LocomotionEnv(EnvConfig())
    geometry.reset(0, randomise=False)
    robot = geometry.kinematics
    errors = []
    for step in range(n_steps):
        label, feet = labeller.label()
        if step >= env.n_stand_steps and step % 5 == 0:
            targets = feet.cpu().double().numpy()
            joint_angles = env.joint_targets(feet).cpu().double().numpy().reshape(-1, 4, 3)
            distance = np.linalg.norm(robot.feet(joint_angles) - targets, axis=-1)
            errors.append(distance[robot.reachable(targets)] * 1000)
        labeller.advance(env.step(label))
    errors = np.concatenate(errors)
    return dict(median_mm=float(np.median(errors)), percentile_95_mm=float(np.percentile(errors, 95)), max_mm=float(errors.max()),
                n_targets=int(errors.size))


def plot(rounds, expert_error, path):
    """Two panels over the fits: how far the student's feet are from the expert's, and how well each tracks the command."""
    plt.rcParams.update(panel_style(font_size=10, title_size=11, line_width=2))
    figure, (feet, tracking) = plt.subplots(1, 2, figsize=(10, 3.6))
    index = [row["round"] for row in rounds]
    for line, (key, label, colour) in enumerate((("foot_error_median_mm", "median", BLUE),
                                                 ("foot_error_percentile_95_mm", "95th percentile", ORANGE))):
        feet.plot(index, [row[key] for row in rounds], color=colour, label=label, **line_look(line))
    feet.set(yscale="log", xlabel="DAgger round (0 = behaviour cloning)", ylabel="foot target error (mm)",
             title="Student against expert, student driving")
    tracking.plot(index, [row["tracking_error_m_s"] for row in rounds], color=BLUE, label="student", **line_look(0))
    tracking.plot(index, [expert_error] * len(index), color=ORANGE, label="expert", **{**line_look(1), "linestyle": "--"})
    tracking.set(xlabel="DAgger round (0 = behaviour cloning)", ylabel="velocity tracking error (m/s)", title="Tracking the command")
    tracking.set_ylim(bottom=0)
    for axes in (feet, tracking):
        axes.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expert", default=EXPERT_WEIGHTS)
    parser.add_argument("--ik", choices=IK_CHOICES, default="network")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds", type=int, default=4096)
    parser.add_argument("--evaluation-worlds", type=int, default=512)
    parser.add_argument("--cloning-steps", type=int, default=300)
    parser.add_argument("--dagger-rounds", type=int, default=6)
    parser.add_argument("--dagger-steps", type=int, default=150)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=3e-3)
    parser.add_argument("--hidden", type=int, nargs="+", default=[128, 128])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tag", default="foot_imitation", help="name used in the weight and result files")
    parser.add_argument("--no-cpu-evaluation", action="store_true", help="skip the held-out CPU episodes (a quick look)")
    arguments = parser.parse_args()
    started = time.perf_counter()
    torch.manual_seed(arguments.seed)
    config = EnvConfig(action_mode="absolute", ik=arguments.ik)
    env = BatchedLocomotionEnv(arguments.worlds, config, seed=arguments.seed, device=arguments.device, stagger_first_episodes=True)
    evaluation_env = BatchedLocomotionEnv(arguments.evaluation_worlds, config, seed=EVALUATION_SEED, device=arguments.device)
    expert = TorchMLPPolicy.load(repo_path(arguments.expert), device=arguments.device)
    labeller, evaluation_labeller = imitation.ExpertLabeller(env, expert), imitation.ExpertLabeller(evaluation_env, expert)
    student = TorchMLPPolicy(N_OBSERVATIONS, N_ACTIONS, hidden=tuple(arguments.hidden), seed=arguments.seed, device=arguments.device,
                             action_mode="absolute", ik=arguments.ik)
    generator = torch.Generator(device=env.torch_device).manual_seed(arguments.seed)

    held_out = imitation.evaluate_episode(evaluation_env, evaluation_labeller, EVALUATION_SEED)  # expert driving
    expert_gpu = {key: value for key, value in held_out.items() if key not in ("observations", "labels")}
    ik_errors = path_ik_errors_mm(evaluation_env, evaluation_labeller, evaluation_env.n_stand_steps + 150)
    print(f"expert on the GPU episodes: {expert_gpu}\nIK along the expert's foot path: {ik_errors}", flush=True)

    observations = torch.empty(0, N_OBSERVATIONS, device=env.torch_device)
    labels = torch.empty(0, N_ACTIONS, device=env.torch_device)
    rounds = []
    with ProgressTracker(f"train_{arguments.tag}_seed{arguments.seed}", total=arguments.dagger_rounds + 1, unit="rounds",
                         settings=vars(arguments)) as tracker:
        for index in range(arguments.dagger_rounds + 1):
            cloning = index == 0
            title = "behaviour cloning" if cloning else f"DAgger round {index}"

            def part(name, unit, start, share, phase_total, index=index, title=title):
                """on_progress for one part of round `index`, which covers [start, start + share] of it."""
                tracker.phase(f"{title}: {name}", total=phase_total, unit=unit)

                def on_progress(done, total, metrics):
                    tracker.update(done=index + start + share * done / total, phase_done=done, **metrics)

                return on_progress

            steps = arguments.cloning_steps if cloning else arguments.dagger_steps
            new_observations, new_labels = imitation.collect(env, labeller, steps, None if cloning else student,
                                                             part("collecting", "steps", 0.0, 0.3, steps))
            observations, labels = torch.cat([observations, new_observations]), torch.cat([labels, new_labels])
            n_updates = arguments.epochs * (observations.shape[0] // min(arguments.batch_size, observations.shape[0]))
            loss = imitation.fit(student, observations, labels, arguments.epochs, arguments.batch_size, arguments.learning_rate,
                                 generator, part("fitting", "updates", 0.3, 0.6, n_updates))
            n_steps = evaluation_env.n_stand_steps + evaluation_env.n_episode_steps
            measured = imitation.evaluate_episode(evaluation_env, evaluation_labeller, EVALUATION_SEED, student,
                                                  part("evaluating", "steps", 0.9, 0.1, n_steps))
            on_expert_states = imitation.foot_errors_mm(evaluation_env, student, held_out["observations"], held_out["labels"])
            row = {"round": index, "samples": int(observations.shape[0]), "loss": loss,
                   **{key: value for key, value in measured.items() if key not in ("observations", "labels")},
                   "expert_states_foot_error_median_mm": float(on_expert_states.median()),
                   "expert_states_foot_error_mean_mm": float(on_expert_states.mean()),
                   "seconds": time.perf_counter() - started}
            rounds.append(row)
            tracker.update(done=index + 1, force=True, samples=row["samples"], round_loss=loss,
                           round_tracking_error_m_s=row["tracking_error_m_s"], round_fell_fraction=row["fell_fraction"],
                           round_foot_error_median_mm=row["foot_error_median_mm"],
                           round_foot_error_95th_percentile_mm=row["foot_error_percentile_95_mm"])
            tracker.note(f"round {index}  samples {row['samples']:8d}  loss {loss:.2e}  tracking {row['tracking_error_m_s']:.4f} m/s  "
                         f"fell {row['fell_fraction']:.3f}  foot error median {row['foot_error_median_mm']:.2f} mm "
                         f"(expert's states {row['expert_states_foot_error_median_mm']:.2f})  {row['seconds']:.0f} s")
    training_seconds = time.perf_counter() - started

    weights = repo_path("weights", f"locomotion_policy_{arguments.tag}_seed{arguments.seed}.npz")
    student.save(weights)
    result = {"what": "A foot-position (absolute action) policy imitating the residual expert: behaviour cloning, then DAgger",
              "settings": {**{key: value for key, value in vars(arguments).items() if key != "no_cpu_evaluation"},
                           "foot_half_range_m": list(FOOT_HALF_RANGE)},
              "weights": relative_to_root(weights), "training_seconds": training_seconds,
              "expert_gpu_episodes": expert_gpu, "ik_error_along_expert_path": ik_errors, "rounds": rounds}
    if not arguments.no_cpu_evaluation:
        policy = MLPPolicy.load(weights)
        residual = MLPPolicy.load(repo_path(arguments.expert))
        residual_config = config_for(residual)
        nominal = EnvConfig(randomisation=Randomisation.none())
        with ProgressTracker(f"evaluate_{arguments.tag}_seed{arguments.seed}", total=N_COMPARISON_EPISODES + 3 * len(EVAL_SEEDS),
                             unit="episodes") as tracker:
            count = 0

            def on_episode(run):
                nonlocal count
                count += 1
                tracker.update(done=count, episode_return=run["return"], tracking_error_m_s=run["tracking_error_m_s"],
                               peak_torque_fraction=run["peak_torque_fraction"], fell=float(run["fell"]))

            evaluation = held_out_comparison(policy, EnvConfig(), on_episode)
            evaluation["expert_randomised"] = summarise(LocomotionEnv(residual_config), residual, on_episode=on_episode)
            evaluation["expert_nominal"] = summarise(LocomotionEnv(nominal), residual, on_episode=on_episode, randomise=False)
            evaluation["expert_fast_command"] = summarise(LocomotionEnv(residual_config), residual, on_episode=on_episode,
                                                          command=FAST_COMMAND)
        print_comparison(evaluation)
        result.update(eval_seeds=[EVAL_SEEDS.start, EVAL_SEEDS.stop], fast_command=FAST_COMMAND, cpu_evaluation=evaluation)
    path = write_result(results_path("gpusim", "imitation", f"{arguments.tag}_seed{arguments.seed}.json"), result)
    plot(rounds, expert_gpu["tracking_error_m_s"], path.removesuffix(".json") + ".png")
    print(path)


if __name__ == "__main__":
    main()
