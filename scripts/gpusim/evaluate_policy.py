"""Re-run the held-out comparison (rollout.held_out_comparison: 40 episodes per row on the CPU LocomotionEnv) for a saved policy,
on the current environment and reward. For a policy trained before a change to the environment or the reward, so it can be
compared with later ones on the same terms. Needs mujoco only (the policy loads as an MLPPolicy).

    uv run --extra sim python scripts/gpusim/evaluate_policy.py weights/locomotion_policy_ppo_gpu_seed0.npz --out ppo_gpu_reeval_seed0.json
"""
import argparse

from mojito.locomotion.env import EnvConfig
from mojito.locomotion.policy import MLPPolicy
from mojito.locomotion.rollout import EVAL_SEEDS, FAST_COMMAND, config_for, held_out_comparison, print_comparison
from mojito.results import relative_to_root, results_path, write_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights")
    parser.add_argument("--out", required=True, help="file name in results/gpusim/ppo/evaluation/")
    args = parser.parse_args()
    policy = MLPPolicy.load(args.weights)
    config = config_for(policy, EnvConfig())
    evaluation = held_out_comparison(policy, config)
    print_comparison(evaluation)
    write_result(results_path("gpusim", "ppo", "evaluation", args.out), {
        "what": "A saved policy against the scripted trot on held-out episodes (40 seeds each) of the current CPU environment",
        "weights": relative_to_root(args.weights), "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop], "command_range": config.command_range,
        "fast_command": FAST_COMMAND, "action_mode": config.action_mode, "ik": config.ik, "randomisation": vars(config.randomisation), "reward_weights": vars(config.reward),
        "results": evaluation})


if __name__ == "__main__":
    main()
