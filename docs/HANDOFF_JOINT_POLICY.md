# Handoff: train the joint-target and torque policies on a GPU

Paste this file into a Claude Code session on the machine with the NVIDIA GPU, in a clone of `mi897/mojito`. Read `CLAUDE.md` first (naming
rules, never commit to `main`, results only from runs, `ProgressTracker` for every training run).

## The task

The owner wants to see whether a neural network can do the whole job: **no scripted trot, no inverse kinematics**, and then whether it can
improve the servo's PD constants, or even work without PD. Earlier policies (`docs/STAGE2.md`, work package 7) either added offsets to the scripted
trot or placed the feet and let closed-form IK solve the joints. These new policies output the joints themselves.

**Why PD exists (the owner asked):** the DS3218 servos take a target angle only. Their internal position loop is the servo (the `Servo` model in
`mojito/sim/actuators.py`: kp, kd, torque-speed line, 20 ms latency, 0.66 degree command steps); its gains cannot be set from outside, and there is no torque input. A policy
that outputs torques cannot run on these servos; it is for the later DC-motor robot, and here it answers "does it need PD at all?". "Learned gains" shows what gains the
policy would pick in simulation, not something the hardware can do.

## State of the branch

Branch `stage-2-joint-target-policy`, from `main` at c063bde, **pushed, no pull request** (open one only if the owner asks). Nothing has been trained: the session that wrote
this had no GPU. It was tested on CPU only (PyTorch CPU and Warp's CPU device). What exists:

| piece | where |
|---|---|
| `EnvConfig.action_mode` `joint_target` (12 joint angles) and `torque` (12 torques as stall fractions), `EnvConfig.learn_gains` (36 outputs), `Randomisation.kp_scale`, `kd_scale`, `JOINT_HALF_RANGE`, `GAIN_RANGE` | `mojito/locomotion/env.py` (config), `mojito/gpusim/env.py` (the behaviour; the CPU `LocomotionEnv` refuses these settings) |
| servo kernel with per-joint gain scales and a per-world torque-command flag | `mojito/gpusim/servo.py`; NumPy reference `actuators.Servo.step(..., torque_command=True)`, `kp_scale`, `kd_scale` |
| PPO for the new modes (policy width from the config, `initial_std_rad`, torque warm start, checkpoints) | `mojito/gpusim/train.py` |
| training and evaluation scripts | `scripts/gpusim/train_joint_policy_gpu.py`, `scripts/gpusim/evaluate_joint_policy_gpu.py` |
| tests | `tests/gpusim/test_servo.py` (added), `test_env_joint.py`, `test_joint_scripts.py` |
| design notes, what is and is not shown | `docs/STAGE2.md`, "Joint-target policy" |

Torque mode details: the first 0.5 s stand is held by the position loop at the standing angles, then the policy's torques start. With `--no-warm-start` the policy starts from
zero torque and collapses; by default its mean output starts at the torque the position loop measured holding the stand (0.04 to 0.28 of stall, measured, not computed).

## Setup and checks on the GPU machine (about 10 minutes)

```bash
git fetch origin && git checkout stage-2-joint-target-policy
```

```bash
uv sync --extra sim --extra torch-gpu --extra gpu-sim
```

```bash
uv run --extra sim --extra gpu-sim python -m unittest discover tests/gpusim -t .
```

All GPU tests should pass (they ran on CPU in about 2 minutes). Then a two-iteration dry run of the real script, which also compiles the Warp kernels and captures the CUDA graph:

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment joint_pd_learned --iterations 2 --worlds 4096 --tag dryrun --verbose
```

Delete the `dryrun` outputs afterwards (`weights/joint_policy/*dryrun*`, `results/gpusim/joint_policy/training/*dryrun*`). Earlier PPO on an RTX 5070: 4096 worlds, about 4.5 s per iteration (500 iterations in 2233 s,
`results/gpusim/ppo/training/ppo_gpu_margin_training_log_seed0.json`), so **1500 iterations is about 2 hours**; check your GPU's time per iteration from the dry run.

## The experiments (run in this order, seed 0 first)

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment joint_pd_fixed --iterations 1500 --seed 0
```

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment joint_pd_randomised --iterations 1500 --seed 0
```

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment joint_pd_learned --iterations 1500 --seed 0
```

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/train_joint_policy_gpu.py --experiment torque --iterations 1500 --seed 0
```

What each one tests (the same observation and reward in all four):

1. `joint_pd_fixed`: the policy sets 12 joint angles through the servo's nominal kp 50 and kd 0.9 (`gait_replay.TROT_SERVO`). The baseline for everything else.
2. `joint_pd_randomised`: kp and kd times a random factor 0.5 to 2 per episode. Does the policy survive servos with other gains?
3. `joint_pd_learned`: 36 outputs, the 12 angles and a kp and kd multiplier (1/4 to 4) per joint, on top of the randomised gains. What gains does it choose, and does it beat 2?
4. `torque`: no position loop. Does it walk at all? Compare its peak torque and falls with the others.

Watch a run with `uv run python scripts/tracking/watch_training.py` (local page). Checkpoints are saved every 50 iterations to `weights/joint_policy/<name>_checkpoint.npz`.

## Evaluate (same conditions for every policy)

```bash
uv run --extra sim --extra gpu-sim python scripts/gpusim/evaluate_joint_policy_gpu.py --weights weights/joint_policy/joint_pd_fixed_seed0.npz weights/joint_policy/joint_pd_randomised_seed0.npz weights/joint_policy/joint_pd_learned_seed0.npz weights/joint_policy/torque_seed0.npz --worlds 512 --name seed0
```

It runs "stand still" and "scripted trot" baselines too, in nominal and randomised conditions, and prints fell fraction, tracking error, forward-speed ratio, peak torque (mean and
largest, share of stall), roll and pitch and, for the learned-gain policy, the multipliers it chose per joint kind. Output: `results/gpusim/joint_policy/evaluation/seed0.json`. Returns of
different action modes are not comparable (the smoothness term is on the action): read falls, tracking error and torque first.

## What to expect, and what to do if it does not walk

I do not know that PPO finds walking from scratch here. On 8 worlds (one episode each, CPU, rough, do not quote) standing still scored about 185 return and the scripted trot about 322, so a policy can collect a lot by standing.
If a run ends standing still (forward-speed ratio near 0, no falls), try these, one at a time, and keep what each did in the doc:

- a narrower, slower command at first, then continue wider: `--forward-speed 0.05 0.12`, then `--init weights/joint_policy/<name>.npz --forward-speed 0.05 0.25` (the default range);
- less exploration noise: `--initial-std-rad 0.08`; or more: `0.25`;
- more iterations or worlds; more seeds (1 to 4) before drawing any conclusion;
- reward shaping is the larger change: the environment has no foot-contact reading, so a foot air-time term would need contact sensing added to `BatchedRobot` first. Ask the owner before changing the reward;
- as a last resort, start from the existing foot-position expert by imitation (`scripts/gpusim/train_imitation_gpu.py`), but that puts the scripted trot back in the loop; say so if you do.

## Reporting rules (from `CLAUDE.md`)

- Numbers in a reply or doc come from `results/gpusim/joint_policy/**/*.json`, say what was measured and on what, and are never rounded in the flattering direction. Five seeds before comparing arms; report the spread.
- Say plainly what a result does not show: placeholder robot, masses, servo figures, friction; simulation only; the gain multipliers are per episode, shared by the 12 joints, a model of an unknown servo; a torque policy has no hardware to run on yet.
- Commit on `stage-2-joint-target-policy` (or a new branch off it, saying so); never on `main`. Results JSON and weights are committed in this repo; do not hand-edit them. Update `docs/STAGE2.md` ("Joint-target policy") and `docs/RESULTS.md` or `docs/PLAN.md` only with measured numbers.
- Run `python -m unittest discover tests` and `uvx ruff@0.16.9 check .` before every commit.

## Known gaps

- No CPU twin: `watch_policy.py` and `scripts/gpusim/evaluate_policy.py` (CPU environment) do not load these policies. A CPU `joint_target` mode would be about 15 lines in `LocomotionEnv` if wanted.
- Gain randomisation and learned gains are not in the website or browser simulator.
- The learned multipliers are not fed back in the observation (the "previous action" is the 12 joint or torque actions only), and the policy cannot see the episode's random gains: it has to be robust, or infer them from how the joints respond.
