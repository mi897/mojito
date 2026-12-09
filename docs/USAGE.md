[Back to the README](../README.md)

# Using Mojito

## Running the scripts

`./scripts/setup.sh` (or `uv sync --extra sim`) installs the `mojito` package editable into `.venv`. Run a script with
`uv run --extra sim python scripts/<topic>/<script>.py`, or with plain `python` after `source .venv/bin/activate`;
either works from any directory, because outputs go to paths built from the repository root.

Every results JSON a script writes goes through `mojito.results.write_result`, which adds a `provenance` block:

```json
"provenance": {"git_commit": "...", "git_dirty": false, "script": "scripts/gait/gait_replay.py", "argv": [],
               "python": "...", "numpy": "...", "mujoco": "...", "utc": "YYYY-MM-DDTHH:MM:SSZ"}
```

`git_dirty: true` means tracked files differed from that commit, so the commit alone does not reproduce the numbers.
Files committed before this was added have no block until their script is run again.

To regenerate everything in dependency order, `just results` (about 75 min on a 4-CPU Linux container; the steps and their times are in the
`justfile`): the weights, then evaluate, calibrate, make_demo and the body demos, then torque, stand and gait in
physics, the sweeps and the design sweeps, then `site_sweep.py` and `build_site.py`. `just results-fast` keeps the
current weights and skips the slow sweeps; `just results-from-weights` re-runs only what reads `weights/ik_leg.npz`.

## Locomotion policy (work package 7)

`uv run --extra sim python scripts/locomotion/train_policy.py --iterations 150 --workers 4 --seed 0` trains the residual foot-offset
policy (NumPy evolution strategies, CPU worker processes, about 15 min on 4 CPUs) and compares it with the scripted trot on 40
held-out episodes; it writes `weights/locomotion_policy.npz` and `results/locomotion/`. It does not use a GPU (see `docs/STAGE2.md`,
"Next steps for package 7"). The code is in `mojito/locomotion/`.

PPO on a GPU: install the CUDA build of PyTorch with `./scripts/setup.sh --gpu` (or `uv sync --extra sim --extra torch-gpu`; the
cu128 wheel, which supports RTX 50xx cards), check it with
`uv run --extra sim python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`, then

    uv run --extra sim python scripts/locomotion/train_ppo.py --iterations 300 --envs 8 --device auto --seed 0

`--device auto` uses CUDA when available (`cuda` fails loudly if not; `cpu` forces the CPU). The network and the PPO updates run
on the device; the physics still runs on CPU worker processes (`--envs`, one per process), which take about 95% of the time
(2048 steps in about 2.4 s on 8 workers, update about 0.12 s on an RTX 5070, measured on a 3-iteration check). It writes
`weights/locomotion_policy_ppo_seed<seed>.npz` (the same layout as `locomotion_policy.npz`, loads in `MLPPolicy.load` without PyTorch) and
`results/locomotion/ppo_{training_log,eval}_seed<seed>.json`, `ppo_learning_seed<seed>.png`; `--no-eval` skips the 240 held-out
episodes for a quick check.

GPU physics (`mojito/gpusim/`, MuJoCo Warp): `uv sync --extra sim --extra torch-gpu --extra gpu-sim`, then

    uv run --extra sim --extra gpu-sim python scripts/gpusim/train_ppo_gpu.py --iterations 500 --worlds 4096 --seed 0

runs PPO on 4096 worlds stepped on the GPU (42 min for 500 iterations, 45 million samples, on an RTX 5070) and evaluates the policy
on the CPU environment's 40 held-out episodes. Writes `weights/locomotion_policy_ppo_gpu_seed<seed>.npz` and
`results/gpusim/ppo/training/ppo_gpu_training_log_seed<seed>.json` and `ppo_gpu_learning_seed<seed>.png`,
`results/gpusim/ppo/evaluation/ppo_gpu_eval_seed<seed>.json`. Progress is tracked live (below;
`--verbose` prints every iteration too); `--tag` names a variant. `scripts/gpusim/summarise_seeds.py --tag margin --seeds 0 1 2 3 4`
writes the mean and spread over seeds; `scripts/gpusim/evaluate_policy.py` re-evaluates saved weights on the current environment. `scripts/gpusim/commanded_speed_sweep.py <weights>` runs the scripted trot and those weights at 11 commanded speeds (0.05 to 0.30 m/s, 40 held-out episodes each, about 3.5 min on 8 cores) and writes commanded against achieved speed to `results/gpusim/ppo/evaluation/commanded_speed_sweep.json`. The first run compiles Warp's
kernels (about a minute, then cached in `~/.cache/warp`). `scripts/gpusim/benchmark_backends.py` times CPU MuJoCo, MuJoCo Warp
and, if installed by hand, MJX. The tests in `tests/gpusim/` run without a GPU on Warp's CPU device.

**Foot-position policy** (`docs/STAGE2.md`, package 7). `train_ppo_gpu.py --action absolute --ik network --init
weights/locomotion_policy_foot_imitation_seed0.npz --iterations 530 --value-warmup 30 --initial-std-mm 1.0
--policy-learning-rate 3e-5 --group foot_policy/network --tag foot_network --seed N` starts PPO from the imitation policy;
`--group` puts the files in `results/gpusim/<group>/{training,evaluation}/` and `weights/<group>/`, and
`summarise_seeds.py` and `commanded_speed_sweep.py` take the same `--group`. `scripts/gpusim/plot_foot_heights.py
label=weights.npz ...` draws the foot target heights of up to four policies (`--no-plot`: any number, JSON only), and
`scripts/gpusim/tracking_breakdown.py label=weights.npz ...` splits the tracking error into forward, lateral and turning
parts. Both write to `results/gpusim/foot_policy/`.

**Watching training.** Every training script (the leg IK network, evolution strategies, CPU and GPU PPO) reports to
`mojito/training_progress.py`, which writes a folder per run under `runs/` (not committed) about once a second.

    uv run python scripts/tracking/watch_training.py           # or: just watch-training; then open http://127.0.0.1:8770
    uv run python scripts/tracking/watch_training.py --once    # the same in the terminal

The page lists the runs and shows how much is done and left, the current phase, every loss and behaviour measure with its
chart, and the machine (GPU use, memory, temperature, power; CPU load; process memory), refreshed every 2 s. A run that
stops writing is marked stale, one whose process disappeared dead, one that raised an error failed. The time left is an
estimate from the last minute's rate: it is low when later work is slower. It is local only (127.0.0.1) and GET only.
A new trainer uses it like this:

    with ProgressTracker("train_something_seed0", total=n_steps, unit="steps", settings=vars(arguments)) as tracker:
        for step in range(1, n_steps + 1):
            loss = ...
            tracker.update(done=step, loss=loss)       # call freely: it writes at most once a second

Watching the policies walk: `uv run --extra sim python scripts/locomotion/watch_policy.py` (or `just watch`) opens the MuJoCo
viewer with a chase camera and a control window. Its dropdown lists the scripted trot, every `weights/locomotion_policy*.npz` and every
`weights/foot_policy/<arm>/locomotion_policy*.npz`, and switches between them while the robot walks (the robot is not reset, so
the feet can jump at the switch; press Reset for a clean start). A switch between a residual and a foot-position policy, or
between the closed-form and the network IK, restarts the robot. Sliders set the forward and yaw-rate commands (the policies were trained on 0.05 to 0.25 m/s forward), a roll and pitch set
point (only the policies of the set-point arm respond, and so far only partly) and the playback
speed; a checkbox randomises mass, friction and servos on the next reset. It runs the CPU `LocomotionEnv` in real time (no GPU
needed), resets when the robot falls, shows speed over the last 2 s, roll, pitch, tilt and peak torque, and writes no results. Needs a
display and tkinter. Close either window to quit.

## One leg

Link lengths are never constants inside the maths. Every function takes them
as an argument, so they can differ per leg and change at any time.

```python
import numpy as np
import mojito
from mojito import leg

net = mojito.load_model("weights/ik_leg.npz")
my_leg = np.array([0.042, 0.115, 0.128])          # abduction offset, upper, lower [m]
target = np.array([0.03, 0.05, -0.18])            # foot position in the shoulder frame [m]

q = net.predict_leg(target, my_leg)               # left leg: abduction, hip pitch, knee [rad]
q_right = net.predict_leg(target, my_leg, right=True)
print(leg.forward(q, my_leg))                     # where those angles put a left foot
print(leg.analytic_ik(target, my_leg))            # the exact answer, for comparison
```

## The whole body

```python
import numpy as np
import mojito
from mojito import body, gaits

robot = body.Robot(mojito.load_model("weights/ik_leg.npz"))   # or body.AnalyticSolver()
home = robot.stance()                                 # feet under the hips, body frame

# Posture: keep the feet where they are, move and tilt the body.
targets = body.apply_posture(home, offset=(0, 0, 0.02), roll=0.2, yaw=0.3)
q = robot.solve(targets)                              # (4, 3) joint angles, legs in FL FR RL RR order
print(robot.tracking_error(targets, q) * 1000)        # mm per foot
print(robot.reachable(targets))                       # inside the joint limits?

# Gait: foot targets for a velocity command.
t = np.linspace(0, 1, 100)
feet, contact, _ = gaits.foot_targets(gaits.TROT, t, home, velocity=(0.15, 0.0), yaw_rate=0.3)
q = robot.solve(feet)                                 # (100, 4, 3)

robot.lengths[0] = [0.041, 0.118, 0.125]              # give one leg different lengths
```

## NumPy or PyTorch

The leg network has two interchangeable backends. **NumPy is the default** and
needs nothing extra. PyTorch is optional (`./scripts/setup.sh --torch`, or `--cpu` / `--gpu`) and is imported
only when asked for.

| Scope | How |
|---|---|
| One command | `uv run --extra sim python scripts/learning/train.py --backend torch` |
| Whole shell session | `export MOJITO_BACKEND=torch` |
| The rest of a Python process | `mojito.set_backend("torch")` |
| One call | `mojito.load_model("weights/ik_leg.npz", backend="torch")` |

```python
net = mojito.load_model("weights/ik_leg.npz")                   # NumPy unless told otherwise
net = mojito.load_model("weights/ik_leg.npz", backend="torch")  # same file, PyTorch
new = mojito.make_model(backend="torch", device="cuda")         # untrained, on a GPU
```

- Both backends read and write the same weight files and start from identical
  weights for a given seed.
- `predict` takes and returns NumPy arrays on both, so the body, gait and demo
  code does not care which is active.
- Inside a larger PyTorch model, use `net.angles(target_position, lengths)` and
  `net.forward_kinematics(joint_angles, lengths)` (which is `net.config.forward`;
  `leg.forward` and `LimbSpec.forward` both accept tensors): tensors in, tensors
  out, differentiable.
- The tests check that the two backends agree on predictions, gradients and
  the path training takes. They run on both backends for every push.

## Training for a different leg

```bash
uv run --extra sim python scripts/learning/train.py --upper 0.15 --lower 0.14 --abduction 0.05 --tolerance 0.2
```

`--tolerance` is how far each length is varied in training (0.2 means ±20%).
Joint limits live in `JOINT_LIMITS` in `mojito/geometry/placeholders.py` (`leg.JOINT_LIMITS` re-exports
it; edit the placeholder, not leg.py, and regenerate `robots/` so the URDFs agree). After retraining,
re-run the other scripts so the results match the new weights.

## Robots from URDF

The robot is defined in a standard URDF, separate from the learning code, and
the network is generated from it. Nothing about the limb (joint count, axes,
limits, link lengths) is written in Python.

```
robots/quadruped/quadruped.urdf + .json   <- the definition (any tool can read the URDF)
        |  mojito.geometry.urdf     parse / write the URDF (pure Python, no NumPy)
        v
   RobotSpec / LimbSpec                  <- mojito.geometry.spec: the alignment layer
        |  mojito.kinematics  forward kinematics + Jacobian for any serial chain
        v                      (NumPy arrays or torch tensors, same code)
     IKNet(spec)                         <- inputs and outputs sized from the chain
```

```bash
uv run python -m mojito.geometry.spec robots/quadruped/quadruped.urdf --manifest robots/quadruped/quadruped.json   # what the model will see
uv run --extra sim python scripts/learning/train.py --urdf robots/quadruped/quadruped.urdf --manifest robots/quadruped/quadruped.json
uv run --extra sim python scripts/learning/calibrate.py --urdf robots/quadruped/quadruped.urdf --manifest robots/quadruped/quadruped.json --limb FR

# keep weights at log-spaced steps (step_NNNNNN.npz) to replay how the network improved (gitignored, regenerated)
uv run --extra sim python scripts/learning/train.py --checkpoint-directory weights/checkpoints/leg --checkpoints-per-decade 8
```

```python
import mojito
from mojito import body, IKNet

robot = mojito.load_robot("robots/hexapod/hexapod.urdf", "robots/hexapod/hexapod.json")   # 6 legs, one network
net = IKNet.load("weights/ik_leg.npz", spec=robot.groups["leg"].canonical) # fails with a diff if they disagree
rig = body.URDFRobot(robot, net)
q = rig.solve(rig.stance())                                                # joint values per limb
```

**What the URDF decides.** Which joints each limb has and their axes and
limits (structure); how many free link lengths there are (one per link with a
non-zero origin translation, direction fixed); where each limb is mounted. The
free lengths are the network's "link length" inputs, so a longer leg in the
URDF needs no retraining, while a different joint limit does.

**What the manifest adds** (a small JSON file beside the URDF, so the URDF
stays a plain URDF): which links are limb tips, which limbs are mirror images
of which, group names, the length tolerance used in training, and an optional
`reach` that scales positions. With no manifest, every leaf link is a limb.

**Alignment.** Limbs with the same structure share one network (a "group").
A limb that is the mirror image of another joins its group, and the sign flips
that relate the two are found and verified numerically instead of assumed. The
limb description is saved inside the weight file with a signature, so loading
weights against a URDF raises `SpecMismatch` with a line for every difference
(joint limit, axis, number of lengths, kinematics). Weights from before this
layer load too, and are checked against the URDF the same way. Calibrated link
lengths go back into a copy of the URDF with `RobotSpec.write_back`.

**Limits.** Serial chains of revolute, continuous, prismatic and fixed joints
only: no branching limbs, closed loops, `<mimic>` or xacro. With more than 3
joints per limb the position-only IK is redundant, so the network learns one of
many valid solutions; resolving that is Stage 2. `evaluate.py` falls back to a
numeric solver where there is no closed form, and `make_demo.py` and the
side-view error map are for the 3-joint leg only. The gaits
(`gaits.py`) and `body.Robot` assume four legs in FL, FR, RL, RR order;
`body.URDFRobot` handles any limb layout (posture and solving, as in the
hexapod example) but has no gaits.
