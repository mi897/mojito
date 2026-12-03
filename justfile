# Mojito tasks. `just` lists them; `just <name>` runs one. Setup: ./scripts/setup.sh

set shell := ["bash", "-euo", "pipefail", "-c"]

# Run everything through uv so the project's .venv is always used.
py := "uv run --extra sim python"

default:
    @just --list

# Create .venv and install dependencies; flags go to scripts/setup.sh: just setup --torch | --cpu | --gpu
setup *flags:
    ./scripts/setup.sh {{flags}}

# All unit tests (MuJoCo and PyTorch ones skip if absent)
test:
    {{py}} -m unittest discover tests

# Lint with ruff (rules in pyproject.toml); the version is pinned here and in .github/workflows/tests.yml
lint *args:
    uvx ruff@0.16.9 check . {{args}}

# Train the leg network (16 min on a 4-CPU Linux container, NumPy); extra flags pass through
train *args:
    {{py}} scripts/learning/train.py {{args}}

# Train the leg network for the simulator's 50 / 150 / 150 mm leg
train-simulation-leg *args:
    {{py}} scripts/learning/train.py --abduction 0.05 --upper 0.15 --lower 0.15 --out weights/ik_leg_simulation.npz --log results/learning/training_log_simulation.json {{args}}

# Evaluate the network against closed-form IK (also the network for the simulator's leg), then calibrate
evaluate:
    {{py}} scripts/learning/evaluate.py
    {{py}} scripts/learning/evaluate_simulation_leg.py
    {{py}} scripts/learning/calibrate.py

# Body animations and metrics (add --no-gif for numbers only)
body *args:
    {{py}} scripts/body/make_body_demos.py {{args}}

# Static torque envelope and mass bound
torque:
    {{py}} scripts/body/torque_envelope.py

# Mass budget and printed-link strength (reads the torque envelope and gait replay results)
budget:
    {{py}} scripts/body/mass_budget.py

# Servo-box clearance and electronics fit (needs mujoco)
fit:
    {{py}} scripts/body/fit_check.py

# Stand and sit-to-stand in MuJoCo
stand:
    {{py}} scripts/stand/stand_test.py
    {{py}} scripts/stand/sit_to_stand.py

# Replay trot and crawl in physics
gait:
    {{py}} scripts/gait/gait_replay.py

# Try other gait timings: just try-gait --help
try-gait *args:
    {{py}} scripts/gait/try_gait.py {{args}}

# Live gait explorer at http://127.0.0.1:8765
live *args:
    {{py}} scripts/gait/live_gait.py {{args}}

# Watch the scripted trot and the learned policies in the MuJoCo viewer, with a dropdown to switch
watch *args:
    {{py}} scripts/locomotion/watch_policy.py {{args}}

# Training progress at http://127.0.0.1:8770 (--once prints it instead)
watch-training *args:
    {{py}} scripts/tracking/watch_training.py {{args}}

# Build the website data from results/
site-build:
    {{py}} scripts/website/build_site.py

# Serve the built site statically at http://127.0.0.1:8000
site-serve: site-build
    {{py}} -m http.server -d site 8000 --bind 127.0.0.1

# Serve the site with live physics behind its playground (local only)
site-live:
    {{py}} scripts/website/serve_site.py

# 144 MuJoCo runs for the site's physics lab (slow)
site-sweep:
    {{py}} scripts/website/site_sweep.py

# Order: weights, then what reads them, then the physics, then the site. Times are measured on a 4-CPU Linux container and rounded up: training 16 min, the kp x kd grid 10 min, the
# combined sweep 5 min, the design draws 7 min, tuning 10 min, the tuned sweep 13 min, about 75 min for the whole run. The grid, the
# combined sweep and the tuned sweep ran at the same time as another sweep, so alone they may take less. `just results-fast` skips the steps marked slow.
# SLOW, about 75 min: regenerate every committed result in dependency order
results: train train-simulation-leg results-from-weights results-physics results-sweeps-slow results-design-slow results-site

# Every result except the slow steps (training, kp x kd grid, combined sweep, design draws, tuning and tuned sweep)
results-fast: results-from-weights results-physics results-site

# Everything computed from weights/ik_leg.npz: evaluate (and the network for the simulator's leg), calibrate, the leg demos, the body demos
results-from-weights:
    {{py}} scripts/learning/evaluate.py
    {{py}} scripts/learning/evaluate_simulation_leg.py
    {{py}} scripts/learning/calibrate.py
    {{py}} scripts/learning/make_demo.py
    {{py}} scripts/body/make_body_demos.py

# Static torque, stand, gait replays and the faster sweeps (minutes each)
results-physics:
    {{py}} scripts/locomotion/measure_expert_feet.py
    {{py}} scripts/body/torque_envelope.py
    {{py}} scripts/stand/stand_test.py
    {{py}} scripts/stand/sit_to_stand.py
    {{py}} scripts/stand/make_stand_demo.py
    {{py}} scripts/gait/gait_replay.py
    {{py}} scripts/body/mass_budget.py
    {{py}} scripts/body/fit_check.py
    {{py}} scripts/gait/make_gait_replay_demo.py
    {{py}} scripts/gait/make_gait_iso_demos.py
    {{py}} scripts/gait/gait_speed_diagnosis.py
    {{py}} scripts/gait/pace_diagnosis.py
    {{py}} scripts/gait/sweeps/trot_period_sweep.py
    {{py}} scripts/gait/sweeps/trot_period_robustness.py
    {{py}} scripts/gait/sweeps/trot_1p7_parameter_sweep.py
    {{py}} scripts/gait/sweeps/plot_trot_1p7_parameter_sweep.py
    {{py}} scripts/gait/sweeps/trot_1p7_one_at_a_time.py
    {{py}} scripts/gait/sweeps/plot_trot_1p7_one_at_a_time.py
    {{py}} scripts/design/design_sweep.py
    {{py}} scripts/design/plot_design_sweep.py

# SLOW: the kp x kd grid (10 min) and the combined sweep (5 min), both run alongside another job so possibly less, each with its plot
results-sweeps-slow:
    {{py}} scripts/gait/sweeps/trot_1p7_kp_kd_grid.py
    {{py}} scripts/gait/sweeps/plot_trot_1p7_kp_kd_grid.py
    {{py}} scripts/gait/sweeps/trot_1p7_combined.py
    {{py}} scripts/gait/sweeps/plot_trot_1p7_combined.py

# SLOW: design sweep with draws (7 min), per-design tuning (10 min), the tuned sweep (13 min, run alongside another job)
results-design-slow:
    {{py}} scripts/design/design_sweep_draws.py
    {{py}} scripts/design/plot_design_sweep_draws.py
    {{py}} scripts/design/design_tune.py
    {{py}} scripts/design/design_sweep_tuned.py
    {{py}} scripts/design/plot_design_sweep_tuned.py

# The physics lab's 144 runs (about 2 min), then the website data from everything above
results-site:
    {{py}} scripts/website/site_sweep.py
    {{py}} scripts/website/build_site.py
