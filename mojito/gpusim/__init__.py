"""GPU physics for locomotion learning: the `locomotion.LocomotionEnv` robot on MuJoCo Warp, thousands of worlds at once.

kinematics.py  closed-form IK and the scripted trot in PyTorch, batched over worlds (ports of robot/leg.py, robot/gaits.py)
physics.py     BatchedRobot: the quadruped on MuJoCo Warp with a mass scale and friction per world, torch views of its state
servo.py       the servo model of sim/actuators.py as a Warp kernel (latency queue, quantisation, PD, torque-speed line)
env.py         BatchedLocomotionEnv: the observation, reward and termination of locomotion/env.py for every world
train.py       PPO with the rollouts kept on the GPU
progress.py    the one-line progress meter of a training run

The CPU environment stays the reference: each port is tested against it (tests/gpusim/). Needs `--extra gpu-sim` and PyTorch.
"""

import warp

# before mujoco_warp starts Warp: no start-up banner, and no line for every kernel module it loads (those are at info level)
warp.config.quiet = True
warp.config.log_level = warp.LOG_WARNING
