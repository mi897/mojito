"""Throughput of MuJoCo backends on the placeholder quadruped: CPU MuJoCo, MJX (JAX), MJX with impl='warp', MuJoCo Warp.

Why: choosing the GPU physics for locomotion learning (docs/STAGE2.md, "GPU physics"). What is timed: one control period =
SUBSTEPS physics steps of the model's timestep, each with a PD torque toward the standing pose clipped to the servo's stall
torque (torque = kp (target - angle) - kd velocity, the trot gains of `gait_replay.TROT_SERVO`), on `nworld` copies at once.
The robot only stands: no gait, servo latency, sensors, IK or policy, so it is an upper bound on what an environment gets.
The body height after the run is printed for every backend as a check that they simulate the same thing.

Backends that are not installed are skipped: MuJoCo Warp comes with `--extra gpu-sim`; MJX and JAX are not project
dependencies (install `mujoco-mjx[warp]==<mujoco version>` and `jax[cuda12]` by hand to time them).

    uv run --extra sim --extra gpu-sim python scripts/gpusim/benchmark_backends.py [--nworld 1024 4096 16384 65536]

Writes results/gpusim/gpu_backend_benchmark.json (or --out).
"""
import argparse
import importlib.util
import os
import time

import mujoco
import numpy as np

from mojito.locomotion.env import CONTROL_PERIOD
from mojito.results import results_path, write_result
from mojito.sim import actuators
from mojito.sim.gait_replay import TROT_SERVO
from mojito.sim.robot import SimRobot

# JAX takes 75% of the GPU memory at start by default, which leaves too little for Warp in the same process
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

SERVO = actuators.ServoParams(**TROT_SERVO)
PERIODS = 25  # control periods per timing: 0.5 s of simulated time
REPEATS = 3   # timings per case; the median is reported (the GPU is shared with the desktop, so single timings vary)


def setup():
    robot = SimRobot()
    targets = robot.joint_angles().copy()
    return robot, targets


SUBSTEPS = int(round(CONTROL_PERIOD / SimRobot().timestep))  # physics steps per control period, as LocomotionEnv takes


def run_cpu(nworld, robot, targets):
    """One world on one CPU core (nworld is ignored: the CPU environment steps one robot per process)."""
    model, data = robot.model, mujoco.MjData(robot.model)
    qpos_addresses, dof_addresses, actuator_ids = robot.qpos_addresses, robot.dof_addresses, robot.actuator_ids
    timings = []
    for _ in range(REPEATS):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = robot.data.qpos
        started = time.perf_counter()
        for _ in range(PERIODS * SUBSTEPS):
            torque = SERVO.kp * (targets - data.qpos[qpos_addresses]) - SERVO.kd * data.qvel[dof_addresses]
            data.ctrl[actuator_ids] = np.clip(torque, -SERVO.stall_torque, SERVO.stall_torque)
            mujoco.mj_step(model, data)
        timings.append(time.perf_counter() - started)
    return timings, None, float(data.qpos[2]), 1


def run_mjwarp(nworld, robot, targets):
    import mujoco_warp as mjw
    import warp as wp
    stall, kp, kd = SERVO.stall_torque, SERVO.kp, SERVO.kd
    model = mjw.put_model(robot.model)

    def fresh():
        return mjw.put_data(robot.model, robot.data, nworld=nworld, nconmax=16, njmax=96)

    data = fresh()
    qpos_addresses, dof_addresses, actuator_ids = (wp.array(np.asarray(x, np.int32), dtype=int) for x in
                                                   (robot.qpos_addresses, robot.dof_addresses, robot.actuator_ids))
    target_array = wp.array(targets.astype(np.float32), dtype=float)

    @wp.kernel
    def pd_torque(qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float), targets: wp.array(dtype=float),
                  qpos_addresses: wp.array(dtype=int), dof_addresses: wp.array(dtype=int), actuator_ids: wp.array(dtype=int),
                  ctrl: wp.array2d(dtype=float)):
        world, joint = wp.tid()
        torque = kp * (targets[joint] - qpos[world, qpos_addresses[joint]]) - kd * qvel[world, dof_addresses[joint]]
        ctrl[world, actuator_ids[joint]] = wp.clamp(torque, -stall, stall)

    def period(data):
        for _ in range(SUBSTEPS):
            wp.launch(pd_torque, dim=(nworld, 12), inputs=[data.qpos, data.qvel, target_array, qpos_addresses, dof_addresses, actuator_ids],
                      outputs=[data.ctrl])
            mjw.step(model, data)

    started = time.perf_counter()
    period(data)  # compiles the kernels (cached on disk after the first run)
    wp.synchronize()
    first_call = time.perf_counter() - started
    data = fresh()
    with wp.ScopedCapture() as capture:  # one CUDA graph per control period; it keeps pointers to `data`'s arrays
        period(data)
    start = fresh()  # so restart by copying into those arrays, never by replacing `data`
    timings = []
    for _ in range(REPEATS):
        for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time"):
            wp.copy(getattr(data, name), getattr(start, name))
        wp.synchronize()
        started = time.perf_counter()
        for _ in range(PERIODS):
            wp.capture_launch(capture.graph)
        wp.synchronize()
        timings.append(time.perf_counter() - started)
    return timings, first_call, float(data.qpos.numpy()[0, 2]), nworld


def run_mjx(nworld, robot, targets, impl):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx
    options = {} if impl == "jax" else {"naconmax": 16 * nworld, "njmax": 96}
    model = mjx.put_model(robot.model, impl=impl)
    one = mjx.put_data(robot.model, robot.data, impl=impl, **options)
    qpos_addresses, dof_addresses, actuator_ids, target_array = (jnp.asarray(x) for x in
                                                                 (robot.qpos_addresses, robot.dof_addresses, robot.actuator_ids, targets))

    def physics_step(data, _):
        torque = jnp.clip(SERVO.kp * (target_array - data.qpos[qpos_addresses]) - SERVO.kd * data.qvel[dof_addresses],
                          -SERVO.stall_torque, SERVO.stall_torque)
        return mjx.step(model, data.replace(ctrl=data.ctrl.at[actuator_ids].set(torque))), None

    def period(data):
        return jax.lax.scan(physics_step, data, None, length=SUBSTEPS)[0]

    def fresh():
        return jax.block_until_ready(jax.vmap(lambda _: one)(jnp.arange(nworld)))

    step = jax.jit(jax.vmap(period))
    data = fresh()
    started = time.perf_counter()
    jax.block_until_ready(step(data))
    first_call = time.perf_counter() - started
    timings = []
    for _ in range(REPEATS):
        data = fresh()
        started = time.perf_counter()
        for _ in range(PERIODS):
            data = step(data)
        jax.block_until_ready(data)
        timings.append(time.perf_counter() - started)
    return timings, first_call, float(np.asarray(data.qpos[0, 2])), nworld


BACKENDS = {
    "cpu": (None, run_cpu),
    "mjwarp": ("mujoco_warp", run_mjwarp),
    "mjx_jax": ("jax", lambda n, r, t: run_mjx(n, r, t, "jax")),
    "mjx_warp": ("jax", lambda n, r, t: run_mjx(n, r, t, "warp")),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nworld", type=int, nargs="+", default=[1024, 4096, 16384, 65536])
    parser.add_argument("--backends", nargs="+", default=list(BACKENDS), choices=list(BACKENDS))
    parser.add_argument("--max-mjx-nworld", type=int, default=16384, help="MJX is skipped above this: MJX (JAX) is slow, and MJX with impl='warp' ran out of GPU memory at 65536 beside JAX")
    parser.add_argument("--out", default=results_path("gpusim", "gpu_backend_benchmark.json"))
    args = parser.parse_args()
    robot, targets = setup()
    rows = []
    for name in args.backends:
        module, function = BACKENDS[name]
        if module is not None and importlib.util.find_spec(module) is None:
            print(f"{name}: {module} not installed, skipped")
            continue
        for nworld in [1] if name == "cpu" else args.nworld:
            if name.startswith("mjx") and nworld > args.max_mjx_nworld:
                continue
            timings, first_call, body_height, worlds = function(nworld, robot, targets)
            seconds = float(np.median(timings))
            physics_steps = worlds * PERIODS * SUBSTEPS
            row = {"backend": name, "nworld": worlds, "seconds_each": timings, "seconds": seconds, "physics_steps_per_s": physics_steps / seconds,
                   "control_steps_per_s": worlds * PERIODS / seconds, "physics_steps_per_s_slowest": physics_steps / max(timings), "first_call_seconds": first_call,
                   "body_height_after_m": body_height}
            rows.append(row)
            print(f"{name:9s} nworld {worlds:6d}  {row['physics_steps_per_s']:10.0f} physics steps/s  "
                  f"{row['control_steps_per_s']:9.0f} control steps/s  body height {body_height:.5f} m"
                  + ("" if first_call is None else f"  (first call {first_call:.1f} s)"), flush=True)
    device = "cpu"
    if importlib.util.find_spec("warp") is not None:
        import warp as wp
        device = wp.get_cuda_device(0).name if wp.get_cuda_device_count() else "cpu"
    write_result(args.out, {
        "what": "Physics throughput of MuJoCo backends on the placeholder quadruped standing under a PD torque (docs/STAGE2.md, GPU physics)",
        "gpu": device, "substeps_per_control_period": SUBSTEPS, "periods": PERIODS, "repeats": REPEATS,
        "note": "seconds is the median of the repeats; the GPU also drove the desktop during the run", "timestep_s": robot.timestep,
        "servo_kp": SERVO.kp, "servo_kd": SERVO.kd, "stall_torque_n_m": SERVO.stall_torque,
        "not_included": "gait, servo latency and torque-speed line, sensors, IK, policy, resets", "runs": rows})


if __name__ == "__main__":
    main()
