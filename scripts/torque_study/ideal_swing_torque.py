"""The torque the swing needs, against the torque the servos deliver (docs/TORQUE_STUDY_PLAN.md, part B4).

For the scripted trot, the commanded joint trajectory of every swing leg (the closed-form IK of the commanded feet, smooth) is pushed
through MuJoCo's inverse dynamics with the body held still: ideal torque = (link inertia + armature) qacc + gravity and Coriolis
- damping, with qacc from finite differences of the commanded angles. That is what a perfect, instant servo would supply to follow the
command. The measured swing torque of the same run (servo with 20 ms latency and the PCA9685's 0.66 degree steps) is printed next to it,
and a run with the quantisation removed. Under a cable drive the knee row is the motor's: tau_motor = tau_knee_links / N + J_motor qacc_motor
and the hip servo carries tau_hip_links - tau_knee_links / N (virtual work of the loop; see mojito/sim/cable_drive.py).
Writes results/torque_study/ideal_swing_torque.json. Needs mujoco.

    uv run --extra sim python scripts/torque_study/ideal_swing_torque.py
"""
import dataclasses
from multiprocessing import Pool

import numpy as np

from mojito.results import results_path, write_result
from mojito.robot import gaits
from mojito.sim import cable_drive, gait_replay, mjcf
from mojito.sim.robot import SimRobot

CONTACT_FORCE = 0.5
JOINTS = ("abduction", "hip_pitch", "knee")
VELOCITIES = (0.10, 0.15, 0.20)
LINK_SCALES = (1.0, 0.5, 0.25, 0.1)


def commanded_trajectory(sim_robot, velocity, cycles=3):
    """Walking-phase commanded joint angles (T, 4, 3), swing mask (T, 4) of the command, and the time step, for the trot as run_gait runs it."""
    settings = gait_replay.settings_for(gaits.TROT)
    height, kinematics, timestep = sim_robot.stance_height, sim_robot.kinematics, sim_robot.timestep
    home = kinematics.stance(height)
    stand_time, ramp_time = 1.0, 0.5
    n_steps = int(round((stand_time + ramp_time + cycles * gaits.TROT.period) / timestep))
    times = np.arange(n_steps) * timestep
    targets, contact = gait_replay.commanded_feet(gaits.TROT, home, times, stand_time, ramp_time, (velocity, 0.0), 0.0)
    angles = kinematics.solve(targets)  # (T, 4, 3)
    walking = times >= stand_time + ramp_time
    return angles, ~contact, walking, timestep, settings


def ideal_torque(variant, velocity, cable_ratio=None):
    """(T, 4, 3) torque a perfect servo would supply for the commanded trajectory, and the masks."""
    sim_robot = SimRobot(height=gait_replay.TROT_STANCE_HEIGHT, variant=variant)
    angles, swing, walking, timestep, _ = commanded_trajectory(sim_robot, velocity)
    mujoco = sim_robot._mujoco
    model = sim_robot.model
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    data = mujoco.MjData(model)
    velocity_q = np.gradient(angles, timestep, axis=0)
    acceleration_q = np.gradient(velocity_q, timestep, axis=0)
    dofs = sim_robot.dof_addresses.reshape(4, 3)
    qpos = sim_robot.qpos_addresses.reshape(4, 3)
    out = np.zeros_like(angles)
    base_qpos = np.array([0, 0, sim_robot.start_height, 1, 0, 0, 0], float)
    hip_slot, knee_slot = 1, 2
    if cable_ratio is not None:
        knee_dof_armature = model.dof_armature[dofs[:, knee_slot]].copy()
    for step in np.flatnonzero(walking):
        data.qpos[:7] = base_qpos
        data.qvel[:] = 0.0
        data.qacc[:] = 0.0
        data.qpos[qpos] = angles[step]
        data.qvel[dofs] = velocity_q[step]
        data.qacc[dofs] = acceleration_q[step]
        mujoco.mj_inverse(model, data)
        out[step] = data.qfrc_inverse[dofs]
    if cable_ratio is not None:  # re-express the leg's joint-space torque as motor torques (the knee armature stays that of the pulley)
        n = cable_ratio
        knee_links = out[..., knee_slot] - (cable_drive.PULLEY_INERTIA - knee_dof_armature[None, :]) * acceleration_q[..., knee_slot]
        motor_acceleration = acceleration_q[..., hip_slot] + n * acceleration_q[..., knee_slot]
        motor_torque = knee_links / n + mjcf.JOINT_ARMATURE * variant.armature_scale * motor_acceleration
        out = out.copy()
        out[..., hip_slot] = out[..., hip_slot] - knee_links / n
        out[..., knee_slot] = motor_torque
    return out, swing, walking


def stats(values):
    return {j: {"peak_nm": float(np.abs(values[:, i]).max()), "rms_nm": float(np.sqrt((values[:, i] ** 2).mean()))} for i, j in enumerate(JOINTS)}


def measured(variant, velocity, resolution=None):
    settings = gait_replay.settings_for(gaits.TROT)
    servo = settings["servo"] if resolution is None else dataclasses.replace(settings["servo"], resolution=resolution)
    result = gait_replay.run_gait(gaits.TROT, (velocity, 0.0), 0.0, cycles=3, height=settings["height"], servo=servo, variant=variant)
    walking = result["time_s"] >= result["walk_start_s"]
    swing = result["foot_load_n"][walking] <= CONTACT_FORCE
    torque = result["torque_nm"][walking].reshape(-1, 4, 3)
    return stats(torque[swing]), {"peak_torque_fraction_of_limit": result["peak_torque_fraction_of_limit"], "walked": result["walked"],
                                  "speed_ratio": result["measured_velocity_m_s"][0] / velocity}


def one(args):
    label, variant, velocity, with_cable = args
    ideal, swing, walking = ideal_torque(variant if not with_cable else dataclasses.replace(variant, knee_cable=False), velocity,
                                         cable_ratio=variant.pulley_ratio if with_cable else None)
    ideal_swing = ideal[walking][swing[walking]]
    measured_swing, outcome = measured(variant, velocity)
    out = {"label": label, "commanded_velocity_m_s": velocity, "link_mass_scale": variant.link_mass_scale, "body_servos_moved": list(variant.body_servos),
           "cable": with_cable, "ideal_swing": stats(ideal_swing), "measured_swing": measured_swing, **outcome}
    if not with_cable:
        fine, _ = measured(variant, velocity, resolution=1e-6)
        out["measured_swing_without_quantisation"] = fine
    return out


def main():
    base = cable_drive.VARIANTS
    jobs = []
    for velocity in VELOCITIES:
        jobs += [("default", base["default"], velocity, False), ("default_servo_at_knee", base["default_servo_at_knee"], velocity, False),
                 ("both_in_body", base["both_in_body"], velocity, False), ("both_in_body_rigid_cable", base["both_in_body_rigid_cable"], velocity, True)]
    jobs += [(f"default_leg_mass_x{m:g}", dataclasses.replace(base["default"], link_mass_scale=m), 0.15, False) for m in LINK_SCALES[1:]]
    with Pool(4) as pool:
        runs = pool.map(one, jobs)
    out = {"what": "swing torque a perfect servo would need for the commanded trot (inverse dynamics, body held still, contacts off) against the swing torque "
                   "of the servo model in the same trot (one run per row, torque scale 1.0). Swing = commanded flight for the ideal column, foot load at most "
                   "0.5 N for the measured one. The cable rows are the analytic motor and hip-servo torques of an ideal loop (pulley ratio 1) with the "
                   "measured column from the rigid-cable run. Placeholder masses, armature, servo.", "runs": runs}
    write_result(results_path("torque_study", "ideal_swing_torque.json"), out, indent=2)
    print(f"{'label':28s} {'v':>5s}  {'ideal rms hip/knee':>20s} {'ideal peak hip/knee':>21s} | {'measured rms':>14s} {'measured peak':>15s} | no-quantisation rms")
    for r in runs:
        i, m = r["ideal_swing"], r["measured_swing"]
        q = r.get("measured_swing_without_quantisation")
        print(f"{r['label']:28s} {r['commanded_velocity_m_s']:5.2f}  {i['hip_pitch']['rms_nm']:9.3f}/{i['knee']['rms_nm']:.3f}   {i['hip_pitch']['peak_nm']:9.3f}/{i['knee']['peak_nm']:.3f}"
              f" | {m['hip_pitch']['rms_nm']:6.3f}/{m['knee']['rms_nm']:.3f}  {m['hip_pitch']['peak_nm']:6.2f}/{m['knee']['peak_nm']:.2f}"
              + (f" | {q['hip_pitch']['rms_nm']:.3f}/{q['knee']['rms_nm']:.3f}" if q else ""))


if __name__ == "__main__":
    main()
