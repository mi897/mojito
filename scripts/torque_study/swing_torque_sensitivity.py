"""What swing torque is made of, and how it changes with leg mass and with the servo armature (docs/TORQUE_STUDY_PLAN.md, part B4).

1. Decomposition. Each physics step of the scripted trot at 0.15 m/s, for each leg joint, the torque the servo has to supply is
       servo torque = (link inertia) qacc + armature qacc + bias - passive - constraint,
   where bias is gravity and Coriolis, passive is the joint damping, and the constraint force is the contact (zero while the foot
   is off the floor). The terms come from MuJoCo's own state after each step. Summarised over swing steps (foot load at most 0.5 N).
2. Grid. The trot at 0.15 m/s with the hip, thigh, shank and foot masses scaled by 1, 0.5, 0.25, 0.1 (the difference goes to the
   body: total mass unchanged) against the servo armature scaled by 1, 0.3, 0.1, 0. Swing and stance torque and the walk's outcome.
3. The same armature scaling for the body-mounted servos with a rigid cable to the knee.
Writes results/torque_study/swing_torque_sensitivity.json. Needs mujoco.

    uv run --extra sim python scripts/torque_study/swing_torque_sensitivity.py
"""
import dataclasses
from multiprocessing import Pool

import numpy as np

from mojito.results import results_path, write_result
from mojito.robot import gaits
from mojito.sim import cable_drive, gait_replay

CONTACT_FORCE = 0.5
JOINTS = ("abduction", "hip_pitch", "knee")
LINK_SCALES = (1.0, 0.5, 0.25, 0.1)
ARMATURE_SCALES = (1.0, 0.3, 0.1, 0.0)
VELOCITY = 0.15


class Recorder:
    """Per step and leg joint: servo torque and its terms (N·m), from the physics state after each step."""

    def __init__(self):
        self.rows = []

    def __call__(self, sim_robot, step_index):
        mujoco = sim_robot._mujoco
        model, data = sim_robot.model, sim_robot.data
        dofs = sim_robot.dof_addresses  # the leg joints in the order of joint_names()
        mass_times_acceleration = np.zeros(model.nv)
        mujoco.mj_mulM(model, data, mass_times_acceleration, data.qacc)
        armature = model.dof_armature[dofs] * data.qacc[dofs]
        self.rows.append(np.stack([mass_times_acceleration[dofs] - armature, armature, data.qfrc_bias[dofs], -data.qfrc_passive[dofs],
                                   -data.qfrc_constraint[dofs], data.qfrc_actuator[dofs]]))  # (6, 12): the five terms, then the servo torque


TERMS = ("link_inertia", "armature", "gravity_and_coriolis", "joint_damping", "contact")


def swing_summary(result, recorder):
    walking = result["time_s"] >= result["walk_start_s"]
    rows = np.array(recorder.rows)[walking].reshape(-1, 6, 4, 3)  # (T, term, leg, joint)
    terms, signed_servo = rows[:, :5], rows[:, 5]
    loads = result["foot_load_n"][walking]
    swing = loads <= CONTACT_FORCE  # (T, 4)
    torque = result["torque_nm"][walking].reshape(-1, 4, 3)
    residual = signed_servo - terms.sum(axis=1)  # the five terms must add up to the servo torque (the equation of motion)
    out = {"leg_steps_swing": int(swing.sum()), "leg_steps_stance": int((~swing).sum()),
           "equation_of_motion_residual_rms_nm": float(np.sqrt((residual ** 2).mean())),
           "equation_of_motion_residual_peak_nm": float(np.abs(residual).max())}
    for phase, mask in (("swing", swing), ("stance", ~swing)):
        servo = torque[mask]
        out[phase] = {
            "servo_torque_peak_nm": {j: float(servo[:, i].max()) for i, j in enumerate(JOINTS)},
            "servo_torque_rms_nm": {j: float(np.sqrt((servo[:, i] ** 2).mean())) for i, j in enumerate(JOINTS)},
            "term_rms_nm": {t: {j: float(np.sqrt((terms[:, k][mask][:, i] ** 2).mean())) for i, j in enumerate(JOINTS)} for k, t in enumerate(TERMS)},
            "term_peak_abs_nm": {t: {j: float(np.abs(terms[:, k][mask][:, i]).max()) for i, j in enumerate(JOINTS)} for k, t in enumerate(TERMS)},
        }
    return out


def one(args):
    label, variant, velocity, scale = args
    settings = gait_replay.settings_for(gaits.TROT)
    servo = dataclasses.replace(settings["servo"], torque_scale=scale)
    recorder = Recorder() if not variant.knee_cable else None  # the decomposition is written for joints driven directly
    result = gait_replay.run_gait(gaits.TROT, (velocity, 0.0), 0.0, cycles=3, height=settings["height"], servo=servo, variant=variant,
                                  step_callback=recorder)
    walking = result["time_s"] >= result["walk_start_s"]
    torque = result["torque_nm"][walking].reshape(-1, 4, 3)
    swing = result["foot_load_n"][walking] <= CONTACT_FORCE
    out = {"label": label, "link_mass_scale": variant.link_mass_scale, "armature_scale": variant.armature_scale, "knee_cable": variant.knee_cable,
           "body_servos_moved": list(variant.body_servos), "torque_scale": scale, "walked": result["walked"],
           "peak_torque_fraction_of_limit": result["peak_torque_fraction_of_limit"], "fraction_of_walking_saturated": result["fraction_of_walking_saturated"],
           "speed_ratio": result["measured_velocity_m_s"][0] / velocity, "max_tilt_deg": result["max_tilt_deg"], "total_mass_kg": result["total_mass_kg"]}
    if recorder is not None:
        out.update(swing_summary(result, recorder))
    else:
        for phase, mask in (("swing", swing), ("stance", ~swing)):
            values = torque[mask]
            out[phase] = {"servo_torque_peak_nm": {j: float(values[:, i].max()) for i, j in enumerate(JOINTS)},
                          "servo_torque_rms_nm": {j: float(np.sqrt((values[:, i] ** 2).mean())) for i, j in enumerate(JOINTS)}}
    return out


def main():
    base = cable_drive.VARIANTS
    jobs = [("decomposition_default", base["default"], VELOCITY, 1.0), ("decomposition_both_in_body", base["both_in_body"], VELOCITY, 1.0)]
    jobs += [(f"grid_mass{m:g}_armature{a:g}", dataclasses.replace(base["default"], link_mass_scale=m, armature_scale=a), VELOCITY, 1.0)
             for m in LINK_SCALES for a in ARMATURE_SCALES]
    jobs += [(f"rigid_cable_armature{a:g}", dataclasses.replace(base["both_in_body_rigid_cable"], armature_scale=a), VELOCITY, 1.0) for a in ARMATURE_SCALES]
    jobs += [(f"both_in_body_armature{a:g}", dataclasses.replace(base["both_in_body"], armature_scale=a), VELOCITY, 1.0) for a in ARMATURE_SCALES]
    with Pool(4) as pool:
        runs = pool.map(one, jobs)
    out = {"what": "swing-torque decomposition and sensitivity to leg mass and servo armature, scripted trot at 0.15 m/s, one run per cell, servo torque scale 1.0. "
                   "Swing = foot load at most 0.5 N. Terms: servo torque = link inertia x qacc + armature x qacc + gravity and Coriolis - damping - contact. "
                   "Placeholder masses, armature 1e-3 kg·m² (a placeholder, not a servo figure), damping 0.05.",
           "commanded_velocity_m_s": VELOCITY, "runs": runs}
    write_result(results_path("torque_study", "swing_torque_sensitivity.json"), out, indent=2)
    for r in runs:
        sw = r["swing"]["servo_torque_rms_nm"]
        pk = r["swing"]["servo_torque_peak_nm"]
        chatter = r["swing"]["servo_torque_rms_nm"]["knee"] > 1.0
        print(f"{'(chatters at the limit) ' if chatter else ''}{r['label']:34s} swing rms hip/knee {sw['hip_pitch']:.3f}/{sw['knee']:.3f}  peak {pk['hip_pitch']:.2f}/{pk['knee']:.2f}  "
              f"stance peak knee {r['stance']['servo_torque_peak_nm']['knee']:.2f}  peak frac {r['peak_torque_fraction_of_limit']:.3f} speed {r['speed_ratio']:.3f} tilt {r['max_tilt_deg']:.1f}")
    for key in ("decomposition_default", "decomposition_both_in_body"):
        r = next(x for x in runs if x["label"] == key)
        print("   residual rms/peak N·m:", r["equation_of_motion_residual_rms_nm"], r["equation_of_motion_residual_peak_nm"])
        print(key, "swing RMS terms (N·m) hip_pitch / knee:")
        for t in TERMS:
            print(f"   {t:22s} {r['swing']['term_rms_nm'][t]['hip_pitch']:.4f} / {r['swing']['term_rms_nm'][t]['knee']:.4f}")


if __name__ == "__main__":
    main()
