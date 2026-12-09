"""What the leg weighs in the simulator, per variant (docs/TORQUE_STUDY_PLAN.md, part B1).

For each variant of `mojito.sim.cable_drive`: the total mass, the mass beyond the hip-pitch axis and beyond the knee axis, the leg's
moment of inertia about those axes (links only, then with the joint armature the model adds to every joint), in the standing pose.
Writes results/torque_study/leg_inertia_audit.json. Needs mujoco.

    uv run --extra sim python scripts/torque_study/leg_inertia_audit.py
"""
import numpy as np

from mojito.results import results_path, write_result
from mojito.sim import cable_drive, gait_replay, mjcf
from mojito.sim.robot import SimRobot

LEG = "FL"


def inertia_matrix(sim_robot):
    mujoco = sim_robot._mujoco
    model, data = sim_robot.model, sim_robot.data
    mujoco.mj_forward(model, data)
    mass_matrix = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, data, mass_matrix)
    return mass_matrix


def audit(variant):
    height = gait_replay.TROT_STANCE_HEIGHT
    sim_robot = SimRobot(height=height, variant=variant)
    model, data = sim_robot.model, sim_robot.data
    mujoco = sim_robot._mujoco
    joint_id = lambda name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)  # noqa: E731
    dof = lambda name: int(model.jnt_dofadr[joint_id(name)])  # noqa: E731
    hip, knee = dof(f"{LEG}_hip_pitch"), dof(f"{LEG}_knee")
    armature = {"hip_pitch": float(model.dof_armature[hip]), "knee": float(model.dof_armature[knee])}
    full = inertia_matrix(sim_robot)
    links_only = full.copy()
    links_only[np.diag_indices_from(links_only)] -= model.dof_armature  # M without the armature on its diagonal

    def beyond(axis_joint, body_name):
        """Mass, and distance (m) of its centre of mass from the joint axis (axis along y), of everything below body `body_name`."""
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        axis_point = data.xanchor[joint_id(axis_joint)]
        centre = data.subtree_com[body_id]
        offset = centre - axis_point
        return float(model.body_subtreemass[body_id]), float(np.hypot(offset[0], offset[2]))

    thigh_mass, thigh_arm = beyond(f"{LEG}_hip_pitch", f"{LEG}_thigh")
    shank_mass, shank_arm = beyond(f"{LEG}_knee", f"{LEG}_shank")
    out = {
        "total_mass_kg": sim_robot.total_mass,
        "body_mass_kg": float(model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "body")]),
        "leg_mass_beyond_hip_pitch_axis_kg": thigh_mass, "its_centre_of_mass_from_hip_axis_m": thigh_arm,
        "leg_mass_beyond_knee_axis_kg": shank_mass, "its_centre_of_mass_from_knee_axis_m": shank_arm,
        "joint_armature_kg_m2": armature,
        "links_only_inertia_kg_m2": {"about_hip_pitch": float(links_only[hip, hip]), "about_knee": float(links_only[knee, knee])},
        "with_armature_inertia_kg_m2": {"about_hip_pitch": float(full[hip, hip]), "about_knee": float(full[knee, knee])},
        "note": "inertia is the mass-matrix diagonal of the joint, so it includes whatever is coupled through the other joints of the leg",
    }
    if variant.knee_cable:  # reduce to the coordinates the servos drive: (hip pitch, motor angle), with the knee = (motor - hip pitch) / N
        motor = dof(f"{LEG}_knee_motor")
        ratio = variant.pulley_ratio
        transform = np.zeros((model.nv, model.nv))  # columns: new coordinates; rows: old
        np.fill_diagonal(transform, 1.0)
        transform[knee, hip], transform[knee, motor] = -1.0 / ratio, 1.0 / ratio  # knee = (motor - hip) / N
        reduced_full = transform.T @ full @ transform
        reduced_links = transform.T @ links_only @ transform
        out["rigid_cable_reduced"] = {
            "about_hip_pitch_links_only": float(reduced_links[hip, hip]), "about_hip_pitch_with_armature": float(reduced_full[hip, hip]),
            "about_motor_links_only": float(reduced_links[motor, motor]), "about_motor_with_armature": float(reduced_full[motor, motor]),
            "meaning": "inertia a servo drives with the string taken as rigid: motor coordinate and hip-pitch coordinate, other joints fixed in the "
                       "kinematics of the cable (the leg's knee follows)"}
    return out


def main():
    runs = {name: audit(variant) for name, variant in cable_drive.VARIANTS.items()}
    out = {"what": "mass and inertia of the front-left leg in the simulator's standing pose at the trot's stance height, for each leg variant "
                   "(mojito/sim/cable_drive.py). Links are capsules with their mass spread along them; every joint also carries the model's armature "
                   f"({mjcf.JOINT_ARMATURE} kg·m²) and damping ({mjcf.JOINT_DAMPING} N·m·s/rad). Placeholder masses.",
           "servo_mass_kg": cable_drive.SERVO_MASS, "knee_servo_offset_m": cable_drive.KNEE_SERVO_OFFSET, "variants": runs}
    write_result(results_path("torque_study", "leg_inertia_audit.json"), out, indent=2)
    print(f"{'variant':24s} {'body':>6s} {'beyond hip':>11s} {'COM':>6s} {'I_hip links':>12s} {'I_knee links':>13s} {'I_knee +arm':>12s} {'I_hip +arm':>11s}")
    for name, a in runs.items():
        print(f"{name:24s} {a['body_mass_kg']:6.3f} {a['leg_mass_beyond_hip_pitch_axis_kg']*1000:9.1f} g {1000*a['its_centre_of_mass_from_hip_axis_m']:4.0f}mm "
              f"{a['links_only_inertia_kg_m2']['about_hip_pitch']:12.2e} {a['links_only_inertia_kg_m2']['about_knee']:13.2e} "
              f"{a['with_armature_inertia_kg_m2']['about_knee']:12.2e} {a['with_armature_inertia_kg_m2']['about_hip_pitch']:11.2e}")
        if "rigid_cable_reduced" in a:
            print("    cable reduced:", {k: f"{v:.2e}" for k, v in a["rigid_cable_reduced"].items() if k != "meaning"})


if __name__ == "__main__":
    main()
