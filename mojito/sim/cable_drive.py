"""Leg variants for the torque study (docs/TORQUE_STUDY_PLAN.md): where the servos' mass sits, and a generic cable drive.

A `LegVariant` changes the simulator's quadruped in two independent ways, without touching the URDF or the gait code:

    mass placement   `body_servos`: roles ("hip", "thigh") whose servo mass (`SERVO_MASS`, kg per leg) is taken out of that link and
                     added to the body. `knee_servo_at_knee`: the thigh's servo mass is a point mass at the knee end of the thigh
                     (`KNEE_SERVO_OFFSET` above the knee axis) instead of being spread along the whole thigh.
    cable drive      `knee_cable`: the knee is not driven directly. A virtual motor joint sits in the body on the hip axis
                     (the servo, with its armature) and drives the knee through a closed loop of string over two pulleys.

The loop (ideal, inextensible, never slack) joins a pulley of radius `motor_pulley_radius` on the motor to a pulley of radius
`knee_pulley_radius` on the knee, along the thigh. A loop between two pulleys whose centres are a fixed distance apart (the
thigh) keeps its length when the pulleys turn by equal arc lengths *in the thigh frame*:

    motor_pulley_radius (motor_angle - hip_pitch) = knee_pulley_radius knee      ->      motor_angle = hip_pitch + N knee,
    N = knee_pulley_radius / motor_pulley_radius

(`motor_angle` is measured in the body frame, so with N = 1 the motor holds the shank's absolute angle). By virtual work
(motor_power = tau_motor d(motor_angle)/dt) the motor torque gives the knee N tau_motor and, as a reaction, the hip pitch joint
tau_motor. MuJoCo does this itself from a fixed tendon with coefficients (1, -1, -N) on (motor, hip pitch, knee), and a tendon
stiffness and damping stand for the string's stiffness and loss. Not modelled: slack, string or pulley mass, friction, the string's
route round the abduction axis (the cable is taken to run along it, so abduction does not change its length), and the hip-pitch servo
in the body is a concentric shaft (direct drive). The servo's torque-speed line and PD act on the motor angle.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

from ..geometry.placeholders import SIM_QUADRUPED
from ..robot import body
from . import mjcf

SERVO_MASS = 0.060         # kg, the listed servo (docs/STAGE2.md, "Mass budget"); one per joint
KNEE_SERVO_OFFSET = 0.020  # m, where the knee servo's centre of mass sits above the knee axis when it is placed (assumption)
CABLE_STIFFNESS = 100.0    # N·m/rad on the motor coordinate: a ~1 mm Dyneema string on 15 mm pulleys is of this order (assumption)
CABLE_DAMPING = 0.5        # N·m·s/rad (about critical for the motor and knee inertias of the model)
PULLEY_INERTIA = 1e-5      # kg·m^2, the knee pulley's own inertia that replaces the servo's armature at the knee (assumption)
KNEE_SLOT = 2              # the knee is the third joint of a leg: (abduction, hip pitch, knee)
HIP_SLOT = 1


@dataclass(frozen=True)
class LegVariant:
    name: str
    body_servos: tuple = ()
    knee_servo_at_knee: bool = False
    knee_cable: bool = False
    pulley_ratio: float = 1.0   # N = knee pulley radius / motor pulley radius
    cable_stiffness: float | None = CABLE_STIFFNESS  # N·m/rad; None: an inextensible string (an equality constraint, no stiffness to tune)
    cable_damping: float = CABLE_DAMPING
    link_mass_scale: float = 1.0   # hip, thigh, shank and foot masses times this; the difference goes to the body (total mass unchanged)
    armature_scale: float = 1.0    # the servos' armature (mjcf.JOINT_ARMATURE) times this, every joint (the motor joint under a cable)

    def role_masses(self, design=SIM_QUADRUPED) -> dict:
        """Role masses (kg) of `design` after moving the servos named in `body_servos` into the body. Total mass is unchanged."""
        masses = dict(design.masses)
        for role in ("hip", "thigh", "shank", "foot"):
            masses["body"] += 4 * masses[role] * (1.0 - self.link_mass_scale)
            masses[role] *= self.link_mass_scale
        for role in self.body_servos:
            masses[role] -= SERVO_MASS
            masses["body"] += 4 * SERVO_MASS
        if self.knee_servo_at_knee:
            masses["thigh"] -= SERVO_MASS  # the servo is added back below as a point mass on the thigh
        return masses

    def transform(self, mjcf_text: str) -> str:
        """The MJCF with this variant's point masses, virtual motor joints and tendons added."""
        root = ET.fromstring(mjcf_text)
        root.find("default/joint").set("armature", str(mjcf.JOINT_ARMATURE * self.armature_scale))
        bodies = {element.get("name"): element for element in root.iter("body")}
        if self.knee_servo_at_knee and "thigh" not in self.body_servos:
            for leg_name in body.LEG_NAMES:
                ET.SubElement(bodies[f"{leg_name}_thigh"], "geom", type="sphere", size="0.01", mass=str(SERVO_MASS),
                              pos=f"0 0 {-(SIM_QUADRUPED.lower_length - KNEE_SERVO_OFFSET)}", rgba="0.9 0.5 0.1 0.6")
        if self.knee_servo_at_knee and "thigh" in self.body_servos:
            raise ValueError("knee_servo_at_knee and a body-mounted thigh servo are exclusive")
        if self.knee_cable:
            self._add_cables(root, bodies)
        return ET.tostring(root, encoding="unicode")

    def _add_cables(self, root, bodies) -> None:
        # A stiff string against the small knee inertia is stiff for the default explicit Euler step: use the implicit integrator,
        # which treats joint and tendon damping implicitly (only the variants with a cable run it; the others are as in main).
        root.find("option").set("integrator", "implicitfast")
        tendons = ET.SubElement(root, "tendon")
        actuators = root.find("actuator")
        worldbody_root = bodies["body"]
        for leg_name in body.LEG_NAMES:
            motor_joint = f"{leg_name}_knee_motor"
            rotor = ET.SubElement(worldbody_root, "body", name=f"{leg_name}_knee_rotor", pos="0 0 0")
            ET.SubElement(rotor, "joint", name=motor_joint, type="hinge", axis="0 1 0")
            ET.SubElement(rotor, "geom", type="sphere", size="0.002", mass="1e-4", contype="0", conaffinity="0")
            # the knee joint is now a pulley on a bearing: no servo armature or gearbox damping there
            for joint in root.iter("joint"):
                if joint.get("name") == f"{leg_name}_knee":
                    joint.set("armature", str(PULLEY_INERTIA))
                    joint.set("damping", "0")
            string = {} if self.cable_stiffness is None else dict(stiffness=str(self.cable_stiffness), damping=str(self.cable_damping), springlength="0 0")
            fixed = ET.SubElement(tendons, "fixed", name=f"{leg_name}_cable", **string)
            ET.SubElement(fixed, "joint", joint=motor_joint, coef="1")
            ET.SubElement(fixed, "joint", joint=f"{leg_name}_hip_pitch", coef="-1")
            ET.SubElement(fixed, "joint", joint=f"{leg_name}_knee", coef=str(-self.pulley_ratio))
            if self.cable_stiffness is None:  # length of the loop fixed at zero stretch: a constraint, the limit of an infinitely stiff string
                equality = root.find("equality")
                if equality is None:
                    equality = ET.SubElement(root, "equality")
                ET.SubElement(equality, "tendon", tendon1=f"{leg_name}_cable", solref=f"{2 * 0.002} 1")
            for motor in actuators.iter("motor"):  # the knee servo now turns the motor joint
                if motor.get("name") == f"{leg_name}_knee":
                    motor.set("joint", motor_joint)

    # ----- the transmission seen from the servo -----
    def motor_targets(self, joint_targets):
        """Servo targets for joint targets (..., 12): the knee entry becomes motor_angle = hip_pitch + N knee (else unchanged)."""
        joint_targets = np.asarray(joint_targets, float)
        if not self.knee_cable:
            return joint_targets
        legs = joint_targets.reshape(*joint_targets.shape[:-1], 4, 3).copy()
        legs[..., KNEE_SLOT] = legs[..., HIP_SLOT] + self.pulley_ratio * legs[..., KNEE_SLOT]
        return legs.reshape(joint_targets.shape)

    def attach(self, sim_robot) -> None:
        """Point the robot's knee slots at the motor joints and put the motors where the cable leaves no stretch."""
        if not self.knee_cable:
            return
        mujoco = sim_robot._mujoco
        model, data = sim_robot.model, sim_robot.data
        for leg_index, leg_name in enumerate(body.LEG_NAMES):
            motor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg_name}_knee_motor")
            slot = 3 * leg_index + KNEE_SLOT
            hip_angle = data.qpos[sim_robot.qpos_addresses[3 * leg_index + HIP_SLOT]]
            knee_angle = data.qpos[sim_robot.qpos_addresses[slot]]
            sim_robot.knee_joint_addresses = getattr(sim_robot, "knee_joint_addresses", {})
            sim_robot.knee_joint_addresses[leg_index] = (sim_robot.qpos_addresses[slot], sim_robot.dof_addresses[slot])
            sim_robot.qpos_addresses[slot] = model.jnt_qposadr[motor_id]
            sim_robot.dof_addresses[slot] = model.jnt_dofadr[motor_id]
            data.qpos[model.jnt_qposadr[motor_id]] = hip_angle + self.pulley_ratio * knee_angle
        mujoco.mj_forward(model, data)

    def knee_angles(self, sim_robot) -> np.ndarray:
        """(4,) true knee joint angles, rad (the knee slot of `joint_angles()` is the motor angle under a cable drive)."""
        if not self.knee_cable:
            return sim_robot.joint_angles().reshape(4, 3)[:, KNEE_SLOT]
        return np.array([sim_robot.data.qpos[sim_robot.knee_joint_addresses[i][0]] for i in range(4)])


DEFAULT = LegVariant("default")
VARIANTS = {
    "default": DEFAULT,
    "default_servo_at_knee": LegVariant("default_servo_at_knee", knee_servo_at_knee=True),
    "knee_in_body": LegVariant("knee_in_body", body_servos=("thigh",)),
    "both_in_body": LegVariant("both_in_body", body_servos=("hip", "thigh")),
    "both_in_body_cable": LegVariant("both_in_body_cable", body_servos=("hip", "thigh"), knee_cable=True),
    "both_in_body_rigid_cable": LegVariant("both_in_body_rigid_cable", body_servos=("hip", "thigh"), knee_cable=True, cable_stiffness=None),
}
