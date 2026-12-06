"""Placeholder dimensions of the example robots, in one place.

No robot exists yet: every number here is a stand-in until the owner supplies
real ones (`CLAUDE.md`, open question 1). The generators in `robots.py` write
them into the URDFs in `robots/`, which are then the source of truth for
geometry; `mojito.robot.leg` and `mojito.robot.body` re-export the same
values for the legacy 3-joint leg model and the quadruped body.

Two placeholder quadrupeds are written here: the Stage 0-1 one (`NOMINAL_LENGTHS`, `BODY_LENGTH`, `BODY_WIDTH`,
`STAND_HEIGHT`, also as `STAGE1_QUADRUPED`), and the larger one the Stage 2 simulator uses (`SIM_QUADRUPED`, with
masses). Both are `QuadrupedDesign`s; the simulation functions take `design=` and default to `SIM_QUADRUPED`.

Units: metres, radians and kilograms.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

# Leg link lengths: (abduction offset, upper leg, lower leg).
NOMINAL_LENGTHS = np.array([0.04, 0.12, 0.12])

# Leg joint limits, rows = joints (abduction, hip pitch, knee), columns = (low, high).
# The knee only bends one way and stops short of straight, which keeps the
# inverse kinematics unique and away from the full-extension singularity.
JOINT_LIMITS = np.array(
    [
        [-0.6, 0.6],  # abduction
        [0.0, 1.5],  # hip pitch
        [-2.3, -0.3],  # knee
    ]
)

# Length scale that makes leg positions dimensionless: upper + lower leg.
LEG_REACH = float(NOMINAL_LENGTHS[1] + NOMINAL_LENGTHS[2])

# Quadruped body: shoulder spacing.
BODY_LENGTH = 0.24  # front shoulders to rear shoulders
BODY_WIDTH = 0.10  # left shoulders to right shoulders

# Shoulder height above the ground when the Stage 0-1 quadruped stands (feet under the hips).
STAND_HEIGHT = 0.17


@dataclass(frozen=True)
class QuadrupedDesign:
    """One set of placeholder dimensions (and, for physics, masses) of the four-legged robot. Metres and kilograms.

    abduction_offset, upper_length, lower_length   the leg, the same for all four legs (`lengths` gives them as (3,))
    body_length, body_width                         shoulder spacing: front to rear, left to right
    stance_height                                   shoulder height above the ground when standing, feet under the hips
    masses                                          kg by role: "body", and per leg "hip", "thigh", "shank", "foot", the
                                                    roles `mojito.sim.mjcf` builds the model with. Stored read-only (a
                                                    MappingProxyType; `dict(design.masses)` for a copy); change it with
                                                    `dataclasses.replace`. A role it leaves out, or all of them when it is
                                                    None (a geometry-only design such as STAGE1_QUADRUPED), gets
                                                    `mjcf.DEFAULT_MASSES` when the design is built in physics.
    """
    abduction_offset: float
    upper_length: float
    lower_length: float
    body_length: float
    body_width: float
    stance_height: float
    masses: dict | None = field(default=None, hash=False)

    def __post_init__(self):
        if self.masses is not None:
            object.__setattr__(self, "masses", MappingProxyType(dict(self.masses)))

    # A MappingProxyType cannot be pickled (multiprocessing sends designs to workers): pickle the masses as a plain dict.
    def __getstate__(self):
        state = dict(self.__dict__)
        state["masses"] = None if self.masses is None else dict(self.masses)
        return state

    def __setstate__(self, state):
        for name, value in state.items():
            object.__setattr__(self, name, value)
        self.__post_init__()

    @property
    def lengths(self) -> np.ndarray:
        """(3,) abduction offset, upper, lower length."""
        return np.array([self.abduction_offset, self.upper_length, self.lower_length])

    @property
    def total_mass(self) -> float:
        """Body plus four legs, kg: masses["body"] + 4 (hip + thigh + shank + foot). Raises ValueError without masses."""
        if self.masses is None:
            raise ValueError("this design has no masses (geometry only); in physics it is built with mjcf.DEFAULT_MASSES")
        return self.masses["body"] + 4 * sum(mass for role, mass in self.masses.items() if role != "body")


# The Stage 0-1 quadruped (geometry only: the leg network, the body and gait demos), from the numbers above.
STAGE1_QUADRUPED = QuadrupedDesign(
    abduction_offset=float(NOMINAL_LENGTHS[0]), upper_length=float(NOMINAL_LENGTHS[1]),
    lower_length=float(NOMINAL_LENGTHS[2]), body_length=BODY_LENGTH, body_width=BODY_WIDTH, stance_height=STAND_HEIGHT)

# The Stage 2 simulator's quadruped (docs/STAGE2.md, "Sizing"): legs and body length 1.25 times the Stage 0-1 ones, so the
# listed servos are not oversized against the legs, and a wider body. The stance height is the one the stand test and the
# crawl use; the tuned trot stands lower (`mojito.sim.gait_replay.TROT_STANCE_HEIGHT`). Servos are listed at 60 g.
# The masses are the mass budget's, by simulator role (`role_masses_for_simulator_kg` in results/body/mass_budget.json, 1.559 kg
# in all, 0.763 kg of it assumed: docs/STAGE2.md, "Mass budget"); tests/robot/test_budget.py checks they still match it.
# Before this they were guesses (body 0.8, hip 0.06, thigh 0.10, shank 0.06, foot 0.01 kg: 1.72 kg).
SIM_QUADRUPED = QuadrupedDesign(
    abduction_offset=0.05, upper_length=0.15, lower_length=0.15, body_length=0.30, body_width=0.15, stance_height=0.2125,
    masses={"body": 0.6866, "hip": 0.0854, "thigh": 0.1003, "shank": 0.0223, "foot": 0.01})


# The same robot with every servo in the body (docs/STAGE2.md, "Servos in the body"): the abduction servos on the front and rear
# walls, and the hip-pitch and knee servo of each leg together in that leg's corner. A servo's mass is its 60 g with the horn,
# screws and bracket that go with it (15 g, results/body/mass_budget.json); the Hall sensor boards (3 g) stay on their joints.
# `mjcf` places the two extra roles in the body when a design has them; what is left in a hip link or thigh is its link and its
# board. The total is unchanged. The knee drive (rod, belt) that a servo away from its joint needs is NOT weighed.
SERVO_WITH_MOUNT = 0.060 + 0.015      # kg, one servo with horn, screws and bracket
ABDUCTION_SERVO_WITH_BOARD = SERVO_WITH_MOUNT + 0.003
MOTOR_LAYOUTS = ("in_links", "in_body")
SIM_QUADRUPED_MOTORS_IN_BODY = replace(SIM_QUADRUPED, masses={
    "body": SIM_QUADRUPED.masses["body"] - 4 * ABDUCTION_SERVO_WITH_BOARD,
    "hip": SIM_QUADRUPED.masses["hip"] - SERVO_WITH_MOUNT, "thigh": SIM_QUADRUPED.masses["thigh"] - SERVO_WITH_MOUNT,
    "shank": SIM_QUADRUPED.masses["shank"], "foot": SIM_QUADRUPED.masses["foot"],
    "abduction_servo": ABDUCTION_SERVO_WITH_BOARD, "corner_servos": 2 * SERVO_WITH_MOUNT})


def design_for(motor_layout: str) -> QuadrupedDesign:
    """SIM_QUADRUPED for "in_links" (hip-pitch and knee servos in their links), the servos-in-the-body one for "in_body"."""
    if motor_layout not in MOTOR_LAYOUTS:
        raise ValueError(f"motor_layout must be one of {MOTOR_LAYOUTS}, got {motor_layout!r}")
    return SIM_QUADRUPED if motor_layout == "in_links" else SIM_QUADRUPED_MOTORS_IN_BODY
