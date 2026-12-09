"""Walk with the servos in the leg and in the body, and a cable to the knee (docs/TORQUE_STUDY_PLAN.md, parts B2 to B4).

Every variant of `mojito.sim.cable_drive` through the scripted trot and crawl, at servo torque scale 1.0 and 1.2 (kp, kd, latency unchanged).
Torque is split into swing (the foot carries at most 0.5 N this step) and stance (more), per joint kind, over the walking phase; under a
cable drive the knee column is the motor's torque (equal to the knee joint's at pulley ratio 1). Also a sweep of the string's stiffness.
Writes results/torque_study/leg_mass_walk.json. Needs mujoco.

    uv run --extra sim python scripts/torque_study/leg_mass_walk.py
"""
import dataclasses
from multiprocessing import Pool

import numpy as np

from mojito.results import defaults_of, results_path, write_result
from mojito.robot import gaits
from mojito.sim import cable_drive, gait_replay

SCALES = (1.0, 1.2)
CASES = [(gaits.TROT, v, 3) for v in (0.05, 0.10, 0.15, 0.20, 0.30)] + [(gaits.CRAWL, v, 2) for v in (0.02, 0.04)]
JOINTS = ("abduction", "hip_pitch", "knee")
CONTACT_FORCE = 0.5  # N, the same as gait_replay.run_gait's "planted"
STIFFNESS_SWEEP = (50.0, 100.0, 200.0, 400.0)


def split_torque(result):
    """Peak and root-mean-square torque (N·m) per joint kind, in swing and in stance, over the walking phase."""
    walking = result["time_s"] >= result["walk_start_s"]
    torque = result["torque_nm"][walking].reshape(-1, 4, 3)
    swing = (result["foot_load_n"][walking] <= CONTACT_FORCE)  # (T, 4)
    out = {}
    for phase, mask in (("swing", swing), ("stance", ~swing)):
        values = torque[mask]  # (n, 3): every leg-step in the phase
        out[phase] = {"leg_steps": int(mask.sum()),
                      "peak_nm": {j: float(values[:, i].max()) for i, j in enumerate(JOINTS)},
                      "rms_nm": {j: float(np.sqrt((values[:, i] ** 2).mean())) for i, j in enumerate(JOINTS)}}
    return out


def one(args):
    name, variant, gait, velocity, cycles, scale = args
    settings = gait_replay.settings_for(gait)
    servo = dataclasses.replace(settings["servo"], torque_scale=scale)
    result = gait_replay.run_gait(gait, (velocity, 0.0), 0.0, cycles=cycles, height=settings["height"], servo=servo, variant=variant)
    measured = result["measured_velocity_m_s"][0]
    finite = bool(np.isfinite(result["torque_nm"]).all() and np.isfinite(result["origin_m"]).all()) and result["max_tilt_deg"] < 90.0
    return {"variant": name, "numerically_stable_and_upright": finite, "gait": gait.name, "commanded_velocity_m_s": velocity, "torque_scale": scale,
            "stall_limit_nm": result["servo_limit_nm"], "walked": result["walked"], "total_mass_kg": result["total_mass_kg"],
            "peak_torque_nm": float(result["torque_nm"][result["time_s"] >= result["walk_start_s"]].max()),
            "peak_torque_fraction_of_limit": result["peak_torque_fraction_of_limit"],
            "fraction_of_walking_saturated": result["fraction_of_walking_saturated"],
            "measured_forward_velocity_m_s": measured, "speed_ratio": measured / velocity,
            "max_tilt_deg": result["max_tilt_deg"], "feet_down_min": result["feet_down_min"], **split_torque(result)}


def main():
    main_variants = {name: cable_drive.VARIANTS[name] for name in
                     ("default", "default_servo_at_knee", "knee_in_body", "both_in_body", "both_in_body_rigid_cable")}
    jobs = [(name, variant, gait, v, c, s) for name, variant in main_variants.items() for (gait, v, c) in CASES for s in SCALES]
    cable = cable_drive.VARIANTS["both_in_body_cable"]
    gait, velocity, cycles = CASES[2]  # trot at 0.15 m/s
    sweep_jobs = [("cable_rigid", cable_drive.VARIANTS["both_in_body_rigid_cable"], gait, velocity, cycles, 1.0)]
    sweep_jobs += [(f"cable_stiffness_{k:g}", dataclasses.replace(cable, cable_stiffness=k, cable_damping=0.5 * (k / 100.0) ** 0.5), gait, velocity, cycles, 1.0)
                  for k in STIFFNESS_SWEEP]
    with Pool(4) as pool:
        runs = pool.map(one, jobs)
        sweep = pool.map(one, sweep_jobs)
    defaults = defaults_of(gait_replay.run_gait)
    out = {"what": "scripted trot (tuned settings) and crawl, one run per cell, for each leg variant of mojito/sim/cable_drive.py at servo torque scale 1.0 and 1.2. "
                   "Swing = the foot carries at most 0.5 N in that step. Torque in N·m over the walking phase; the knee column of the cable variant is the "
                   "motor's. The cable is ideal (no slack, no string or pulley mass or friction) with the stiffness and damping of cable_drive.py. Placeholder everything.",
           "variants": {name: {"body_servos_moved": list(v.body_servos), "knee_servo_at_knee": v.knee_servo_at_knee, "knee_cable": v.knee_cable,
                               "role_masses_kg": v.role_masses(defaults["design"])} for name, v in main_variants.items()},
           "cable": {"stiffness_n_m_per_rad": cable_drive.CABLE_STIFFNESS, "damping_n_m_s_per_rad": cable_drive.CABLE_DAMPING,
                     "pulley_ratio": cable.pulley_ratio, "knee_pulley_inertia_kg_m2": cable_drive.PULLEY_INERTIA, "integrator": "implicitfast", "headline_variant": "both_in_body_rigid_cable (an inextensible string, an equality constraint)"},
           "timestep_s": defaults["timestep"], "runs": runs,
           "cable_stiffness_sweep": {"gait": "trot", "commanded_velocity_m_s": velocity, "runs": sweep}}
    write_result(results_path("torque_study", "leg_mass_walk.json"), out, indent=2)
    print(f"{'variant':22s} {'gait':5s} {'v':>5s} {'x':>3s} {'peak':>6s} {'sat':>5s} {'speed':>6s} {'tilt':>5s}  swing peak (abd/hip/knee) | stance peak")
    for r in runs + sweep:
        sw, st = r["swing"]["peak_nm"], r["stance"]["peak_nm"]
        print(f"{r['variant']:22s} {r['gait']:5s} {r['commanded_velocity_m_s']:5.2f} {r['torque_scale']:3.1f} {r['peak_torque_fraction_of_limit']:6.3f} "
              f"{r['fraction_of_walking_saturated']:5.3f} {r['speed_ratio']:6.3f} {r['max_tilt_deg']:5.1f}  "
              f"{sw['abduction']:.2f}/{sw['hip_pitch']:.2f}/{sw['knee']:.2f} | {st['abduction']:.2f}/{st['hip_pitch']:.2f}/{st['knee']:.2f}  walked={r['walked']}")


if __name__ == "__main__":
    main()
