"""Does the walk still reach the servo torque limit with motors 20% stronger? (docs/TORQUE_STUDY_PLAN.md, part A)

The scripted trot and crawl of `scripts/gait/gait_replay.py` through `gait_replay.run_gait` at servo torque scale 1.0 and 1.2
(`ServoParams.torque_scale`; kp, kd, latency and everything else unchanged). Placeholder dimensions, masses, servo figures, friction.
Writes results/torque_study/torque_headroom.json. Needs mujoco.

    uv run --extra sim python scripts/torque_study/torque_headroom.py
"""
import dataclasses
from multiprocessing import Pool

from mojito.results import defaults_of, results_path, write_result
from mojito.robot import gaits
from mojito.sim import gait_replay

SCALES = (1.0, 1.2)
# (gait, forward velocity m/s, yaw rate rad/s, cycles)
CASES = [(gaits.TROT, v, 0.0, 3) for v in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)] + [(gaits.TROT, 0.0, 0.6, 3)] + \
        [(gaits.CRAWL, v, 0.0, 2) for v in (0.0, 0.02, 0.04, 0.08)]


def one(args):
    gait, velocity, yaw_rate, cycles, scale = args
    settings = gait_replay.settings_for(gait)
    servo = dataclasses.replace(settings["servo"], torque_scale=scale)
    result = gait_replay.run_gait(gait, (velocity, 0.0), yaw_rate, cycles=cycles, height=settings["height"], servo=servo)
    walking = result["time_s"] >= result["walk_start_s"]
    torque = result["torque_nm"][walking]  # (T, 12) |N·m|, joint order FL..RR x (abduction, hip pitch, knee)
    per_joint_peak = torque.reshape(-1, 4, 3).max(axis=(0, 1))
    commanded = (velocity ** 2 + 0.0) ** 0.5
    measured = result["measured_velocity_m_s"][0]
    return {
        "gait": gait.name, "commanded_velocity_m_s": velocity, "commanded_yaw_rate_rad_s": yaw_rate, "torque_scale": scale,
        "stall_limit_nm": result["servo_limit_nm"], "walked": result["walked"],
        "peak_torque_nm": float(torque.max()),
        "peak_torque_fraction_of_limit": result["peak_torque_fraction_of_limit"],
        "fraction_of_walking_saturated": result["fraction_of_walking_saturated"],
        "peak_torque_nm_by_joint": {"abduction": float(per_joint_peak[0]), "hip_pitch": float(per_joint_peak[1]), "knee": float(per_joint_peak[2])},
        "measured_forward_velocity_m_s": measured,
        "speed_ratio": (measured / commanded) if commanded > 0 else None,
        "max_tilt_deg": result["max_tilt_deg"], "feet_down_min": result["feet_down_min"],
        "max_joint_gap_deg": result["max_joint_gap_deg"],
    }


def main():
    jobs = [(g, v, w, c, s) for (g, v, w, c) in CASES for s in SCALES]
    with Pool(4) as pool:
        runs = pool.map(one, jobs)
    defaults = defaults_of(gait_replay.run_gait)
    out = {"what": "scripted trot (tuned settings) and crawl through the servo model into the actuated MuJoCo model, at servo torque "
                   "scale 1.0 and 1.2 (stall torque x scale; kp, kd, latency unchanged). One run per cell. Peak torque is over the "
                   "walking phase; the fraction is of the limit that run used (1.0: 1.863 N·m at 5 V). Placeholder everything.",
           "design_masses_kg": dict(defaults["design"].masses), "timestep_s": defaults["timestep"], "runs": runs}
    write_result(results_path("torque_study", "torque_headroom.json"), out, indent=2)
    for r in runs:
        print(f"{r['gait']:5s} v={r['commanded_velocity_m_s']:.2f} w={r['commanded_yaw_rate_rad_s']:.1f} scale={r['torque_scale']}  "
              f"peak={r['peak_torque_nm']:.3f} N·m ({r['peak_torque_fraction_of_limit']:.3f} of limit) sat={r['fraction_of_walking_saturated']:.3f} "
              f"v={r['measured_forward_velocity_m_s']:.3f} tilt={r['max_tilt_deg']:.1f} walked={r['walked']}")


if __name__ == "__main__":
    main()
