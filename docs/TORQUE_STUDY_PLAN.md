# Torque headroom and leg inertia: plan and log

Branch `analysis/torque-headroom-and-leg-inertia`, from `main` at c063bde. **Nothing here is committed** (owner's instruction);
the files are in the working tree only. Everything is a placeholder model (dimensions, masses, servo figures, friction).

## Questions

1. **Torque headroom.** With motors 20% stronger (`ServoParams.torque_scale` 1.2, so 5 V stall 1.863 -> 2.236 N·m), does the walk
   still reach the torque limit?
2. **Did moving the motors to the body reduce the leg's weight in the simulation?** If the legs are light, swinging them should need
   little torque. Check what the simulator really has, then test the idea with the motors in the body and a cable drive to the joints.

## What I know before running anything (read from the code, main c063bde)

- Masses (`placeholders.SIM_QUADRUPED`, from `results/body/mass_budget.json`): body 0.6866, hip 0.0854, thigh 0.1003, shank 0.0223,
  foot 0.010 kg. The budget puts the **hip-pitch servo on the hip link and the knee servo on the thigh** (parts list, "where"), so
  the simulator's *default* leg still carries two servos (2 x 60 g). There is no committed run with the knee or hip servo moved to
  the body, so the "moved up to the body" result is not in `main`; I have to build it to test it.
- Each link is one capsule with its whole mass spread uniformly along it (`mjcf.py`), so the thigh's 60 g servo is modelled at
  the thigh's mid point, not at the knee where the real one would sit.
- Every joint has `armature` 0.001 kg·m² (`mjcf.JOINT_ARMATURE`) and damping 0.05. Armature is added to the joint's inertia
  wherever the motor is, so it can swamp the link inertia and make the motor's position irrelevant. To be measured, not assumed.

## Plan

### A. 20% more torque
- Script `scripts/torque_study/torque_headroom.py`: the scripted trot and crawl through `gait_replay.run_gait` at the cases of
  `scripts/gait/gait_replay.py` (several commanded speeds), `torque_scale` 1.0 and 1.2, everything else unchanged.
- Report per case: peak torque in N·m and as a share of the limit it ran against (the limit moves with the scale, so also the
  absolute peak), the share of the walk saturated, speed ratio, tilt, fell or not.
- Also report whether kp is held (it is: only the limit changes, so the saturation gap stall/kp grows by 20%).
- Not run: saved policies (GPU PPO); no CUDA or PyTorch in this container. Said so in the result.

### B. Leg weight and the motors in the body
1. **Audit what the simulator has** (`scripts/torque_study/leg_inertia_audit.py`): per leg, mass, centre of mass and moment of inertia about the hip-pitch
   axis and the knee axis, from the compiled MuJoCo model, for each variant below. Plus the model's armature next to it.
2. **Variants** (total robot mass equal in all):
   - `default`: as in `main` (hip 85 g, thigh 100 g, shank 22 g).
   - `knee_in_body`: the knee servo's 60 g moved from the thigh into the body.
   - `both_in_body`: knee and hip-pitch servos (120 g per leg) moved into the body. Leg left with the frame only.
   - `both_in_body_rigid_cable`: the same, with the knee driven through a closed cable loop (below) instead of directly. The string is an
     inextensible constraint (headline); a finite-stiffness string (50 to 400 N·m/rad) is a sensitivity check.
   - Knobs for sensitivity: `link_mass_scale` (leg masses times s, the difference to the body) and `armature_scale`.
3. **Cable drive** (`mojito/sim/cable_drive.py`, generic, no particular hardware): a virtual motor joint in the body, coaxial
   with the hip axis, with the servo's armature; a pulley of radius r_motor on it, a pulley r_knee on the knee, and an ideal
   inextensible closed loop between them along the thigh. Length conservation in the thigh frame gives
   `motor_angle = hip_pitch + N knee`, `N = r_knee / r_motor`; with N = 1 the motor holds the shank's absolute angle.
   Implemented as a MuJoCo fixed tendon with a high stiffness (the string's stiffness) and damping, which is the loop
   with elasticity, so it also shows string windup. The servo model drives the motor coordinate (PD on the motor angle, torque-speed
   line on the motor speed). Reaction: the motor torque also loads the hip joint (virtual work: tau_hip += tau_motor, tau_knee = N tau_motor).
   Hip-pitch servo in the body is treated as a concentric shaft (direct drive, no coupling to abduction). Both are
   idealisations: no slack, no pulley or string mass or friction, string routing around the abduction axis not modelled.
4. **Walk with each variant**: the same trot and crawl cases at torque scale 1.0 (and 1.2 for the headline ones). Report
   peak torque split into **swing** (foot unloaded) and **stance** (foot loaded) per joint kind, so "swinging needs less torque" is
   tested on the swing itself rather than inferred from the whole-run peak, plus speed ratio, tilt and saturation.
5. **Sanity checks / tests** (new maths gets an independent check): the cable's coupling against finite differences of the
   tendon length; the energy/virtual-work balance of the transmission (motor power = joint power with N); total mass unchanged
   across variants; with the stiffness raised the cable variant converges to the ideal coupling.

### Reporting rules
- Numbers from `results/torque_study/*.json` written through `write_result`; say what was measured and on what; round toward the
  unflattering side.
- State plainly what is not shown (one run per cell, placeholder model, ideal cable, no real servo).

## Log and results

Scripts in `scripts/torque_study/`, results in `results/torque_study/` (written through `write_result`), new code in
`mojito/sim/cable_drive.py` and three optional hooks (`variant`, `step_callback`) in `SimRobot` and `run_gait`, tests in
`tests/sim/test_cable_drive.py`. Full suite 396 tests OK (61 skipped: PyTorch and similar), ruff clean. With no variant the hooks change
nothing (a test compares torques and body path bit for bit; `default` also reproduces the committed 0.834 peak and 0.128 m/s at 0.15 m/s).
One run per cell, no spread: the model is deterministic, but nothing here is a repeat over masses or latencies. Placeholder everything.

### A. Motors with 20% more torque (`torque_headroom.json`)

`torque_scale` 1.2: stall 1.863 -> 2.236 N·m at 5 V. kp, kd, latency unchanged. Peak over the walking phase.

| case | peak, N·m | share of 1.863 limit | share of 2.236 limit | saturated share of walk, 1.0x -> 1.2x |
|---|---|---|---|---|
| trot 0.05 m/s | 1.25 | 0.67 | 0.56 | 0 -> 0 |
| trot 0.10 | 1.48 | 0.79 | 0.66 | 0 -> 0 |
| trot 0.15 | 1.55 | 0.83 | 0.70 | 0 -> 0 |
| trot 0.20 | 1.64 | 0.88 | 0.74 | 0 -> 0 |
| trot 0.30 | 1.86 -> 2.24 | 1.00 | **1.00** | 0.214 -> 0.056 |
| trot turn 0.6 rad/s | 1.60 | 0.86 | 0.71 | 0 -> 0 |
| crawl 0.02 to 0.08 m/s | 1.67 to 1.78 | 0.89 to 0.94 | 0.75 to 0.80 | 0.003 to 0.027 -> 0 to 0.013 |

- **Yes for the 0.30 m/s trot, no for everything else.** At 0.30 m/s the peak is again exactly the limit (2.24 N·m, the knee in stance), though the share of the
  walk with a saturated servo falls from 21% to 6%. Below 0.30 m/s the trot never reached even the old limit, so its peaks (1.25 to 1.64 N·m) are the same in both
  columns: the limit was not shaping those runs, and 20% more torque changes nothing there except the margin (0.56 to 0.74 of the new limit).
- The crawl peaks 1.67 to 1.78 N·m, 0.75 to 0.80 of the new limit; at 1.0x it was 0.89 to 0.94. The crawl's absolute peak rises slightly (1.74 -> 1.78) because it is no longer clipped.
- Speed, tilt and the walked flag are identical except for tiny crawl changes (speed ratio 0.723 -> 0.709 at 0.04 m/s, 0.530 -> 0.516 at 0.02: not an improvement).
- The 0.30 m/s trot is "not walked" at both strengths, and for a reason that is not torque: its commanded feet leave the joint limits (`targets_within_joint_limits` False).
- **Not shown:** saved PPO policies (no CUDA or PyTorch here; the policy's higher peak torques were not re-run); other masses; whether a real servo's stall figure is 1.863 N·m (retailer number).

### B. Did moving the motors to the body make the leg light? (`leg_inertia_audit.json`, `leg_mass_walk.json`, `ideal_swing_torque.json`, `swing_torque_sensitivity.json`)

**B0. The result you remembered is not in `main`.** The simulator's default quadruped keeps the budget's layout: the hip-pitch servo (60 g) on the hip link and the knee servo
(60 g) on the thigh. I found no run, script or doc in `main` with servos in the body, so I built the variants myself; if the earlier result came from somewhere else I have not seen it.

**B1. What the leg weighs** (front-left leg, trot stance height; whole robot 1.559 kg in every variant):

| variant | mass beyond hip axis | inertia about hip axis, links only | about knee axis, links only | about hip, with armature | about knee, with armature |
|---|---|---|---|---|---|
| default (servo spread along the thigh) | 133 g | 1.51e-3 kg·m² | 4.0e-4 | 2.51e-3 | 1.40e-3 |
| default, knee servo placed at the knee (assumed 20 mm above the axis) | 133 g | 2.05e-3 | 4.0e-4 | 3.05e-3 | 1.40e-3 |
| knee servo in the body | 73 g | 1.04e-3 | 4.0e-4 | 2.04e-3 | 1.40e-3 |
| both servos in the body (same as above: the hip servo is inboard of the hip axis) | 73 g | 1.04e-3 | 4.0e-4 | 2.04e-3 | 1.40e-3 |
| both in the body, rigid cable to the knee | 73 g | 1.04e-3 | 4.0e-4 | 2.04e-3 | 4.1e-4 at the knee, 1.41e-3 at the motor |

- So **yes, the leg did get lighter**: 133 g -> 73 g beyond the hip axis, inertia about the hip axis down 31% (links) or 49% against a thigh with its servo at the knee.
- **The inertia about the knee axis did not change at all**, in any variant: the thigh is above the knee, so moving the knee servo off the thigh cannot help the knee. Only the 32 g
  of shank and foot sit below it. This is geometry, not a modelling slip.
- The model puts a joint `armature` of 1.0e-3 kg·m² on every joint (a round number with no source in the docs). It is 71% of the knee's inertia and 40% of the hip's in the default, and it travels with the servo
  (it models the servo's reflected rotor), so moving the servo mass does not remove it.

**B2. What swing needs, against what the servos deliver** (trot, swing = foot unloaded; N·m; the ideal column is inverse dynamics of the commanded joint trajectory with the body held still, a perfect instant servo):

| variant, trot at 0.15 m/s | ideal swing RMS hip / knee | ideal peak hip / knee | measured swing RMS hip / knee | measured peak hip / knee | same, quantisation removed (RMS) |
|---|---|---|---|---|---|
| default | 0.062 / 0.043 | 0.36 / 0.20 | 0.257 / 0.242 | 1.05 / 0.90 | 0.185 / 0.112 |
| servo at knee | 0.080 / 0.043 | 0.45 / 0.20 | 0.252 / 0.246 | 1.03 / 0.93 | 0.187 / 0.120 |
| both in body | 0.052 / 0.043 | 0.27 / 0.20 | 0.263 / 0.237 | 1.00 / 0.87 | 0.181 / 0.100 |
| both in body, rigid cable | 0.079 / 0.057 | 0.42 / 0.57 | 0.294 / 0.298 | 1.21 / 0.71 | not run |

- **Your intuition holds for the ideal torque, and only at the hip**: swinging the leg takes 0.05 to 0.08 N·m RMS at the hip and 0.04 at the knee, peaks 0.2 to 0.45 N·m, against a stall of 1.863. With the servos in the body the ideal hip swing RMS falls
  from 0.080 to 0.052 (-35%) and its peak from 0.45 to 0.27; the knee does not change.
- **The servos do not deliver anything like that**: the measured swing torque is 4 to 6 times the ideal RMS (0.25 against 0.05 to 0.08 at the hip) and does not fall when the servos move (0.252 -> 0.263 hip, 0.246 -> 0.237 knee). The same holds at 0.10 and 0.20 m/s.
  Removing the 0.66 degree command quantisation takes off about a third to a half of that (hip 0.257 -> 0.185, knee 0.242 -> 0.112); latency, the PD stiffness and the touch-down and lift-off transients in the swing window are the rest, not separated.
- **Where the swing torque goes** (RMS of each term, default, trot 0.15, hip / knee): link inertia 0.146 / 0.065, servo armature 0.122 / 0.185, gravity and Coriolis 0.075 / 0.028, joint damping 0.071 / 0.041 (terms are not additive in RMS; they sum to the servo torque with a residual of 1e-15 N·m).
  At the knee the armature term is the largest: the leg's own weight is a minor part of what the servo supplies even in swing.
- **The torque limit is reached in stance, not swing**: stance peaks hip / knee 1.19 / 1.55 N·m against swing peaks 1.05 / 0.90 (default, 0.15 m/s), and the stance peak does not move when servos go into the body (1.14 / 1.54). Total weight is unchanged, so the load on the stance legs is too.
  Peak torque over the run (fraction of stall) is 0.834 default, 0.849 servo at knee, 0.825 both in body: no reduction.
- **Lightening the legs further** (leg masses x0.5, x0.25, x0.1, the difference to the body, trot 0.15): the ideal swing hip peak falls 0.36 -> 0.25 -> 0.19 -> 0.15, but the measured swing RMS *rises* (hip 0.257 -> 0.266 -> 0.300 -> 0.338)
  and the speed ratio falls (0.851 -> 0.801 -> 0.740 -> 0.671). A reading that fits (not proven): the lighter the legs, the less inertia the 20 ms-delayed PD loop has to damp it, so the servo chatters more.
- **The armature cannot be tested by turning it down**: at 0.3 times the armature or less (kp 50, kd 0.9 unchanged) the servo loop goes bang-bang at the torque limit in every run (swing RMS about 1.8 N·m), so those cells say nothing about leg weight. Retuning kp and kd with it was not done.

**B3. Motors in the body with a string to the knee** (ideal closed loop, pulley ratio 1: the motor holds the shank's absolute angle; the hip-pitch servo in the body is a direct shaft; no slack, no string or pulley mass or friction, abduction not coupled):

| trot | peak torque, share of stall | speed ratio | tilt | stance peak hip / knee | swing RMS hip / knee |
|---|---|---|---|---|---|
| default 0.10 / 0.15 / 0.20 m/s | 0.79 / 0.83 / 0.88 | 0.81 / 0.85 / 0.87 | 5.7 / 5.8 / 6.0 | 1.04 / 1.19 / 1.33 and 1.48 / 1.55 / 1.64 | 0.21 / 0.26 / 0.30 and 0.21 / 0.24 / 0.29 |
| both in body, direct | 0.81 / 0.83 / 0.91 | 0.82 / 0.85 / 0.87 | 5.5 / 5.6 / 5.8 | 0.99 / 1.14 / 1.29 and 1.51 / 1.54 / 1.69 | 0.21 / 0.26 / 0.32 and 0.20 / 0.24 / 0.27 |
| both in body, rigid cable | 0.87 / 0.89 / 0.97 | 0.73 / 0.77 / 0.80 | 5.0 / 5.1 / 5.3 | 1.26 / 1.52 / 1.80 and 1.62 / 1.66 / 1.66 | 0.24 / 0.29 / 0.35 and 0.25 / 0.30 / 0.37 |

- **A cable drive made it worse in torque and speed, as you saw**: peak 0.89 against 0.83 of stall at 0.15 m/s, speed ratio 0.77 against 0.85 (all three speeds), swing RMS 20 to 25% higher at the knee, and the hip servo's stance peak is up from 1.19 to 1.52 N·m at 0.15 m/s (1.33 -> 1.80 at 0.20). Tilt is lower (5.1 against 5.8 degrees).
- Why, as far as the model shows: the knee motor sits in the body but its rotor turns with the *absolute* shank angle, so every hip swing also spins the rotor (ideal knee swing RMS 0.043 -> 0.057, peak 0.20 -> 0.57 N·m), and the knee motor's reaction goes onto the hip servo (virtual work of the loop).
  The hip stance rise is measured but I did not separate its cause.
- The crawl went the other way: speed ratio 0.93 against 0.72 at 0.04 m/s (rigid cable against default), 0.86 against 0.53 at 0.02 m/s, tilt 7.2 to 7.4 against 3.3 to 4.1 degrees, peak 0.82 to 0.85 against 0.94. I did not trace why.
- Soft string at 0.15 m/s (stiffness 50 / 100 / rigid): peak 0.92 / 0.91 / 0.89, speed 0.76 / 0.78 / 0.77, so the soft and rigid strings agree within a few percent. At 200 N·m/rad the loop rings (43% of the walk saturated) and at 400 the simulation diverges, so the soft model is only usable at the low end; the rigid one halves its timestep with the same answer (peak 0.889 -> 0.886, speed 0.116 -> 0.115 m/s).
- **With 20% more torque and the servos in the body** (0.30 m/s trot, the only case that reached the limit): both in body, direct 1.99 N·m (0.89 of the new limit), knee only 2.11 (0.94), rigid cable 2.04 (0.91), against 2.24 (1.00) for the default. Saturation still occurs
  (3.4% to 4.2% of the walk, from the torque-speed line), and that run is still not a valid walk.

### What this does not show

- Placeholder everything: the 60 g servo, 1.0e-3 armature, 0.05 damping, kp 50 / kd 0.9, 20 ms latency, 0.66 degree steps, link masses and the servo position inside the links. The knee servo's 20 mm offset above the axis is my assumption.
- The cable is ideal. Real strings stretch, go slack, rub and have pulleys with mass; the string's route round the abduction axis and a hip-pitch servo in the body (here a direct shaft) are not modelled, and only pulley ratio 1 was run.
- One run per cell, 3 cycles (2 for the crawl), flat floor, open-loop scripted trot, not the learned policy.
- "Swing" is defined by foot load at most 0.5 N, so it includes the lift-off and touch-down transients; the ideal-torque comparison uses the commanded flight instead, and the two do not cover exactly the same steps.
- The ideal torque holds the body still and ignores contacts; it is a guide to what the leg needs, not a bound on what the whole robot needs.
- The 0.30 m/s trot is not a valid walk either way (feet leave the joint limits).
