[Back to the README](../README.md)

# Results

All numbers come from the JSON files in `results/`, produced by the scripts
above with the committed weights.

## Stage 0: one leg

Each link length was varied independently by ±10% in training. Tested on
200,000 foot targets and leg sizes the network never saw. The leg reaches
240 mm.

| Foot position error | Median | 95th pct | 99th pct | Worst |
|---|---|---|---|---|
| Network, told each leg's lengths | 0.17 mm | 0.84 mm | 1.57 mm | 7.4 mm |
| Network, assuming every leg is nominal | 9.0 mm | 15.7 mm | 18.8 mm | 38.3 mm |
| Closed-form IK on an ideal leg | exact | exact | exact | exact |

- **The length input is what makes one network cover many legs.** Without it
  the median error is about 50 times larger.
- **Joint angles** are within 0.04° of the exact solution at the median and
  0.53° at the 95th percentile.
- **The worst cases are at the edge of the workspace** (error map below). The
  7.4 mm worst case is real and is about 3% of the leg's reach.
- **Outside the trained range** accuracy falls off smoothly: with all links
  scaled by ±20% the median is 1.8 to 1.9 mm.
- **On an ideal leg the closed-form solution is better.** It is exact and
  about 40 times faster in a batch. The network earns its place only by being
  adaptable, which is the next result.

**Adapting to one specific leg.** `scripts/learning/calibrate.py` simulates a leg whose
true lengths (+6%, −5%, +8%) and servo zero points (2°, −3°, 4°) are unknown.
From 30 foot measurements with 1 mm of noise it estimates all six numbers and
hands the lengths to the same network. Nothing is retrained.

| | Median error | 95th pct |
|---|---|---|
| Before calibration | 16.1 mm | 18.6 mm |
| After calibration | 0.56 mm | 0.74 mm |

| | |
|---|---|
| ![Error distribution](../results/learning/error_distribution.png) | ![Error against leg size](../results/learning/error_vs_length.png) |
| ![Error across the workspace](../results/learning/error_map.png) | ![Training curve](../results/learning/training_curve.png) |

![Three leg sizes tracing the same step](../results/learning/step_demo.gif)

## The network for the simulator's leg

The simulator's leg (50 / 150 / 150 mm) is 1.25 times the Stage 0 leg and outside the ±10% range the first network saw, so
it has its own network, `weights/ik_leg_simulation.npz`: the same size and training settings around the new lengths, trained
on the GPU (PyTorch, RTX 5070, 40000 steps in 447 s; `just train-simulation-leg --backend torch --device cuda`,
`results/learning/training_log_simulation.json`). Measured on 100,000 reachable targets per row
(`scripts/learning/evaluate_simulation_leg.py`, `results/learning/simulation_leg_ik.json`):

| Foot position error | Median | 95th pct | 99th pct | Worst |
|---|---|---|---|---|
| Simulator's leg | 0.19 mm | 0.96 mm | 1.88 mm | 6.9 mm |
| Lengths varied ±10% | 0.21 mm | 1.04 mm | 1.96 mm | 8.4 mm |
| *First network on its own leg, × 1.25* | 0.20 mm | 0.97 mm | 1.89 mm | 6.7 mm |
| *First network, lengths varied, × 1.25* | 0.21 mm | 1.05 mm | 1.96 mm | 9.2 mm |

*Shows:* both rows are inside the Stage 0 bar scaled to the larger leg (median 1.25 mm, 95th percentile 2.5 mm), and up to the
99th percentile the new network is about as accurate, relative to leg size, as the first one (italic rows:
`results/learning/metrics.json`, 200,000 targets each, multiplied by 1.25 for comparison). *Does not show:*
the worst cases compared fairly (the worst of a sample depends on its size, which differs); the error along any gait's foot
path; anything about walking or hardware. Each network is one training run.

![Training curve and error distribution of the simulator-leg network](../results/learning/simulation_leg_ik.png)

## Stage 1: whole body

One shared network drives all four legs. In each animation the side panels
show the command, the network's output for the front-left leg, and the worst
foot error at that instant.

| Trot, straight | Trot, turning on the spot |
|---|---|
| ![Trot forward](../results/body/trot_forward.gif) | ![Trot turning](../results/body/trot_turn.gif) |

| Crawl, leaning away from the lifted foot |
|---|
| ![Crawl forward](../results/body/crawl_forward.gif) |

| Demo | Worst foot error | Median | Closest any joint gets to its limit | Feet down |
|---|---|---|---|---|
| Posture: roll ±18°, pitch ±14°, yaw ±22°, height ±30 mm | 0.22 mm | 0.11 mm | 15° | 4 |
| Trot forward, 0.15 m/s | 0.29 mm | 0.11 mm | 20° | 2 |
| Trot turning on the spot, 1.2 rad/s | 0.21 mm | 0.10 mm | 10.9° | 2 |
| Crawl forward, 0.04 m/s | 0.29 mm | 0.12 mm | 20° | 3 or 4 |

- Every requested foot position in all four demos is inside the joint limits.
  The network's angles differ from the exact solution by at most 0.14°.
- **Grounded feet do not slide.** The gait generator holds each stance foot
  fixed in the world for any mix of forward, sideways and turning speed. The
  tests check this to a nanometre using exact IK.
- **The crawl is statically stable on paper.** The body centre stays at least
  37 mm inside the triangle of grounded feet. This treats the body centre as
  the centre of mass, which is an assumption.

The trot demos have a 1.7 s period. They were first made at 0.5 s, a period set before any physics; the physics replays showed that was not optimal, a period sweep in MuJoCo gave 1.7 s (`docs/STAGE2.md`, "Longer trot periods"), and these demos were regenerated at 1.7 s. The geometry numbers changed with it: the worst forward-trot foot error went from 0.25 to 0.29 mm, the closest joint approach in the turn from 22° to 10.8°, and the body centre's distance from the line between grounded feet from 11 to 38 mm (the longer stance sweeps the feet through a larger angle). The swing height was later lowered from 30 mm to 22 mm (the physics sweeps in `docs/STAGE2.md`, "Pushing the best settings further"), and the demos were regenerated once more: the forward-trot joint margin went from 20.15° to 20.27°, the turn's from 10.79° to 10.89°, the median foot error from 0.1126 to 0.1129 mm; the worst error and the 38 mm figure did not change. The original 0.5 s, 30 mm trot is `gaits.TROT_STAGE1`.

Known weaknesses of these motions:

- The trot has two feet down, so it relies on dynamic balance that geometry
  cannot check. With two feet the body centre is never inside a support
  polygon: in the forward trot it ends up as much as 38 mm off the line
  between the grounded feet (`body_centre_inside_support_mm_min` in
  `results/body/body_metrics.json`).
- The crawl's lean is quick: the body shifts 50 mm in 0.2 s.
- The gaits take a constant velocity command. Changing speed mid-stride is
  not handled yet.

## How it works

**The leg network.** Inputs are the foot target (3 numbers) and the leg's
three link lengths. Outputs are three joint angles, squashed so they always
lie inside the joint limits. It has 3 hidden layers of 128 units, about 34,000
weights.

- **Training data.** Random joint angles are pushed through forward kinematics
  to get foot positions, so every target is reachable. Poses are resampled so
  foot positions cover the workspace more evenly.
- **Loss.** The predicted angles are pushed through forward kinematics and
  compared with the requested foot position. The network is never shown the
  angles that generated the target, so it cannot average two valid poses into
  an invalid one.
- **One answer per target.** The knee bends one way only and stops 0.3 rad
  short of straight.
- **One model for four legs.** A right leg is the mirror image of a left leg:
  flip the target's y on the way in and the abduction angle on the way out.
- **Gradients.** The NumPy backend uses a hand-derived Jacobian, checked
  against finite differences. The PyTorch backend uses autograd.

**The body.** `body.Robot` holds the four shoulder positions and each leg's
lengths. A body pose or gait produces foot targets in the body frame; each is
moved into its leg's shoulder frame and solved by the leg network.

**Gaits.** A foot in stance is held fixed on the ground, so in the body frame
it moves exactly opposite to the commanded body motion. A foot in swing lifts
and travels to where its next stance begins. Trot moves diagonal pairs
together. Crawl lifts one foot at a time and shifts the body away from it
while all four are down.

**Frames and units.** Metres and radians in code. Leg frame: origin at the
shoulder, x forward, y out to the side, z up. Body frame: origin at the centre
of the four shoulders, x forward, y left, z up. Legs are always ordered FL,
FR, RL, RR.
