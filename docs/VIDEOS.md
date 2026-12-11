# Explainer posts and videos

Short posts and videos, one set per stage, each explaining what was done and what it does and does not show.
Work lives on the feature branch `posts/stage-0`, with one sub-branch per piece (`posts/stage-0-<piece>`) merged back into it.
Target length 4 minutes per video. GIFs are the working format (small, viewable inline in docs); the final cut is MP4 or MKV.

## Stage 0: learned inverse kinematics (pure geometry: no dynamics, torque, balance or grip)

**Post 1, one limb learns IK.** Start with the 2-link planar arm, then the 3-joint leg, then other limbs (more links, other
lengths, other joint orientations) to show the same recipe trains for each and how each performs.
**Post 2, the same network on a quadruped.** One network shared by four legs (mirrored right legs, per-leg lengths), replayed
at several training checkpoints on posture, trot and crawl, with the closed-form IK as the reference.

The argument both posts make: the training data is random joint angles pushed through forward kinematics, so every target is
reachable and no simulator is needed; the loss is foot position through forward kinematics, never error against angles.

### Pieces

| Piece | Branch | Status |
|---|---|---|
| Weights at log-spaced steps during training (`--checkpoint-directory`, `mojito/learning/checkpoints.py`) | `posts/stage-0-checkpointing` | done |
| Limb configurations: five arms (two, three and four links, unequal lengths, a turret with a yaw joint) and the three-joint leg, each trained with checkpoints (`scripts/learning/train_limb_configurations.py`, `robots/arm_*`) | `posts/stage-0-limb-configurations` | code done; trained in full on the GPU (torch, CUDA, 40 000 steps each), results in `results/learning/limbs/limb_configurations.json` |
| Checkpoint ladder: first checkpoint reaching each median-error level (`scripts/learning/checkpoint_ladder.py`) | `posts/stage-0-checkpoint-ladder` | done |
| Training video: loss curve growing next to the limb tracking a target (`scripts/learning/make_training_video.py`) | `posts/stage-0-training-video` | GIFs of the four planar arms done (`results/learning/limbs/training_video_<name>.gif`, 36 s each); planar arms only here (the turret and the leg are in `scripts/learning/make_three_dimensional_view.py`); MP4 export works (tested on `arm_two_link`, not kept) |
| Error-map evolution per checkpoint (`scripts/learning/make_error_map_video.py`) | `posts/stage-0-error-maps` | GIFs (18 s) and ladder figures for the four planar arms: `results/learning/limbs/error_map_<name>.gif`, `error_map_ladder_<name>.png`; turret and leg: see the 3D view row |
| 3D view for the turret and the leg: limb tracking a target in 3D, and error maps as two slices of the workspace (`scripts/learning/make_three_dimensional_view.py`) | `posts/stage-0-three-dimensional-view` | GIFs `results/learning/limbs/three_dimensional_{limb,error_map}_<name>.gif` (36 s) and ladder figures `three_dimensional_error_map_ladder_<name>.png` for `arm_turret` and `leg_three_joint` |
| Quadruped replay at each rung of the ladder (`scripts/body/make_quadruped_replay.py`) | `posts/stage-0-quadruped-replay` | done: metrics for all seven checkpoints and posture, trot and crawl in `results/body/replay/quadruped_replay.json`; GIFs at the 30, 3 and 0.3 mm rungs and the last checkpoint |
| Narration scripts and captions (`scripts/learning/make_narration.py`) | `posts/stage-0-narration` | drafts: `results/learning/narration/post_{1_one_limb_learns,2_one_network_four_legs}.{md,srt}`, every number read from `results/`; read-aloud length is an estimate from word count (4:09 and 3:57), not a recording |
| Sample video per post: GIFs and cards stitched to the narration timing, captions burned in, no audio (`scripts/learning/make_post_video.py`, needs ffmpeg) | `posts/stage-0-narration` | done; `results/learning/narration/<post>_sample.mp4` is gitignored |
| Final cut with the recorded narration | | planned (the owner records the voice) |

### Checkpoints

`train.py --checkpoint-directory weights/checkpoints/<name> --checkpoints-per-decade 8` saves the weights at step 1, about 8 per
factor of ten, and the last step (`step_NNNNNN.npz`). The validation error is logged at every checkpoint
(`checkpoint` field of the training log), so a checkpoint's error is known without re-evaluating it. Most of the visible
change happens in the first few hundred steps, which is why the spacing is logarithmic. The checkpoint folder is gitignored
(about 0.3 MB per checkpoint); regenerate it with the command above. Each run is a full retraining.

### Checkpoint ladder

`scripts/learning/checkpoint_ladder.py` reads each limb's training log and picks, for each median tip-error level, the first saved
checkpoint at or below it (`results/learning/limbs/checkpoint_ladder.json`; the error is the one logged at the checkpoint, on 20 000
unseen poses and lengths, so nothing is re-evaluated). Training step of that checkpoint; `*` means a later checkpoint is above the level
again (the error is noisy, so the rung is "first reached", not "stayed reached"); `-` means never reached in 40 000 steps.

| Limb | 100 mm | 30 mm | 10 mm | 3 mm | 1 mm | 0.3 mm |
|---|---|---|---|---|---|---|
| `arm_two_link` | 3 | 98 | 231 | 1713* | 12722 | 40000 |
| `arm_three_link` | 3 | 98 | 173 | 726 | 7174* | 30039 |
| `arm_four_link` | 2 | 31 | 231 | 409* | 2282* | 30039 |
| `arm_unequal_links` | 3 | 98 | 231 | 2282 | 7174* | 22558 |
| `arm_turret` | 13 | 173 | 545* | 4046 | 30039 | - |
| `leg_three_joint` | 1 | 41 | 173 | 1713* | 12722* | 22558* |

Only the saved checkpoints (about 8 per factor of ten of steps) can be rungs, so a step here is the first *saved* one, not the exact
step the level was crossed. Pure geometry: nothing here says anything about physics.

### 3D view (turret and leg)

`scripts/learning/make_three_dimensional_view.py --limb arm_turret|leg_three_joint --view limb|error_map`. `limb` draws the limb in 3D
(slowly turning) following a closed tip path made from joint angles, one saved checkpoint at a time, next to the loss curve. `error_map`
shows two slices through the workspace, a side view (x-z plane, at the median y of the reachable tips) and a top view (x-y plane, at the
median z), coloured by tip error on the same logarithmic scale as the planar maps; `--format png` gives the ladder rungs side by side.
A slice is a thin slab of the workspace (`mojito.learning.error_map.reachable_slice`), not its projection and not the whole volume, so
the slice median differs from the logged median (sampled in joint space). The leg is the built-in leg in its own frame (x forward, y
lateral, z up), not mounted on a body. Pure geometry; placeholder dimensions.

What the slices show on the turret: in the side slice (y = 0) the error stays about three times larger in a narrow band around x = 0
than elsewhere even at the last checkpoint (median 1.58 mm for |x| < 12 mm against 0.51 mm elsewhere, one slice, one seed). The cause was not investigated.

### Quadruped replay

`scripts/body/make_quadruped_replay.py` drives all four legs of the placeholder quadruped with the leg network (`leg_three_joint`) at each rung
of its ladder and at the last checkpoint, through the posture, trot and crawl scripts of `make_body_demos.py`. Foot error is the distance from
the requested foot position to where the network's joint angles put the foot through forward kinematics. The drawn legs are those
angles, so an early network's misses are visible next to the orange targets. Numbers: `results/body/replay/quadruped_replay.json`.
The ladder's rungs are the *first* checkpoint at or below a level, and the logged median is on unseen poses, so the replay's median differs
from it. Pure geometry: nothing here says anything about balance, torque or grip, and the network is not compared with a trained
policy or physics.


### Limb configurations

| Name | Joints | Free lengths | What it shows |
|---|---|---|---|
| `arm_two_link` | 2, both about y | 150, 150 mm | the simplest case: planar arm, closed-form IK exists, one solution (elbow bends one way) |
| `arm_three_link` | 3, all about y | 100, 100, 100 mm | one more joint than the tip's two directions: redundant, many joint solutions per position |
| `arm_four_link` | 4, all about y | 75 mm x 4 | more redundancy |
| `arm_unequal_links` | 2, both about y | 200, 100 mm | same network recipe, different lengths |
| `arm_turret` | 3: yaw about z, then two about y | 150, 150 mm | a different joint orientation: the first axis is not the others' |
| `leg_three_joint` | 3: abduction about x, hip and knee about y | 40, 120, 120 mm | the quadruped's leg, which post 2 uses four times |

All arms hang down -z from the base and reach about 300 mm; every joint after the first bends one way only (stops short of
straight). All dimensions and limits are placeholders. Every configuration is trained with the same recipe (three hidden layers of
128, 40 000 steps, batch 2048, seed 0), so the comparison is of the limb, not the training.

A planar arm's tip stays in a plane, so a three- or four-link planar arm has more joints than the tip has directions: infinitely many
joint settings reach the same point. The loss (tip position through forward kinematics) accepts any of them, so the network learns
*a* solution and nothing makes neighbouring targets get neighbouring solutions (see "Least joint motion" below).

### Notes for the posts: ideas not built yet

**The knee restriction as part of the model.** Today it is in the model twice. (1) Every output goes through
`joint_mid + joint_half_range * tanh(z)` (`mojito/learning/base.py`), so a predicted angle can never leave its joint's limits, however
badly trained the network is; the knee's range excludes straight (-0.3 rad) and the wrong-way bend, which is what makes the
solution unique. (2) The training poses are sampled inside the limits, so the network never sees a target that needs a forbidden
pose. Neither is learned, and neither is a penalty: the limit is the shape of the output. What this does not cover:
- *The edge of the range is hard to hit.* tanh reaches the limit only as its input goes to infinity and its gradient vanishes there,
  so targets that need a joint at its limit (a fully folded or nearly straight leg) are the hardest. A different squash (a scaled
  sigmoid with a margin, or clipping with a straight-through gradient) trades this against a hard guarantee.
- *Limits that depend on other joints* (for example the knee's range shrinking as the hip swings, or a self-collision zone) do not
  fit a box. Options: a penalty on the violation added to the loss (soft: can be broken), predicting inside a box and then projecting
  onto the allowed set (hard: costs gradient quality), or training only on poses from the allowed set (as now, but nothing then
  enforces it on unseen targets).
- *A range that allows both bends* (elbow up and down) makes the IK two-valued; the net would average or flip between them. Either
  keep one bend only (as here), or give the network the branch as an input (or train one head per branch) so the choice is the
  caller's, not an accident of training.

**Least joint motion.** The network maps a target to joint angles with no memory of where the joints are, so two targets a
millimetre apart can in principle come out as very different poses, most obviously for the redundant arms. Ways to make it move
little:
- Give it the current joint angles as an extra input and add a penalty `lambda * |q_new - q_current|^2` to the foot-error loss,
  training on pairs (current pose, a target a short distance away). `lambda` trades foot accuracy against joint travel.
- Or predict the change instead (`q_new = q_current + delta`, with the squash applied to the result so the limits still hold).
- The classical analogue is the Jacobian pseudo-inverse, `delta_q = J^+ delta_x`, which is exactly the smallest joint change for a
  small tip move; it makes a good reference for the learned version, as closed-form IK does for the present network.
- A smoothness penalty across neighbouring targets (`|q(x + dx) - q(x)|`) would do the same without the current pose as an input.
- A video could show a tip tracing a path with the present network and with the penalised one on the three-link arm, with joint
  travel and the largest single-step jump as the numbers. `docs/PLAN.md` already plans the current-angle input and smooth-motion
  penalty for Stage 2, where redundancy matters.

None of this is built or measured here.

### Running the limb training

```bash
uv sync --extra sim --extra torch-gpu          # CUDA PyTorch (NVIDIA GPU)
uv run --extra sim --extra torch-gpu python scripts/learning/train_limb_configurations.py --backend torch --device cuda --jobs 6
```

Writes `weights/limbs/<name>.npz`, `results/learning/limbs/<name>_training_log.json` and `limb_configurations.json`, and (gitignored)
`weights/checkpoints/<name>/step_NNNNNN.npz`. On the CPU (`--backend numpy`, the default) one run takes about 20 to 25 minutes on a
single thread. The final line compares the retrained leg with `weights/ik_leg.npz`; that is expected to be False on the torch backend
(different arithmetic), and was not checked on the NumPy backend for the full run. A container restart kills background runs and
training cannot resume (the checkpoints hold weights, not optimiser state), so run it where it will not be interrupted.
