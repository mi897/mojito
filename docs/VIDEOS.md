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
| Limb configurations (arm, leg, more links, other lengths and joint axes) as URDFs + checkpointed training runs | | planned |
| Checkpoint ladder: first checkpoint reaching each median-error level | | planned |
| Training video: loss curve growing next to the limb tracking a target | | planned |
| Error-map evolution per checkpoint | | planned |
| Quadruped replay at each rung of the ladder | | planned |
| Narration scripts, captions, MP4 export | | planned |

### Checkpoints

`train.py --checkpoint-directory weights/checkpoints/<name> --checkpoints-per-decade 8` saves the weights at step 1, about 8 per
factor of ten, and the last step (`step_NNNNNN.npz`). The validation error is logged at every checkpoint
(`checkpoint` field of the training log), so a checkpoint's error is known without re-evaluating it. Most of the visible
change happens in the first few hundred steps, which is why the spacing is logarithmic. The checkpoint folder is gitignored
(about 0.3 MB per checkpoint); regenerate it with the command above. Each run is a full retraining.
