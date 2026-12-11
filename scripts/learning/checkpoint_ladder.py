"""Checkpoint ladder: for each limb, the first saved checkpoint whose median tip error reaches each level.

    uv run --extra sim python scripts/learning/checkpoint_ladder.py

Reads results/learning/limbs/<name>_training_log.json (the validation error is logged at every checkpoint, so nothing is
re-evaluated), writes results/learning/limbs/checkpoint_ladder.json. The weights themselves are in
weights/checkpoints/<name>/ (gitignored); the script checks that each rung's file exists there and says so in the result.

Pure geometry: tip error through forward kinematics on unseen poses, no physics.
"""
import argparse
import json
import os

from mojito.learning.checkpoints import checkpoint_ladder
from mojito.results import repo_path, results_path, write_result

LIMBS = ["arm_two_link", "arm_three_link", "arm_four_link", "arm_unequal_links", "arm_turret", "leg_three_joint"]
LEVELS_MM = [100.0, 30.0, 10.0, 3.0, 1.0, 0.3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels-mm", type=float, nargs="+", default=LEVELS_MM, help="median tip error levels, millimetres")
    args = ap.parse_args()

    limbs = {}
    for name in LIMBS:
        with open(results_path("learning", "limbs", f"{name}_training_log.json")) as handle:
            log = json.load(handle)["log"]
        rungs = checkpoint_ladder(log, args.levels_mm)
        for rung in rungs:
            rung["file_present"] = None if rung["checkpoint"] is None else os.path.exists(repo_path("weights", "checkpoints", name, rung["checkpoint"]))
        limbs[name] = dict(first_median_mm=log[0]["median_mm"], final_median_mm=log[-1]["median_mm"], final_step=log[-1]["step"], rungs=rungs)

    write_result(results_path("learning", "limbs", "checkpoint_ladder.json"),
                 dict(levels_mm=args.levels_mm,
                      note="First checkpoint whose median tip error (through forward kinematics, on unseen poses and lengths) is at or below each level; "
                           "pure geometry. exceeded_later: a later checkpoint is above the level again.",
                      limbs=limbs))
    print("step of the first checkpoint at or below each median level (* = a later checkpoint is above it again, - = never reached)")
    print(f"{'':20s}" + "".join(f"{level:>9g} mm" for level in args.levels_mm))
    for name, entry in limbs.items():
        cells = []
        for rung in entry["rungs"]:
            cells.append("-" if rung["step"] is None else f"{rung['step']}{'*' if rung['exceeded_later'] else ''}")
        print(f"{name:20s}" + "".join(f"{cell:>12s}" for cell in cells))


if __name__ == "__main__":
    main()
