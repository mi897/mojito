"""Replay the quadruped at each rung of the leg's checkpoint ladder: the same leg network on all four legs, early and late in training.

    uv run --extra sim python scripts/body/make_quadruped_replay.py
    uv run --extra sim python scripts/body/make_quadruped_replay.py --gif-levels-mm 30 0.3 --demos trot_forward

Needs weights/checkpoints/leg_three_joint/ and results/learning/limbs/checkpoint_ladder.json (scripts/learning/checkpoint_ladder.py).
For every rung of the leg's ladder (and the last checkpoint) the network at that point of training drives all four legs of the
quadruped (right legs are the mirrored left leg, as in scripts/body/make_body_demos.py, whose posture, trot and crawl scripts, metrics and
3D animation this uses unchanged) through the same footstep targets. Everything drawn is the network's joint angles pushed through forward
kinematics, so an early network's mistakes show. Metrics for every rung and demo go to results/body/replay/quadruped_replay.json; GIFs
only for the rungs named by --gif-levels-mm, in results/body/replay/<demo>_step_<NNNNNN>.gif.

Pure geometry: no physics, so nothing about balance, torque or grip. Placeholder dimensions.
"""
import argparse
import importlib.util
import json

import mojito
from mojito.results import repo_path, results_path, write_result
from mojito.robot import body, gaits

DEMOS = ["posture_demo", "trot_forward", "crawl_forward"]


def load_body_demos():
    """scripts/body/make_body_demos.py as a module (scripts are not a package)."""
    specification = importlib.util.spec_from_file_location("make_body_demos", repo_path("scripts", "body", "make_body_demos.py"))
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def build_script(demos, name, robot):
    """The footstep script of one demo for ``robot`` (the same scripts as scripts/body/make_body_demos.py)."""
    if name == "posture_demo":
        return demos.posture_script(robot)
    if name == "trot_forward":
        return demos.gait_script(robot, gaits.TROT, (0.15, 0.0), 0.0, 2, 20, "Trot, straight ahead at 0.15 m/s")
    return demos.gait_script(robot, gaits.CRAWL, (0.04, 0.0), 0.0, 2, 20, "Crawl at 0.04 m/s, body leaning away from the lifted foot")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gif-levels-mm", type=float, nargs="*", default=[30.0, 3.0, 0.3], help="ladder levels to draw as GIFs (others: metrics only); the last checkpoint is always drawn")
    ap.add_argument("--demos", nargs="*", default=DEMOS, choices=DEMOS)
    args = ap.parse_args()
    demos = load_body_demos()

    with open(results_path("learning", "limbs", "checkpoint_ladder.json")) as handle:
        ladder = json.load(handle)["limbs"]["leg_three_joint"]
    with open(results_path("learning", "limbs", "leg_three_joint_training_log.json")) as handle:
        log = json.load(handle)["log"]
    final = next(row for row in reversed(log) if "checkpoint" in row)
    rungs = [dict(level_mm=rung["level_mm"], step=rung["step"], checkpoint=rung["checkpoint"], logged_median_mm=rung["median_mm"])
             for rung in ladder["rungs"] if rung["step"] is not None]
    rungs.append(dict(level_mm=None, step=final["step"], checkpoint=final["checkpoint"], logged_median_mm=final["median_mm"]))

    results = []
    for rung in rungs:
        robot = body.Robot(mojito.load_model(repo_path("weights", "checkpoints", "leg_three_joint", rung["checkpoint"]), backend="numpy"))
        reference = body.Robot(body.AnalyticSolver(), robot.lengths)
        entry = dict(rung, demos={})
        draw = rung["level_mm"] is None or rung["level_mm"] in args.gif_levels_mm  # the last checkpoint is always drawn
        for name in args.demos:
            script = build_script(demos, name, robot)
            script["title"] = f"{script['title']} | leg network at step {rung['step']} (logged median {rung['logged_median_mm']:.2f} mm)"
            entry["demos"][name] = demos.measure(robot, reference, script)
            if draw:
                demos.animate(robot, script, results_path("body", "replay", f"{name}_step_{rung['step']:06d}.gif"))
            print(f"step {rung['step']:6d}  {name:14s} foot error median {entry['demos'][name]['foot_error_mm']['median']:.2f} mm  max {entry['demos'][name]['foot_error_mm']['max']:.2f} mm", flush=True)
        results.append(entry)

    write_result(results_path("body", "replay", "quadruped_replay.json"),
                 dict(note="The leg network at each checkpoint-ladder rung drives all four legs of the placeholder quadruped; pure geometry, no physics. "
                           "Foot error is the distance from the requested foot position to where the network's joint angles put the foot, through forward kinematics.",
                      rungs=results))


if __name__ == "__main__":
    main()
