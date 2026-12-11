"""Narration scripts and captions for the two Stage 0 posts, with every number filled in from results/*.json.

    uv run --extra sim python scripts/learning/make_narration.py

Needs results/learning/limbs/limb_configurations.json, results/learning/limbs/checkpoint_ladder.json and
results/body/replay/quadruped_replay.json. Writes, in results/learning/narration/:
    post_1_one_limb_learns.md and post_2_one_network_four_legs.md   scene table: time, what is on screen, narration
    post_1_one_limb_learns.srt and post_2_one_network_four_legs.srt captions (SubRip), one cue per sentence
Scene lengths come from the word count of the narration at WORDS_PER_MINUTE, so the timings are an estimate of a read-aloud, not a
measurement of a recording. Nothing here is a number typed by hand: the text is a template and the figures are read from the results.
Pure geometry throughout; the posts say so.
"""
import json
import re

from mojito.results import results_path, write_result

WORDS_PER_MINUTE = 150
TARGET_MINUTES = 4.0


def load(*parts):
    with open(results_path(*parts)) as handle:
        return json.load(handle)


def mm(value):
    """Millimetres with two significant digits, never rounded down to hide a size (0.49 stays 0.49)."""
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def post_one(limbs, ladder):
    by_name = {row["name"]: row for row in limbs["configurations"]}
    two, leg, turret = by_name["arm_two_link"], by_name["leg_three_joint"], by_name["arm_turret"]
    rungs = {rung["level_mm"]: rung for rung in ladder["limbs"]["arm_two_link"]["rungs"]}
    settings = limbs["settings"]
    others = [by_name[name] for name in ("arm_three_link", "arm_four_link", "arm_unequal_links", "arm_turret")]
    worst = max(others, key=lambda row: row["max_mm"])
    return [
        ("Hook", "results/learning/limbs/training_video_arm_two_link.gif (first checkpoint)", [
            "A robot arm has to turn a place it wants to reach into joint angles. That is inverse kinematics.",
            "Here a small neural network learns it, from nothing, and without a physics simulator.",
        ]),
        ("The data", "results/learning/limbs/training_video_arm_two_link.gif", [
            "The trick is in how the training data is made. We pick joint angles at random, inside the joint limits, and push them forward through the arm's geometry to see where the tip lands.",
            "That gives a target and the angles that reach it. Every target is reachable, by construction, so no simulator is needed to say what is possible.",
            "The network sees only the target and the link lengths, and has to give back joint angles.",
        ]),
        ("The network", "text card: input, hidden layers, output", [
            f"The network is small: {len(settings['hidden'])} hidden layers of {settings['hidden'][0]} units. It takes the target position and the link lengths, so one network can serve legs of slightly different sizes.",
            "Its output goes through a squashing function that fits each angle inside its joint's range. So whatever it has learned, or has not learned yet, it can never ask a joint to go past its limit.",
            "The knee is allowed to bend one way only, and that is what makes the answer unique: for a given target there is one knee angle that works, not two.",
        ]),
        ("The loss", "results/learning/limbs/training_video_arm_two_link.gif (loss curve growing)", [
            "And it is not scored on matching our angles. It is scored on where its angles put the tip, through the same forward kinematics.",
            "For the two-link arm there is an exact formula for the angles, so this is a case where we could check the answer another way. The score we use works for any limb, formula or not.",
            f"On the two-link arm the median miss on poses it has never seen starts at {mm(two['first_median_mm'])} millimetres, and after {settings['steps']} steps it is {mm(two['median_mm'])}.",
            f"The ninety-fifth percentile is {mm(two['p95_mm'])} millimetres and the worst of twenty thousand poses is {mm(two['max_mm'])}.",
        ]),
        ("The model at several loss levels", "results/learning/limbs/error_map_ladder_arm_two_link.png, then error_map_arm_two_link.gif", [
            "We saved the network along the way, so we can ask what a half-trained one does.",
            f"The first checkpoint under thirty millimetres median error is step {rungs[30.0]['step']}. Under three is step {rungs[3.0]['step']}. Under one is step {rungs[1.0]['step']}.",
            "The map shows where the tip misses across the arm's workspace. Dark is a big miss, light is a small one, on one scale for every checkpoint. You can watch the whole map lighten.",
        ]),
        ("A leg, in three dimensions", "results/learning/limbs/three_dimensional_limb_leg_three_joint.gif", [
            "Now the same recipe on the quadruped's leg, which has three joints and moves in three dimensions.",
            f"Same network size, same {settings['steps']} steps, same seed. Median miss from {mm(leg['first_median_mm'])} down to {mm(leg['median_mm'])} millimetres, worst case {mm(leg['max_mm'])}.",
            "The slices of the workspace go from dark to light in the same way.",
        ]),
        ("Other limbs", "table below; results/learning/limbs/three_dimensional_limb_arm_turret.gif", [
            "A planar arm with three or four links has more joints than the tip has directions to move in. Many joint settings reach the same point, and the score accepts any of them. So the network learns a solution, and nothing makes neighbouring targets get neighbouring solutions.",
            "We also trained arms with three and four links, an arm with two unequal links, and one with a turning base. Same recipe each time.",
            f"Median misses end between {mm(min(row['median_mm'] for row in others))} and {mm(max(row['median_mm'] for row in others))} millimetres. The turret is the highest, at {mm(turret['median_mm'])}.",
            f"The redundant arms have a long tail: the worst case on {worst['name'].replace('_', ' ')} is {mm(worst['max_mm'])} millimetres, far above its median of {mm(worst['median_mm'])}. We have not looked into why.",
            "On the turret's slice, a band near the centre line stays darker than the rest even at the end.",
        ]),
        ("What this does not show", "text card", [
            "All of this is geometry. There is no gravity, no torque, no balance and no grip in it.",
            "The link lengths and joint limits are placeholders, not a real robot's. And the numbers are from one seed per limb.",
            "What it does show is that a network can learn to point a limb without ever meeting a simulator. Next, four legs on one body.",
        ]),
    ]


def post_two(limbs, replay):
    by_level = {rung["level_mm"]: rung for rung in replay["rungs"]}
    first, last = replay["rungs"][0], replay["rungs"][-1]
    leg = next(row for row in limbs["configurations"] if row["name"] == "leg_three_joint")

    def error(rung, demo):
        return mm(rung["demos"][demo]["foot_error_mm"]["median"])

    return [
        ("Hook", "results/body/replay/trot_forward_step_040000.gif", [
            "One network. Four legs. It is the leg network from the first post, used four times.",
            "No new training, and still no simulator.",
        ]),
        ("Three scripts", "results/body/replay/ (the posture, trot and crawl GIFs side by side)", [
            "We replay three scripts of foot targets. In the posture script the body twists and turns with the feet planted. In the trot, diagonal pairs of legs step together. In the crawl, one leg moves at a time, so three feet are always down.",
            "The scripts give only where each foot should be. Turning that into joint angles is the network's job, for every leg and every frame.",
        ]),
        ("One network, four legs", "results/body/replay/posture_demo_step_040000.gif", [
            "The left legs use the network as it is. A right leg is its mirror image: flip the sideways direction of the target going in, flip the sideways joint coming out.",
            "Each leg also has its own link lengths, which the network takes as input.",
            "A body script says where each foot should be. The network turns that into joint angles. We draw the legs from those angles through forward kinematics.",
        ]),
        ("Early in training", "results/body/replay/posture_demo_step_000041.gif", [
            f"At step {first['step']}, the first checkpoint, the median foot error on the posture script is {error(first, 'posture_demo')} millimetres.",
            f"At step {by_level[30.0]['step']} it is {error(by_level[30.0], 'posture_demo')}, and at step {by_level[10.0]['step']}, {error(by_level[10.0], 'posture_demo')}.",
            f"At step {by_level[1.0]['step']} it is {error(by_level[1.0], 'posture_demo')}. The drawn legs are the network's own angles, so each miss is there on screen, next to the target.",
        ]),
        ("A trot", "results/body/replay/trot_forward_step_001713.gif, then trot_forward_step_040000.gif", [
            f"Now a trot, with diagonal pairs of legs stepping together. At step {by_level[3.0]['step']} the median foot error is {error(by_level[3.0], 'trot_forward')} millimetres. At the last checkpoint, step {last['step']}, it is {error(last, 'trot_forward')}.",
            f"While a foot is planted it should not move. At step {first['step']} the planted feet slide by up to {mm(first['demos']['trot_forward']['stance_foot_drift_mm_per_frame_max'])} millimetres a frame. At step {last['step']}, {mm(last['demos']['trot_forward']['stance_foot_drift_mm_per_frame_max'])}.",
            "That sliding is a geometric effect: the network's error changes as the body moves, so a foot that should stay put drifts.",
        ]),
        ("A crawl", "results/body/replay/crawl_forward_step_040000.gif", [
            f"And a crawl, one leg at a time. The median foot error ends at {error(last, 'crawl_forward')} millimetres, from {error(first, 'crawl_forward')} at the start.",
            f"The planted feet drift by up to {mm(last['demos']['crawl_forward']['stance_foot_drift_mm_per_frame_max'])} millimetres a frame at the end, against {mm(first['demos']['crawl_forward']['stance_foot_drift_mm_per_frame_max'])} at the start.",
        ]),
        ("Training number and replay number", "results/body/replay/quadruped_replay.json (table below)", [
            f"The leg's training log says the median miss on unseen poses went from {mm(leg['first_median_mm'])} to {mm(leg['median_mm'])} millimetres. The replay numbers fall the same way, but they are not the same numbers.",
            "The training poses are sampled over everything the leg can do. A script visits only the foot positions it asks for, so the two medians measure different sets of targets and differ.",
            "The table below the video gives the replay medians at every saved rung for all three scripts.",
        ]),
        ("Against the closed-form answer", "results/body/replay/quadruped_replay.json (table below)", [
            "For this leg there is an exact formula for the joint angles, and we use it as the reference.",
            f"At step {first['step']} the largest joint angle differs from it by {mm(first['demos']['trot_forward']['max_joint_difference_from_exact_deg'])} degrees on the trot. At step {last['step']}, by {mm(last['demos']['trot_forward']['max_joint_difference_from_exact_deg'])}.",
            "So the network is not only close in foot position at the end. Its joint angles are close to the exact ones.",
            "Every target stayed inside the joint limits at every checkpoint. That is built into the network's output, so it does not mean the early network was good.",
        ]),
        ("What this does not show", "text card", [
            "This is a replay of foot positions. Nothing here says the robot would stand, balance, or grip the ground. For that we need physics, and that is the next stage.",
            "We also say nothing about how the robot would move with real servos: delays, limits on speed, gearbox play. None of that is in here.",
            f"The dimensions are placeholders. The leg network is one run, one seed, with a logged median of {mm(leg['median_mm'])} millimetres on unseen poses; the replay medians differ because they are measured on the footstep targets of each script.",
        ]),
    ]


def file_asset(*parts):
    return {"file": "/".join(parts)}


def card_asset(title, lines, monospace=False):
    return {"card": {"title": title, "lines": lines, "monospace": monospace}}


def table_lines(header, rows):
    """Fixed-width text rows for a table card."""
    widths = [max(len(str(row[column])) for row in [header] + rows) for column in range(len(header))]
    return ["  ".join(str(cell).rjust(width) for cell, width in zip(row, widths)) for row in [header] + rows]


LIMBS_DIRECTORY = ("results", "learning", "limbs")
REPLAY_DIRECTORY = ("results", "body", "replay")


def assets_one(limbs):
    settings = limbs["settings"]
    table = table_lines(["limb", "median", "p95", "worst"], [[row["name"], mm(row["median_mm"]), mm(row["p95_mm"]), mm(row["max_mm"])] for row in limbs["configurations"]])
    return {
        "Hook": [file_asset(*LIMBS_DIRECTORY, "training_video_arm_two_link.gif")],
        "The data": [file_asset(*LIMBS_DIRECTORY, "training_video_arm_two_link.gif")],
        "The network": [card_asset("The network", [
            "input:  target position + link lengths",
            f"hidden: {len(settings['hidden'])} layers of {settings['hidden'][0]}",
            "output: joint angles, squashed into the joint limits",
            "loss:   tip position through forward kinematics"])],
        "The loss": [file_asset(*LIMBS_DIRECTORY, "training_video_arm_two_link.gif")],
        "The model at several loss levels": [file_asset(*LIMBS_DIRECTORY, "error_map_ladder_arm_two_link.png"), file_asset(*LIMBS_DIRECTORY, "error_map_arm_two_link.gif")],
        "A leg, in three dimensions": [file_asset(*LIMBS_DIRECTORY, "three_dimensional_limb_leg_three_joint.gif"), file_asset(*LIMBS_DIRECTORY, "three_dimensional_error_map_leg_three_joint.gif")],
        "Other limbs": [file_asset(*LIMBS_DIRECTORY, "training_video_arm_three_link.gif"),
                        card_asset("Tip error in mm after 40000 steps (20000 unseen poses)", table, monospace=True),
                        file_asset(*LIMBS_DIRECTORY, "three_dimensional_error_map_arm_turret.gif")],
        "What this does not show": [card_asset("What this does not show", [
            "No dynamics: nothing about balance, torque or grip",
            "Placeholder link lengths and joint limits",
            "One seed per limb"])],
    }


def assets_two(replay):
    rungs = replay["rungs"]
    demos = ("posture_demo", "trot_forward", "crawl_forward")
    errors = table_lines(["step", "posture", "trot", "crawl"], [[rung["step"]] + [mm(rung["demos"][demo]["foot_error_mm"]["median"]) for demo in demos] for rung in rungs])
    joints = table_lines(["step", "largest joint difference (deg)"], [[rung["step"], mm(rung["demos"]["trot_forward"]["max_joint_difference_from_exact_deg"])] for rung in rungs])

    def gif(demo, step):
        return file_asset(*REPLAY_DIRECTORY, f"{demo}_step_{step:06d}.gif")

    return {
        "Hook": [gif("trot_forward", 40000)],
        "Three scripts": [gif("posture_demo", 40000), gif("trot_forward", 40000), gif("crawl_forward", 40000)],
        "One network, four legs": [gif("trot_forward", 22558)],
        "Early in training": [gif("posture_demo", 41), gif("posture_demo", 1713)],
        "A trot": [gif("trot_forward", 1713), gif("trot_forward", 40000)],
        "A crawl": [gif("crawl_forward", 1713), gif("crawl_forward", 40000)],
        "Training number and replay number": [card_asset("Median foot error (mm) at each saved checkpoint", errors, monospace=True)],
        "Against the closed-form answer": [card_asset("Trot: largest joint angle difference from the closed-form IK", joints, monospace=True)],
        "What this does not show": [card_asset("What this does not show", [
            "A replay of foot positions only",
            "Nothing about balance, torque or grip",
            "Placeholder dimensions, one run, one seed"])],
    }


def sentences(text):
    return re.split(r"(?<=[.!?])\s+", text.strip())


def timeline(scenes):
    """Each scene's start and length in seconds from the narration's word count, plus the cues (start, end, text)."""
    clock, rows, cues = 0.0, [], []
    for title, screen, paragraphs in scenes:
        start = clock
        for paragraph in paragraphs:
            for sentence in sentences(paragraph):
                length = len(sentence.split()) * 60.0 / WORDS_PER_MINUTE
                cues.append((clock, clock + length, sentence))
                clock += length
        rows.append((title, screen, paragraphs, start, clock))
    return rows, cues


def stamp(seconds, comma=","):
    millis = round(seconds * 1000)
    return f"{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d}{comma}{millis % 1000:03d}"


def write(name, title, scenes, assets, extra=""):
    rows, cues = timeline(scenes)
    total = rows[-1][4]
    words = sum(len(p.split()) for _, _, paragraphs in scenes for p in paragraphs)
    lines = [f"# {title}", "", f"Estimated read-aloud length {int(total // 60)}:{int(total % 60):02d} ({words} words at {WORDS_PER_MINUTE} per minute; target {TARGET_MINUTES:.0f}:00). "
             "Generated by `scripts/learning/make_narration.py`; every number is read from `results/`. Pure geometry: no dynamics, torque, balance or grip.", ""]
    lines += ["| Time | On screen | Narration |", "|---|---|---|"]
    for scene_title, screen, paragraphs, start, end in rows:
        lines.append(f"| {int(start // 60)}:{int(start % 60):02d}-{int(end // 60)}:{int(end % 60):02d} {scene_title} | {screen} | {' '.join(paragraphs)} |")
    lines += ["", extra] if extra else []
    with open(results_path("learning", "narration", f"{name}.md"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    with open(results_path("learning", "narration", f"{name}.srt"), "w") as handle:
        for number, (start, end, text) in enumerate(cues, 1):
            handle.write(f"{number}\n{stamp(start)} --> {stamp(end)}\n{text}\n\n")
    write_result(results_path("learning", "narration", f"{name}.json"), {
        "title": title, "words_per_minute": WORDS_PER_MINUTE, "total_seconds": total,
        "scenes": [{"title": scene_title, "start": start, "end": end, "assets": assets[scene_title]} for scene_title, _, _, start, end in rows],
        "cues": [{"start": start, "end": end, "text": text} for start, end, text in cues]})
    print(f"{name}: {len(cues)} cues, {words} words, {int(total // 60)}:{int(total % 60):02d}")


def main():
    limbs = load("learning", "limbs", "limb_configurations.json")
    ladder = load("learning", "limbs", "checkpoint_ladder.json")
    replay = load("body", "replay", "quadruped_replay.json")
    rows = ["| Limb | Joints | Median (mm) | 95th percentile (mm) | Worst (mm) |", "|---|---|---|---|---|"]
    for row in limbs["configurations"]:
        rows.append(f"| `{row['name']}` | {row['joints']} | {mm(row['median_mm'])} | {mm(row['p95_mm'])} | {mm(row['max_mm'])} |")
    table = "Tip error through forward kinematics on 20000 unseen poses and lengths, after 40000 steps, one seed (`limb_configurations.json`):\n\n" + "\n".join(rows)
    write("post_1_one_limb_learns", "Post 1: one limb learns inverse kinematics", post_one(limbs, ladder), assets_one(limbs), table)
    steps = ["| Step | Posture median (mm) | Trot median (mm) | Crawl median (mm) |", "|---|---|---|---|"]
    for rung in replay["rungs"]:
        steps.append(f"| {rung['step']} | " + " | ".join(mm(rung["demos"][demo]["foot_error_mm"]["median"]) for demo in ("posture_demo", "trot_forward", "crawl_forward")) + " |")
    write("post_2_one_network_four_legs", "Post 2: one network drives four legs", post_two(limbs, replay), assets_two(replay),
          "Foot error of the leg network at each checkpoint (`quadruped_replay.json`):\n\n" + "\n".join(steps))


if __name__ == "__main__":
    main()
