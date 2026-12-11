"""Sample video of a Stage 0 post: the scene GIFs and cards stitched to the narration timing, with the captions burned in.

    uv run --extra sim python scripts/learning/make_post_video.py --post post_1_one_limb_learns
    uv run --extra sim python scripts/learning/make_post_video.py --post post_2_one_network_four_legs

Reads results/learning/narration/<post>.json (scripts/learning/make_narration.py). No audio: it is the picture and captions to narrate
over. Each scene lasts as long as its narration takes to read at the pace in that file (words per minute); when a scene has several
pictures they share its time equally, and a GIF shorter than its slot loops. Cards (text and tables) are drawn here with Pillow from the
lines the narration script wrote, so every number still comes from results/*.json. Needs ffmpeg with libx264 and libass.
Writes results/learning/narration/<post>_sample.mp4 (1280x720, 24 frames per second). Pure geometry: the video says what the posts say.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from mojito.palette import INK, LABEL_INK, MUTED, SURFACE, TITLE_INK
from mojito.results import repo_path, results_path

WIDTH, HEIGHT, PICTURE_HEIGHT = 1280, 720, 600  # the captions and the scene label sit in the band below the picture
FRAMES_PER_SECOND = 24
FONT_DIRECTORY = Path("/usr/share/fonts/truetype/dejavu")


def draw_card(card, path):
    """A text or table card as a PNG the size of the picture area."""
    image = Image.new("RGB", (WIDTH, PICTURE_HEIGHT), SURFACE)
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype(str(FONT_DIRECTORY / "DejaVuSans-Bold.ttf"), 34)
    body_font = ImageFont.truetype(str(FONT_DIRECTORY / ("DejaVuSansMono.ttf" if card["monospace"] else "DejaVuSans.ttf")), 26 if card["monospace"] else 32)
    draw.text((70, 60), card["title"], font=title_font, fill=TITLE_INK)
    y = 150
    for line in card["lines"]:
        draw.text((90, y), line, font=body_font, fill=INK)
        y += 46 if card["monospace"] else 64
    image.save(path)


def run(command):
    subprocess.run(command, check=True, capture_output=True, text=True)


def segment(source, still, start_frame, end_frame, label, work, number):
    """Encode one picture for the frames [start_frame, end_frame) with the scene label under it."""
    label_file = work / f"label_{number}.txt"
    label_file.write_text(label)
    filters = (
        f"fps={FRAMES_PER_SECOND},scale={WIDTH}:{PICTURE_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:0:color={SURFACE.replace('#', '0x')},"
        f"drawtext=textfile={label_file}:expansion=none:fontfile={FONT_DIRECTORY / 'DejaVuSans.ttf'}:fontsize=18:fontcolor={MUTED}:x=24:y={PICTURE_HEIGHT + 6},format=yuv420p"
    )
    inputs = ["-loop", "1", "-framerate", str(FRAMES_PER_SECOND)] if still else ["-stream_loop", "-1"]
    output = work / f"segment_{number:03d}.mp4"
    run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-i", str(source), "-vf", filters, "-frames:v", str(end_frame - start_frame),
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-r", str(FRAMES_PER_SECOND), str(output)])
    return output


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--post", required=True, choices=["post_1_one_limb_learns", "post_2_one_network_four_legs"])
    args = ap.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg is needed")
    with open(results_path("learning", "narration", f"{args.post}.json")) as handle:
        narration = json.load(handle)

    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        segments, number = [], 0
        for scene in narration["scenes"]:
            first_frame, last_frame = round(scene["start"] * FRAMES_PER_SECOND), round(scene["end"] * FRAMES_PER_SECOND)
            count = len(scene["assets"])
            minutes, seconds = int(scene["start"] // 60), int(scene["start"] % 60)
            label = f"{minutes}:{seconds:02d}  {scene['title']}"
            for index, asset in enumerate(scene["assets"]):
                start = first_frame + (last_frame - first_frame) * index // count
                end = first_frame + (last_frame - first_frame) * (index + 1) // count
                if "card" in asset:
                    source = work / f"card_{number}.png"
                    draw_card(asset["card"], source)
                else:
                    source = Path(repo_path(asset["file"]))
                segments.append(segment(source, source.suffix == ".png", start, end, label, work, number))
                number += 1
        listing = work / "segments.txt"
        listing.write_text("".join(f"file '{path}'\n" for path in segments))
        joined = work / "joined.mp4"
        run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing), "-c", "copy", str(joined)])
        shutil.copy(results_path("learning", "narration", f"{args.post}.srt"), work / "captions.srt")
        style = f"FontName=DejaVu Sans,FontSize=9,PrimaryColour=&H{LABEL_INK[5:7]}{LABEL_INK[3:5]}{LABEL_INK[1:3]}&,Outline=0,Shadow=0,Alignment=2,MarginV=14"
        path = results_path("learning", "narration", f"{args.post}_sample.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", "joined.mp4", "-vf", f"subtitles=captions.srt:force_style='{style}'",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-movflags", "+faststart", path], check=True, cwd=work)
    print(path)


if __name__ == "__main__":
    main()
