# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow", "numpy"]
# ///
"""Questions about several short clips at once, the most common real use. See README.md.

uv run bench/several.py                                 draws the clips into bench/media, writes bench/several.json
uv run bench/run.py video_read@HEAD --cases bench/several.json
"""
import json, random, subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
SHAPES = {"circle": "ellipse", "square": "rectangle", "triangle": "polygon"}


def clip(path, rng, seconds, number, shape, when):
    """A shape crosses a plain room. A number shows on the wall for 1.5 s."""
    w, h, fps = 960, 540, 25
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-f", "lavfi", "-i", f"anoisesrc=a=0.01:d={seconds}", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", path], stdin=subprocess.PIPE)
    wall, floor, paint = (tuple(rng.randrange(a, b) for _ in range(3)) for a, b in ((150, 230), (70, 120), (20, 220)))
    for i in range(int(seconds * fps)):
        im = Image.new("RGB", (w, h), wall)
        d = ImageDraw.Draw(im)
        d.rectangle((0, 380, w, h), fill=floor)
        x = 80 + (w - 160) * i / (seconds * fps)
        if shape == "triangle":
            d.polygon([(x, 320), (x - 45, 410), (x + 45, 410)], fill=paint)
        else:
            getattr(d, SHAPES[shape])((x - 45, 320, x + 45, 410), fill=paint)
        if when <= i / fps < when + 1.5:
            d.text((w / 2, 150), str(number), font=ImageFont.load_default(64), fill="black", anchor="mm")
        p.stdin.write(im.tobytes())
    p.stdin.close()
    assert p.wait() == 0


def main():
    cases = []
    (HERE / "media").mkdir(exist_ok=True)
    for name, count in (("several_4", 4), ("several_8", 8), ("several_12", 12)):
        rng, files, gold = random.Random(name), [], {}
        for i in range(1, count + 1):
            seconds, number = rng.randrange(6, 19), rng.randrange(100, 999)
            files.append(f"{name}_{i}.mp4")
            gold[f"clip{i}"] = number
            clip(HERE / "media" / files[-1], rng, seconds, number, rng.choice(list(SHAPES)), rng.uniform(.5, seconds - 2))
        cases.append(dict(id=name, files=files, question=f"In each of these {count} clips a number shows on the wall for a moment. Which number is it in each? "
            'Return {"clip1":integer,"clip2":integer,...} with one entry for each clip.', gold=gold, tol={}))
    (HERE / "several.json").write_text(json.dumps(cases, indent=1) + "\n")


if __name__ == "__main__":
    main()
