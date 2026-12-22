"""The 36 test clips. Each function returns the question, the gold answer and how to draw and voice the clip.

Everything is drawn here or read from assets/. Seeds come from the clip name, so adding a clip never changes another.
A frame function maps (frame number, seconds) to a PIL image. Return the same object to repeat a frame cheaply.
"""
import json, math, random, subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ASSETS = Path(__file__).parent / "assets"
SAFE = "ACDEFHJKLMNPRTUVWXY34679"  # no look-alikes such as 0/O, 1/I, 8/B, 5/S, 2/Z
CLIPS = {}


def clip(seconds, fps, size=(1280, 720), rate=48000, **encode):
    def add(fn):
        CLIPS[fn.__name__] = dict(fn=fn, seconds=seconds, fps=fps, size=size, rate=rate, encode=encode)
        return fn
    return add


# ---------- drawing ----------
@lru_cache(None)
def font(px):
    return ImageFont.load_default(px)  # Aileron, bundled with Pillow: no system fonts


def write(d, xy, s, px, fill="white", anchor="mm"):
    d.text(xy, str(s), font=font(px), fill=fill, anchor=anchor)


def blank(size, color):
    im = Image.new("RGB", size, color)
    return im, ImageDraw.Draw(im)


def held(spans):
    """Look up the item of [(start, end, item)] active at t."""
    def at(t):
        return next((x for a, b, x in spans if a <= t < b), None)
    return at


def code(r, n=5):
    return "".join(r.choices(SAFE, k=n))


def spread(r, count, seconds, gap, start=0.0):
    """Random sorted times, at least gap apart."""
    slack = seconds - start - gap * count
    assert slack > 0
    return [start + gap * i + x * slack for i, x in enumerate(sorted(r.random() for _ in range(count)))]


# ---------- sound ----------
def noise(r, seconds, rate, level, smooth=8):
    g = np.random.default_rng(r.getrandbits(64))
    n = int(seconds * rate)
    x = np.repeat(g.standard_normal(n // smooth + 2).astype(np.float32), smooth)[:n]
    return x * level


def add(audio, t, sound, rate, gain=1.0):
    i = round(t * rate)
    part = audio[i:i + len(sound)]
    part += gain * sound[:len(part)]


def strike(rate, hz=900, decay=45, seconds=.12):
    t = np.arange(int(rate * seconds)) / rate
    return np.exp(-t * decay).astype(np.float32) * (np.sin(2 * np.pi * hz * t) + .5 * np.sin(2 * np.pi * hz * 2.71 * t)).astype(np.float32) * .6


def tone(rate, hzs, seconds, fade=.02):
    t = np.arange(int(rate * seconds)) / rate
    env = np.minimum(1, np.minimum(t, seconds - t) / fade)
    return (sum(np.sin(2 * np.pi * hz * t) for hz in hzs) / len(hzs) * env).astype(np.float32)


SPEECH = json.loads((ASSETS / "speech.json").read_text())


@lru_cache(None)
def speech_pcm(rate):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(ASSETS / "speech.opus"), "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"])
    return np.frombuffer(raw, "<f4")


def say(key, rate):
    start, seconds, _ = SPEECH[key]
    return speech_pcm(rate)[round(start * rate):round((start + seconds) * rate)]


def length(key):
    return SPEECH[key][1]


# ---------- 1. A brief clue with no sound in a long video ----------
TOPICS = ["Quarterly roadmap", "Hiring plan", "Support volume", "Release checklist", "Pricing review", "Data retention", "Onboarding flow",
    "Incident review", "Vendor list", "Mobile usage", "Search quality", "Storage costs", "Beta feedback", "Team changes", "Next steps"]
WORDS = "review the open items before launch keep owners up to date move old tickets into archive check weekly numbers share notes with everyone plan smaller steps first".split()


def slide(r, size, title, footer=None):
    w, h = size
    shade = r.randrange(225, 250)
    im, d = blank(size, (shade, shade, r.randrange(235, 255)))
    d.rectangle((0, 0, w, 90), fill=(r.randrange(20, 70), r.randrange(40, 90), r.randrange(90, 140)))
    write(d, (50, 45), title, 40, anchor="lm")
    for k in range(r.randrange(3, 6)):
        write(d, (80, 170 + 75 * k), "-  " + " ".join(r.sample(WORDS, 6)), 28, "#223", "lm")
    if footer:
        write(d, (50, h - 40), footer, 20, "#556", "lm")
    return im


@clip(24 * 60, 5, rate=24000)
def flash_toast(r, c):
    cuts = [0, *spread(r, 41, c["seconds"], 18, 20), c["seconds"]]
    at = held([(a, b, slide(r, c["size"], r.choice(TOPICS))) for a, b in zip(cuts, cuts[1:])])
    gold, other = code(r), code(r)
    t = 5 * 60 + r.random() * 14 * 60
    toasts = held([(t, t + 1.6, f"Build {gold} failed"), (t - 200, t - 195, "Standup in 5 minutes"),
        (t + 170, t + 175, f"Build {other} passed"), (t + 260, t + 264, "Mia shared a file")])

    def frame(i, s):
        im = at(s).copy()
        d = ImageDraw.Draw(im)
        x, y = 1165 + 8 * math.sin(s * 1.3), 590 + 5 * math.sin(s * 2.1)  # presenter
        d.ellipse((1070, 500, 1260, 690), fill="#8fa3b5")
        d.ellipse((x - 34, y - 50, x + 34, y + 18), fill="#d9a887")
        d.pieslice((x - 70, y + 22, x + 70, y + 160), 180, 360, fill="#37506b")
        if msg := toasts(s):
            d.rounded_rectangle((880, 110, 1260, 180), 10, fill="#2b2f36")
            write(d, (900, 145), msg, 24, anchor="lm")
        return im
    return dict(question='A pop-up in this screen recording briefly says that a build failed. What is that build\'s ID? Return {"build":"..."}.',
        gold={"build": gold}, cues={"start": t, "end": t + 1.6}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .004))


@clip(32 * 60, 5, rate=24000)
def flash_beacon(r, c):
    target, t = r.randrange(6), 8 * 60 + r.random() * 18 * 60
    lit = {k: [] for k in range(6)}
    for s in spread(r, 12, c["seconds"], 60, 30):
        if abs(s - t) > 12:
            lit[r.randrange(6)].append((s, s + r.uniform(3, 7), "#ffb000"))
    lit[target].append((t, t + 3, "#ff2015"))
    at = [held(lit[k]) for k in range(6)]
    base, d = blank(c["size"], "#59616a")
    boxes = [(60 + 410 * (k % 3), 70 + 320 * (k // 3)) for k in range(6)]
    for k, (x, y) in enumerate(boxes):
        d.rectangle((x, y, x + 330, y + 210), fill="#39424c", outline="#222", width=4)
        write(d, (x + 40, y + 180), k + 1, 36, "#dde", "mm")

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for k, (x, y) in enumerate(boxes):
            p = 40 + 35 * math.sin(s * (1.1 + .23 * k) + k)
            d.rectangle((x + 120, y + 30 + p, x + 230, y + 80 + p), fill="#9aa7b3")
            d.ellipse((x + 285, y + 12, x + 315, y + 42), fill=at[k](s) or "#1fa34a")
        q = (s * 60) % 160
        for k in range(-1, 9):
            d.rectangle((k * 160 + q, 325, k * 160 + q + 70, 365), fill="#a9824f")
        return im
    audio = noise(r, c["seconds"], c["rate"], .02, 24)
    for s in spread(r, 60, c["seconds"], 8):
        add(audio, s, strike(c["rate"], 300), c["rate"], .25)
    return dict(question="Six numbered machines each have a small status light that is normally green. Some turn amber now and then. "
        'One light turns red, once. Which machine is it, and at how many seconds into the video does it turn red (within 5 s)? Return {"machine":integer,"time_s":number}.',
        gold={"machine": target + 1, "time_s": round(t, 2)}, tol={"time_s": 5}, cues={"start": t, "end": t + 3}, frame=frame, audio=audio)


def landscape(r, size):
    w, h = size
    sky = tuple(r.randrange(90, 230) for _ in range(3))
    im, d = blank(size, sky)
    for k in range(3):
        y = h * (.5 + .15 * k)
        col = tuple(int(v * (.75 - .18 * k)) for v in sky)
        pts = [(x, y + 40 * math.sin(x / r.uniform(60, 160) + r.random() * 6)) for x in range(0, w + 40, 40)]
        d.polygon([(0, h), *pts, (w, h)], fill=col)
    return im


@clip(12 * 60, 10, (960, 540), rate=24000)
def flash_card(r, c):
    cuts = [0, *spread(r, 66, c["seconds"], 5, 4), c["seconds"]]
    j = r.randrange(20, 55)
    gold = r.randrange(1000, 9999)
    scenes = [(a, b, (landscape(r, c["size"]), r.uniform(20, 70), r.randrange(60, 300), tuple(r.randrange(256) for _ in range(3))))
        for a, b in zip(cuts, cuts[1:])]
    card, d = blank(c["size"], "#6d5a48")
    d.rectangle((250, 130, 710, 410), fill="#f4f1e6")
    write(d, (480, 270), gold, 130, "#1b2a66")
    d.ellipse((640, 360, 800, 560), fill="#d9a887")
    start = math.ceil(cuts[j] * 10) / 10
    at = held(scenes)

    def frame(i, s):
        if start - .01 <= s < start + .79:
            return card
        base, speed, y, col = at(s)
        im = base.copy()
        x = (s * speed) % 1100 - 70
        ImageDraw.Draw(im).ellipse((x, y, x + 60, y + 60), fill=col)
        return im
    return dict(question='In this montage, one shot lasts less than a second and shows a hand holding a card with a number on it. What is the number? Return {"number":integer}.',
        gold={"number": gold}, cues={"start": start, "end": start + .8}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .01, 30))


# ---------- 2. Tiny text at an unknown place and time ----------
NAMES_A = "Harbor Copper Willow Falcon Granite Juniper Meadow Orchid Summit Velvet Walnut Cedar Ember Lantern Marble Nickel Osprey Pebble Quill Raven".split()
NAMES_B = "Supply Foods Labs Freight Textiles Studio Dental Motors Paper Tools".split()


@clip(6 * 60, 5, (1920, 1080), rate=24000)
def tiny_sheet(r, c):
    vendors = [f"{a} {b}" for a in NAMES_A for b in NAMES_B if (a, b) != ("Falcon", "Freight")]
    vendors = r.sample(vendors, 150)
    rows = [(v, code(r, 7), f"{r.randrange(1, 28):02d} Mar", f"{r.randrange(100, 9999)}.{r.randrange(100):02d}") for v in vendors]
    k = r.randrange(70, 120)
    rows[k] = ("Falcon Freight", *rows[k][1:])
    page, d = blank((1920, 30 * len(rows)), "white")
    for i, row in enumerate(rows):
        y = 30 * i
        if i % 2:
            d.rectangle((0, y, 1920, y + 30), fill="#f3f5f8")
        for x, s in zip((60, 620, 1100, 1500), row):
            write(d, (x, y + 15), s, 15, "#333", "lm")
    top = 30 * len(rows) - 990
    stops = [0, *sorted(r.randrange(0, top // 30) * 30 for _ in range(14)), top]
    head, d = blank((1920, 90), "#1d6f42")
    write(d, (60, 30), "Accounts payable", 26, anchor="lm")
    for x, s in zip((60, 620, 1100, 1500), ("Vendor", "Invoice", "Due", "Amount")):
        write(d, (x, 72), s, 16, anchor="lm")

    def frame(i, s):
        p = s / c["seconds"] * (len(stops) - 1)
        a = min(int(p), len(stops) - 2)
        y = int(stops[a] + (stops[a + 1] - stops[a]) * min(1, max(0, (p - a - .8) * 5)))
        im = page.crop((0, y, 1920, y + 1080))
        im.paste(head, (0, 0))
        return im
    return dict(question='What is the invoice number on the row for the vendor "Falcon Freight"? Return {"invoice":"..."}.',
        gold={"invoice": rows[k][1]}, cues={"row": k}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .003))


@clip(9 * 60, 5, (1920, 1080), rate=24000)
def tiny_footer(r, c):
    pages = ["Overview", "Orders", "Customers", "Invoices", "Refunds", "Reports", "Webhooks", "Billing", "Team", "Security", "Audit log", "Profile"]
    r.shuffle(pages)
    cuts = [0, *spread(r, 11, c["seconds"] - 25, 25, 25), c["seconds"]]
    revs = {p: "".join(r.choices("34679acdefhkmnprtuvwxy", k=8)) for p in pages}
    spans = []
    for p, a, b in zip(pages, cuts, cuts[1:]):
        im, d = blank((1920, 1080), "#12161c")
        d.rectangle((0, 0, 260, 1080), fill="#1a2028")
        for k, q in enumerate(sorted(pages)):
            write(d, (40, 120 + 56 * k), q, 22, "#fff" if p == q else "#8b98a8", "lm")
        write(d, (320, 80), p, 44, anchor="lm")
        for k in range(12):
            x, y = 320 + 390 * (k % 4), 160 + 260 * (k // 4)
            d.rounded_rectangle((x, y, x + 360, y + 230), 12, fill="#1d2530")
            write(d, (x + 20, y + 30), " ".join(r.sample(WORDS, 2)), 20, "#9fb0c3", "lm")
            pts = [(x + 20 + 32 * j, y + 200 - r.randrange(10, 120)) for j in range(11)]
            d.line(pts, fill="#4da3ff", width=3)
        write(d, (320, 1050), f"rev {revs[p]}  /  region eu-{r.randrange(1, 9)}", 13, "#5d6875", "lm")
        spans.append((a, b, im))
    at = held(spans)

    def frame(i, s):
        im = at(s).copy()
        x, y = 1000 + 500 * math.sin(s / 3.1), 560 + 330 * math.sin(s / 4.7)
        ImageDraw.Draw(im).polygon([(x, y), (x, y + 24), (x + 16, y + 17)], fill="white")
        return im
    a, b = next((a, b) for p, a, b in zip(pages, cuts, cuts[1:]) if p == "Billing")
    return dict(question='A small footer on each admin page shows a revision ("rev"). What is the revision on the page titled "Billing"? Return {"rev":"..."}.',
        gold={"rev": revs["Billing"]}, cues={"start": a, "end": b}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .003))


@clip(10 * 60, 5, (2560, 1440), rate=24000)
def tiny_crate(r, c):
    colors = ["#8a5a33", "#6f7d8a", "#3e6d9c", "#5b7f4d"]
    times = spread(r, 62, c["seconds"] - 14, 4.5)
    j = r.randrange(20, 50)
    crates = [(t, "#e6c21f" if k == j else r.choice(colors), code(r, 8), r.randrange(330, 760), r.randrange(260, 420)) for k, t in enumerate(times)]
    base, d = blank(c["size"], "#aeb4b8")
    d.rectangle((0, 1100, 2560, 1240), fill="#3a3f45")
    for k in range(9):
        d.rectangle((k * 300, 0, k * 300 + 20, 1100), fill="#969da3")

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for t, col, serial, _, h in crates:
            x = -420 + (s - t) * 290
            if -420 <= x < 2560:
                d.rectangle((x, 1100 - h, x + 380, 1100), fill=col, outline="#222", width=4)
                d.rectangle((x + 210, 1100 - h + 24, x + 350, 1100 - h + 66), fill="#f2f2ee")
                write(d, (x + 280, 1100 - h + 45), serial, 19, "#222")
        return im
    return dict(question='Crates pass by on a conveyor, each with a small white label. What serial is printed on the only yellow crate? Return {"serial":"..."}.',
        gold={"serial": crates[j][2]}, cues={"start": times[j], "end": times[j] + 10}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .02, 24))


# ---------- 3. Colour ----------
def to_linear(v):
    v = np.asarray(v, float) / 255
    return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def lab(rgb):
    xyz = to_linear(rgb) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    f = np.where(xyz > .008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


def from_lab(L, a, b):
    f = np.array([(L + 16) / 116 + a / 500, (L + 16) / 116, (L + 16) / 116 - b / 200])
    xyz = np.where(f > .2069, f ** 3, (f - 16 / 116) / 7.787) * [.9505, 1, 1.089]
    v = xyz @ np.array([[3.2406, -.9689, .0557], [-1.5372, 1.8758, -.2040], [-.4986, .0415, 1.0570]])
    if v.min() < -.002 or v.max() > 1.002:
        return None
    v = v.clip(0, 1)
    return tuple(int(x) for x in np.round(255 * np.where(v <= .0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - .055)))


def swatches(r, hue, step):
    """The gold colour plus one change each in hue (both ways), chroma and lightness, all in gamut."""
    while True:
        L, C, h = r.uniform(45, 65), r.uniform(42, 60), math.radians(r.uniform(*hue))
        turn = 2 * math.asin(step / (2 * C))
        near = [(L, C, h), (L, C, h + turn), (L, C, h - turn), (L, C - step, h), (L - step, C, h)]
        out = [from_lab(a, b * math.cos(x), b * math.sin(x)) for a, b, x in near]
        if None not in out:
            return out


def car_clip(r, c, hue, step):
    options = swatches(r, hue, step)
    gold = options[0]
    r.shuffle(options)
    base, d = blank(c["size"], "#b9bdc0")
    d.rectangle((0, 470, 1280, 720), fill="#5c5f62")
    for k in range(7):
        d.rectangle((k * 200 + 20, 590, k * 200 + 130, 602), fill="#d8d8d2")
        d.rectangle((k * 190, 230 - 25 * (k % 3), k * 190 + 150, 470), fill=("#8c8f93", "#9d9689", "#7d868c")[k % 3])

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        x = -200 + 120 * s
        d.polygon([(x + 90, 430), (x + 150, 350), (x + 330, 350), (x + 410, 430)], fill=gold)
        d.polygon([(x + 120, 424), (x + 160, 364), (x + 232, 364), (x + 232, 424)], fill="#27303a")
        d.polygon([(x + 246, 424), (x + 246, 364), (x + 322, 364), (x + 380, 424)], fill="#27303a")
        d.rounded_rectangle((x, 425, x + 480, 530), 22, fill=gold)
        for w in (100, 370):
            d.ellipse((x + w - 45, 485, x + w + 45, 575), fill="#1a1a1a")
            d.ellipse((x + w - 20, 510, x + w + 20, 550), fill="#a0a0a0")
        return im
    listed = ", ".join(f"{'ABCDE'[k]} #{a:02X}{b:02X}{g:02X}" for k, (a, b, g) in enumerate(options))
    return dict(question=f'Which of these sRGB colours is closest to the paint on the car as a viewer would see it: {listed}? Return {{"option":"A|B|C|D|E"}}.',
        gold={"option": "ABCDE"[options.index(gold)]}, cues={"rgb": gold}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .01, 20))


@clip(12, 25)
def color_bt709(r, c):
    return car_clip(r, c, (120, 160), 15)


@clip(12, 25, hdr="pq")
def color_hdr10(r, c):
    return car_clip(r, c, (25, 50), 20)


@clip(12, 25, hdr="hlg")
def color_hlg(r, c):
    return car_clip(r, c, (290, 330), 20)


# ---------- 4. Rapid impacts and echoes ----------
@clip(14, 50)
def impact_hall(r, c):
    n, rate = 13, c["rate"]
    times, t = [], 1.2
    for _ in range(n):
        times.append(round(t, 3))
        t += r.choice([r.uniform(.13, .24), r.uniform(.3, .6), r.uniform(.8, 1.5)])
    assert t < 13.5
    audio = noise(r, c["seconds"], rate, .004)
    for s in times:
        g = r.uniform(.4, .85)
        for delay, gain in ((0, 1), (.095, .38), (.19, .15)):
            add(audio, s + delay, strike(rate, 880), rate, g * gain)
    k = r.randrange(5, 10)

    def frame(i, s):
        im, d = blank(c["size"], "#4a4038")
        d.rectangle((430, 520, 850, 600), fill="#70757a")
        d.rectangle((540, 600, 740, 720), fill="#50555a")
        near = min((x - s for x in times), key=abs)
        gap = min((x - s for x in times if x >= s - 1e-6), default=9)
        since = min((s - x for x in times if x <= s + 1e-6), default=9)
        lift = min(1, gap / .06, max(0, since / .06)) if abs(near) < .07 else 1
        a = math.radians(-42 * lift)
        x, y = 300, 500
        hx, hy = x + 340 * math.cos(a), y + 340 * math.sin(a)
        d.line((x, y, hx, hy), fill="#b08a55", width=20)
        d.rectangle((hx - 50, hy - 45, hx + 50, hy + 20), fill="#c7ccd1")
        return im
    return dict(question=f"A hammer strikes an anvil in an echoing hall. How many strikes are there, not counting echoes, and at what millisecond does strike number {k} land (within 30 ms)? "
        'Return {"count":integer,"ms":integer}.', gold={"count": n, "ms": round(times[k - 1] * 1000)}, tol={"ms": 30}, cues={"times": times}, frame=frame, audio=audio)


@clip(9, 60)
def impact_bounce(r, c):
    n, rate, e = 11, c["rate"], .83
    t, gap = 1.0 + r.random() * .4, 1.0
    times, gaps = [], []
    for _ in range(n):
        times.append(round(t, 4))
        gaps.append(gap)
        t += gap
        gap *= e
    audio = noise(r, c["seconds"], rate, .003)
    for k, s in enumerate(times):
        add(audio, s, strike(rate, 420, 60), rate, .8 * e ** k)
    catch = times[-1] + gaps[-1] / 2
    drop = times[0] - .5
    k = r.randrange(6, 9)

    def height(s):
        if s < drop:
            return 1.0
        if s < times[0]:
            return 1 - ((s - drop) / .5) ** 2
        s = min(s, catch)
        j = max(i for i, x in enumerate(times) if x <= s)
        p = (s - times[j]) / gaps[j]
        return gaps[j] ** 2 * 4 * p * (1 - p)
    top = height(catch)

    def frame(i, s):
        im, d = blank(c["size"], "#dfe5ea")
        d.rectangle((0, 640, 1280, 720), fill="#8d6e4f")
        y = 600 - 460 * height(s)
        d.ellipse((600, y - 40, 680, y + 40), fill="#e0662f", outline="#8a3a17", width=4)
        if s < drop or s >= catch:
            y0 = 140 if s < drop else 600 - 460 * top
            d.rounded_rectangle((676, y0 - 30, 800, y0 + 30), 20, fill="#d9a887")
        return im
    return dict(question=f"A ball is dropped and then caught. How many times does it hit the floor, and at what millisecond is bounce number {k} (within 30 ms)? "
        'Return {"count":integer,"ms":integer}.', gold={"count": n, "ms": round(times[k - 1] * 1000)}, tol={"ms": 30}, cues={"times": times}, frame=frame, audio=audio)


@clip(16, 60)
def impact_rally(r, c):
    rate = c["rate"]
    hits, bounces, t = [], [], 1.0
    while t < 13.6:
        hits.append(t)
        flight = r.uniform(.34, .7)
        bounces.append(t + flight * r.uniform(.55, .7))
        t += flight
    hits.append(t)  # the last return misses the table and drops to the floor
    audio = noise(r, c["seconds"], rate, .02, 6)
    for s in hits:
        add(audio, s, strike(rate, 1050, 70), rate, r.uniform(.5, .75))
    for s in bounces:
        add(audio, s, strike(rate, 1500, 90), rate, r.uniform(.4, .75))
    k = r.randrange(9, 14)
    left, right, paddle, table = 220, 1060, 330, 450

    def ball(s):
        if s < hits[0]:
            return left, paddle
        j = max(i for i, x in enumerate(hits) if x <= s)
        a, b = (left, right) if j % 2 == 0 else (right, left)
        if j == len(hits) - 1:
            p = s - hits[j]
            return a + (b - a) * min(p * 1.5, 1.4), paddle - 200 * p + 900 * p * p
        q = (s - hits[j]) / (hits[j + 1] - hits[j])
        m = (bounces[j] - hits[j]) / (hits[j + 1] - hits[j])
        if q < m:
            p = q / m
            return a + (b - a) * q, paddle + (table - paddle) * p - 130 * p * (1 - p)
        p = (q - m) / (1 - m)
        return a + (b - a) * q, table + (paddle - table) * p - 90 * p * (1 - p)

    def frame(i, s):
        im, d = blank(c["size"], "#23394d")
        d.rectangle((160, 462, 1120, 484), fill="#1f7a4d")
        d.rectangle((636, 420, 644, 462), fill="#e8e8e8")
        for side, x in enumerate((left, right)):
            mine = [h for j, h in enumerate(hits) if j % 2 == side]
            swing = max((1 - abs(s - h) / .12 for h in mine), default=0)
            dx = (-26 + 26 * max(0, swing)) * (1 if side == 0 else -1)
            d.rounded_rectangle((x + dx - 20 * (1 - side) - 2, paddle - 50, x + dx + 20 * side + 2, paddle + 50), 8, fill="#c8362e")
        x, y = ball(s)
        d.ellipse((x - 9, y - 9, x + 9, y + 9), fill="white")
        return im
    return dict(question="In this table tennis rally, how many times is the ball hit by a paddle (not counting bounces on the table), "
        f'and at what millisecond is paddle hit number {k} (within 30 ms)? Return {{"count":integer,"ms":integer}}.',
        gold={"count": len(hits), "ms": round(hits[k - 1] * 1000)}, tol={"ms": 30}, cues={"hits": hits, "bounces": bounces}, frame=frame, audio=audio)


# ---------- 5. Spoken facts tied to the screen ----------
PRODUCTS = ["Trail lantern", "Canvas tote", "Travel kettle", "Desk fan", "Picnic blanket", "Hand mixer", "Reading lamp", "Steel bottle",
    "Garden hose", "Wall clock", "Bike pump", "Spice rack", "Door mat", "Tool box"]


@clip(7 * 60, 5, rate=24000)
def say_price(r, c):
    order = [*r.sample(range(13), 13), 13]
    prices = r.sample([p for p in range(18, 90) if p != 47], 14)
    j, decoy = r.sample(range(4, 12), 2)
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .004)
    spans = []
    for k, p in enumerate(order):
        a = 30 * k
        add(audio, a + 1.5, say(f"price_{p}", rate), rate)
        if k in (j, decoy):
            add(audio, a + 14, say("price_fix" if k == j else "price_decoy", rate), rate)
        im, d = blank(c["size"], (r.randrange(200, 245), r.randrange(200, 245), r.randrange(200, 245)))
        d.rounded_rectangle((120, 150, 620, 570), 30, fill=tuple(r.randrange(40, 200) for _ in range(3)))
        d.ellipse((220, 230, 520, 490), fill=tuple(r.randrange(40, 200) for _ in range(3)))
        write(d, (720, 260), PRODUCTS[p], 52, "#222", "lm")
        write(d, (720, 370), f"${prices[k]}", 76, "#b3261e", "lm")
        write(d, (720, 470), f"Item {r.randrange(1000, 9999)}", 26, "#555", "lm")
        spans.append((a, a + 30, im))
    at = held(spans)
    return dict(question="For one product, the presenter says the price on screen is wrong and gives the right one. Which product is it, what price is shown on screen, and what is the right price? "
        'Return {"product":"...","shown":integer,"correct":integer}.',
        gold={"product": PRODUCTS[order[j]], "shown": prices[j], "correct": 47}, cues={"start": 30 * j + 14}, frame=lambda i, s: at(s), audio=audio)


@clip(8 * 60, 10, rate=24000)
def say_gauge(r, c):
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .012, 16)
    lines = ["gauge_0", "gauge_1", "mark", "gauge_2", "mark", "gauge_3", "gauge_4", "mark", "gauge_5", "mark", "gauge_6", "mark", "gauge_7"]
    times = [round(t * 2) / 2 for t in spread(r, len(lines), c["seconds"] - 12, 25, 3)]
    values = [r.randrange(200, 700)]
    while len(values) < c["seconds"] // 2.5 + 2:
        v = r.randrange(200, 700)
        if abs(v - values[-1]) > 25:
            values.append(v)
    marks = []
    for key, t in zip(lines, times):
        if key == "mark":
            t = math.floor(t / 2.5) * 2.5 + .5  # inside one 2.5 s reading, 0.5 s from either change
            marks.append(t)
            key = "gauge_mark"
        add(audio, t, say(key, rate), rate)
    assert length("gauge_mark") < 1.6

    @lru_cache(4)
    def draw(v):
        im, d = blank(c["size"], "#2c3138")
        d.ellipse((390, 110, 890, 610), fill="#eceff1", outline="#90a4ae", width=14)
        a = math.radians(135 + 270 * v / 800)
        d.line((640, 360, 640 + 200 * math.cos(a), 360 + 200 * math.sin(a)), fill="#c62828", width=8)
        d.rectangle((550, 440, 730, 520), fill="#111")
        write(d, (640, 480), f"{v}", 56, "#7CFC7C")
        write(d, (640, 670), "kPa", 30, "#b0bec5")
        return im
    return dict(question='The speaker calls out "mark this one" several times. What number does the gauge show the third time they say it? Return {"kpa":integer}.',
        gold={"kpa": values[int(marks[2] / 2.5)]}, cues={"marks": marks}, frame=lambda i, s: draw(values[int((s + 1e-6) / 2.5)]), audio=audio)


@clip(6 * 60, 10, (960, 540), rate=24000)
def say_deadline(r, c):
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .005)
    days = r.sample([d for d in range(1, 31) if d not in (19, 26)], 30 - 2)
    hold, lines = 15, range(9)
    slots = [2 * k + 1 + (r.random() < .5) for k in lines]
    spans = [(hold * k, hold * (k + 1), days[k]) for k in range(24)]
    for k, s in zip(lines, slots):
        add(audio, hold * s + r.uniform(1.5, 8), say(f"due_{k}", rate), rate)
    at = held(spans)

    def frame(i, s):
        im, d = blank(c["size"], "#cfd8dc")
        for x, col, hz in ((250, "#6d4c41", 2.3), (710, "#37474f", 2.9)):
            y = 330 + 4 * math.sin(s * hz)
            d.ellipse((x - 60, y - 70, x + 60, y + 60), fill="#d9a887")
            d.pieslice((x - 120, y + 60, x + 120, y + 330), 180, 360, fill=col)
        d.rectangle((400, 40, 560, 200), fill="white", outline="#333", width=3)
        d.rectangle((400, 40, 560, 80), fill="#c62828")
        write(d, (480, 60), "MAY", 24)
        write(d, (480, 142), at(s), 66, "#222")
        return im
    return dict(question="A man and a woman are on a call. On which day of the month does the man say the report is due, and which day does the wall calendar show while he says it? "
        'Return {"due":integer,"calendar":integer}.', gold={"due": 26, "calendar": days[slots[5]]}, cues={"start": hold * slots[5]}, frame=frame, audio=audio)


# ---------- 6. Counting repeated actions ----------
@clip(56, 30, (960, 540))
def count_hoop(r, c):
    shots, t = [], 1.0
    while t < 52.5:
        shots.append((t, r.random() < .6, r.choice(["short", "long", "rim"])))
        t += r.uniform(1.5, 2.6)

    def frame(i, s):
        im, d = blank(c["size"], "#b98d5a")
        d.rectangle((0, 0, 960, 380), fill="#5f7f99")
        d.rectangle((800, 120, 816, 250), fill="white")
        d.rectangle((812, 180, 824, 540), fill="#555")
        d.ellipse((125, 330, 165, 370), fill="#d9a887")
        d.rounded_rectangle((120, 372, 170, 470), 14, fill="#263a8a")
        for t, made, kind in shots:
            p = (s - t) / .9
            if not 0 <= p < 1.6:
                continue
            goal = 755 if made else {"short": 660, "long": 880, "rim": 712}[kind]
            if p <= 1:
                x, y = 160 + (goal - 160) * p, 340 - 130 * p - 720 * p * (1 - p)
            elif made:
                x, y = goal, 210 + 330 * (p - 1) * 1.6
            elif kind == "rim":
                x, y = goal - 260 * (p - 1), 210 - 120 * (p - 1) + 900 * (p - 1) ** 2
            else:
                x, y = goal + 90 * (p - 1), 210 + 600 * (p - 1)
            d.ellipse((x - 17, y - 17, x + 17, y + 17), fill="#e0662f", outline="#5d2a10", width=2)
        d.line((712, 210, 800, 210), fill="#d32f2f", width=7)
        for k in range(5):
            d.line((716 + 20 * k, 214, 728 + 14 * k, 270), fill="#eee", width=2)
        return im
    return dict(question='A player keeps shooting at a basketball hoop. How many shots go in, and how many are taken in total? Return {"made":integer,"taken":integer}.',
        gold={"made": sum(m for _, m, _ in shots), "taken": len(shots)}, cues={"shots": shots}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .015, 6))


@clip(50, 30, (720, 960))
def count_jacks(r, c):
    reps, t = [], 1.5
    while t < 46:
        full = r.random() < .8
        d = r.uniform(.85, 1.5)
        reps.append((t, t + d, full))
        t += d + (r.uniform(1.2, 2.5) if r.random() < .18 else .05)

    def frame(i, s):
        lift = 0
        for a, b, full in reps:
            if a <= s < b:
                lift = math.sin(math.pi * (s - a) / (b - a)) * (1 if full else .5)
        im, d = blank(c["size"], "#e8e0d2")
        d.rectangle((0, 780, 720, 960), fill="#a58a67")
        y = 300 - 26 * math.sin(math.pi * lift)
        d.ellipse((315, y - 45, 405, y + 45), fill="#d9a887")
        d.line((360, y + 45, 360, y + 270), fill="#2e7d32", width=46)
        a = math.radians(80 - 165 * lift)
        for m in (-1, 1):
            d.line((360, y + 75, 360 + m * 185 * math.cos(a), y + 75 + 185 * math.sin(a)), fill="#d9a887", width=22)
            g = 25 + 105 * lift
            d.line((360, y + 260, 360 + m * g, y + 480), fill="#263238", width=28)
        return im
    n = sum(f for *_, f in reps)
    return dict(question="Someone does jumping jacks. Some repetitions stop halfway, with the arms only reaching shoulder height. How many full repetitions are there, with the hands going all the way overhead? "
        'Return {"full":integer}.', gold={"full": n}, cues={"reps": reps}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .01, 12))


@clip(150, 15)
def count_sorter(r, c):
    moves, t = [], 2.0
    while t < 142:
        d = r.uniform(3.2, 5)
        moves.append((t, t + d, r.random() < .62, r.choice(["#8a5a33", "#3e6d9c", "#5b7f4d"])))
        t += d + r.uniform(.3, 2.2)

    def frame(i, s):
        im, d = blank(c["size"], "#d5dade")
        d.rectangle((0, 520, 470, 560), fill="#444")
        d.rectangle((760, 470, 960, 640), fill="#1565c0")
        d.rectangle((1030, 470, 1230, 640), fill="#c62828")
        x, y, box = 400, 300, None
        for a, b, blue, col in moves:
            if a - 1 <= s < a:
                box = (430 - 300 * (a - s), 480, col)
            if a <= s < b:
                p, goal = (s - a) / (b - a), 860 if blue else 1130
                if p < .15:
                    x, y, box = 430, 300 + 1000 * p, (430, 480, col)
                elif p < .3:
                    x, y = 430, 450 - 1000 * (p - .15)
                    box = (x, y + 30, col)
                elif p < .65:
                    x, y = 430 + (goal - 430) * (p - .3) / .35, 300
                    box = (x, y + 30, col)
                elif p < .8:
                    x, y = goal, 300
                    box = (x, 330 + 1300 * (p - .65), col)
                else:
                    x, y = goal + (400 - goal) * (p - .8) / .2, 300
        if box:
            bx, by, col = box
            d.rectangle((bx - 35, by - 30, bx + 35, by + 40), fill=col, outline="#222", width=3)
        d.rectangle((760, 500, 960, 640), fill="#1565c0")  # opaque bin fronts hide the pile
        d.rectangle((1030, 500, 1230, 640), fill="#c62828")
        d.line((640, 60, x, y - 40), fill="#f9a825", width=26)
        d.rectangle((x - 45, y - 45, x + 45, y - 5), fill="#555")
        return im
    return dict(question='A robot arm drops boxes into a blue bin or a red bin. How many boxes go into each? Return {"blue":integer,"red":integer}.',
        gold={"blue": sum(m[2] for m in moves), "red": sum(not m[2] for m in moves)}, cues={"moves": moves}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .02, 20))


# ---------- 7. Order of events ----------
def person(d, x, y, col, s, umbrella=None):
    d.ellipse((x - 14, y - 118, x + 14, y - 90), fill="#d9a887")
    d.rounded_rectangle((x - 18, y - 90, x + 18, y - 38), 8, fill=col)
    k = 16 * math.sin(s * 7)
    d.line((x, y - 40, x - k, y), fill="#222", width=9)
    d.line((x, y - 40, x + k, y), fill="#222", width=9)
    if umbrella:
        d.pieslice((x - 55, y - 175, x + 55, y - 85), 180, 360, fill=umbrella)


def street(size, r):
    im, d = blank(size, "#a9c4d6")
    for k in range(5):
        h = r.randrange(180, 300)
        d.rectangle((k * 260, 420 - h, k * 260 + 245, 420), fill=("#a1887f", "#90a4ae", "#bcaaa4")[k % 3])
        for w in range(6):
            d.rectangle((k * 260 + 25 + 75 * (w % 3), 450 - h + 80 * (w // 3), k * 260 + 65 + 75 * (w % 3), 500 - h + 80 * (w // 3)), fill="#dfe7ec")
    d.rectangle((0, 420, 1280, 520), fill="#9e9e9e")
    d.rectangle((0, 520, 1280, 720), fill="#55585c")
    return im


@clip(10 * 60, 5, rate=24000)
def order_porch(r, c):
    names = ["cat", "parcel", "lamp", "car", "gate"]
    order = r.sample(names, 5)
    times = spread(r, 5, c["seconds"] - 60, 60, 40)
    j = r.randrange(1, 4)
    times[j] = times[j - 1] + 1.6  # two events almost together
    when = dict(zip(order, times))
    walkers = [(t, r.choice(["#5d4037", "#1a237e", "#00695c"]), r.choice([None, "#7b1fa2"])) for t in spread(r, 14, c["seconds"], 25)]
    base = street(c["size"], r)
    d = ImageDraw.Draw(base)
    d.rectangle((0, 610, 1280, 720), fill="#8d6e4f")

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for t, col, umb in walkers:
            x = -80 + (s - t) * 130
            if -80 < x < 1360:
                person(d, x, 505, col, s, umb)
        if s >= when["car"]:
            x = max(760, 1300 - 270 * (s - when["car"]))
            d.rounded_rectangle((x, 545, x + 250, 600), 14, fill="#c62828")
            d.rounded_rectangle((x + 50, 515, x + 190, 555), 14, fill="#c62828")
        swing = 0 if s < when["gate"] else min(1, s - when["gate"])
        d.rectangle((90, 520, 104, 690), fill="#3e2723")
        d.polygon([(104, 540), (104 + 170 - 120 * swing, 540 - 30 * swing), (104 + 170 - 120 * swing, 690 - 30 * swing), (104, 690)], fill="#6d4c41")
        d.rectangle((1130, 430, 1140, 690), fill="#333")
        d.ellipse((1105, 395, 1165, 455), fill="#fff176" if s >= when["lamp"] else "#616161")
        if s >= when["parcel"]:
            d.rectangle((560, 640, 660, 700), fill="#c49a6c", outline="#5d4037", width=3)
        if 0 <= s - when["cat"] < 4:
            x = 330 + 130 * (s - when["cat"])
            d.ellipse((x, 655, x + 70, 690), fill="#212121")
            d.ellipse((x + 58, 638, x + 90, 668), fill="#212121")
            d.line((x, 665, x - 26, 640), fill="#212121", width=7)
        return im
    letters = dict(zip(names, "ABCDE"))
    return dict(question="Porch camera. Put these in the order they first happen: A a black cat walks past, B a parcel appears on the porch, C the lamp switches on, D a red car pulls up, E the gate opens. "
        'Return {"order":"five letters"}.', gold={"order": "".join(letters[n] for n in order)}, cues=when, frame=frame, audio=noise(r, c["seconds"], c["rate"], .01, 16))


@clip(30, 50)
def order_lamps(r, c):
    t0 = 9 + r.random() * 12
    order, t, on = r.sample(range(6), 6), t0, {}
    for k in order:
        on[k] = t
        t += r.choice([.06, .08, .1, .14])
    decoys = [(s, r.randrange(6)) for s in (3, 5.5, t0 + 5)]

    def frame(i, s):
        im, d = blank(c["size"], "#1c1f24")
        for k in range(6):
            x = 140 + 200 * k
            lit = on[k] - 1e-6 <= s < t0 + 2 or any(a <= s < a + .5 and q == k for a, q in decoys)
            d.ellipse((x - 65, 230, x + 65, 360), fill="#ffe082" if lit else "#3a3f46")
            write(d, (x, 440), "ABCDEF"[k], 50, "#cfd8dc")
        return im
    return dict(question='Six lamps. At one point all six come on one after another within about a second. In what order do they come on? Return {"order":"six letters"}.',
        gold={"order": "".join("ABCDEF"[k] for k in order)}, cues={"on": on}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .005))


@clip(15 * 60, 5, (960, 540), rate=24000)
def order_kitchen(r, c):
    rate = c["rate"]
    names = ["kettle", "bell", "phone", "light", "cup"]
    order = r.sample(names, 5)
    times = spread(r, 5, c["seconds"] - 60, 90, 60)
    when = dict(zip(order, times))
    if abs(when["bell"] - when["light"]) > 3:  # doorbell and light almost together, in their drawn order
        first, second = sorted(("bell", "light"), key=when.get)
        when[second] = when[first] + 1.4
        order.sort(key=when.get)
    audio = noise(r, c["seconds"], rate, .008, 30)
    t = np.arange(int(rate * 5)) / rate
    whistle = np.sin(2 * np.pi * np.cumsum(1500 + 900 * np.minimum(1, t / 2.5) + 25 * np.sin(2 * np.pi * 9 * t)) / rate) * np.minimum(1, t / 2) * np.minimum(1, (5 - t) / .2)
    add(audio, when["kettle"], whistle.astype(np.float32), rate, .22)
    for dt, hz in ((0, 660), (.55, 523)):
        add(audio, when["bell"] + dt, strike(rate, hz, 4, 1.2), rate, .5)
    for k in range(3):
        for j in range(10):
            add(audio, when["phone"] + 2 * k + j * .08, tone(rate, [1400 if j % 2 else 1150], .07), rate, .25)
    for s in spread(r, 40, c["seconds"], 10):
        if all(abs(s - w) > 6 for w in when.values()):
            add(audio, s, strike(rate, r.choice([2100, 2600]), 60), rate, .15)

    def frame(i, s):
        dark = s >= when["light"]
        im, d = blank(c["size"], "#5a564c" if dark else "#efe6d2")
        d.rectangle((0, 330, 960, 540), fill="#4a3a2c" if dark else "#a1887f")
        d.rectangle((0, 330, 960, 350), fill="#2f2f2f")
        d.polygon([(440, 60), (520, 60), (550, 110), (410, 110)], fill="#444" if dark else "#fff59d")
        d.rounded_rectangle((650, 255, 760, 330), 18, fill="#78909c")
        d.arc((670, 215, 740, 285), 180, 360, fill="#37474f", width=7)
        for k in range(3):
            y = 220 - (s * 30 + 30 * k) % 90
            d.ellipse((765 + 6 * k, y, 785 + 6 * k, y + 14), fill="#7a766c" if dark else "#f7f1e3")
        p = s - when["cup"]
        x, y = (230, 290) if p < 0 else (230 - 60 * min(p, 1), 290 + min(170, 420 * p * p))
        d.rectangle((x, y, x + 40, y + 40), fill="#1565c0")
        return im
    letters = dict(zip(names, "ABCDE"))
    return dict(question="Kitchen camera. Put these in the order they first happen: A the kettle starts to whistle, B the doorbell rings, C a phone rings, D the ceiling light goes off, E the blue cup falls. "
        'Return {"order":"five letters"}.', gold={"order": "".join(letters[n] for n in order)}, cues=when, frame=frame, audio=audio)


# ---------- 8. Audio-video offset ----------
def clapper(r, c, late, n=5):
    times = [round(t * c["fps"]) / c["fps"] for t in spread(r, n, c["seconds"] - 1.5, 2.2, 1)]
    audio = noise(r, c["seconds"], c["rate"], .004)
    for t in times:
        add(audio, t + late, strike(c["rate"], 1300, 80), c["rate"], .85)

    def frame(i, s):
        im, d = blank(c["size"], "#37474f")
        d.rectangle((340, 330, 940, 640), fill="#111")
        write(d, (640, 480), "SCENE 4  TAKE 2", 46)
        gap = min((t - s for t in times if t >= s - 1e-6), default=9)
        since = min((s - t for t in times if t <= s + 1e-6), default=9)
        a = math.radians(-32 * min(1, gap / .16, max(0, since - .3) / .5))  # snaps shut, stays shut 0.3 s
        x, y = 340, 326
        ex, ey = x + 600 * math.cos(a), y + 600 * math.sin(a)
        d.line((x, y - 16, ex, ey - 16), fill="#f5f5f5", width=34)
        for k in range(1, 6):
            q = k / 6
            d.line((x + (ex - x) * q - 14, y - 2 + (ey - y) * q, x + (ex - x) * q + 14, y - 32 + (ey - y) * q), fill="#111", width=14)
        return im
    return times, frame, audio


OFFSET = ("A clapperboard closes several times, and its clap is out of sync with the picture by a constant amount. By how many milliseconds? "
    'Give a positive number if the sound comes after the picture and a negative number if it comes before (within 25 ms). Return {"offset_ms":integer}.')


@clip(20, 50)
def sync_late(r, c):
    late = r.randrange(110, 160)
    times, frame, audio = clapper(r, c, late / 1000)
    return dict(question=OFFSET, gold={"offset_ms": late}, tol={"offset_ms": 25}, cues={"times": times}, frame=frame, audio=audio)


@clip(20, 50)
def sync_early(r, c):
    late = -r.randrange(70, 110)
    times, frame, audio = clapper(r, c, late / 1000)
    return dict(question=OFFSET, gold={"offset_ms": late}, tol={"offset_ms": 25}, cues={"times": times}, frame=frame, audio=audio)


@clip(20, 50, container="mkv", audio_delay=.187)
def sync_track(r, c):
    # The samples line up, but the container starts the audio track 187 ms late, as players honour.
    times, frame, audio = clapper(r, c, 0)
    return dict(question=OFFSET, gold={"offset_ms": 187}, tol={"offset_ms": 25}, cues={"times": times}, frame=frame, audio=audio)


# ---------- 9. Long timelines full of near-matches ----------
@clip(60 * 60, 2, audio=False)
def long_dock(r, c):
    visits = []
    for dock in range(4):
        t = r.uniform(30, 200)
        while t < 3450:
            stay = r.uniform(120, 330)
            visits.append((t, min(t + stay, 3590), dock, f"{code(r, 3)} {r.randrange(100, 999)}", r.choice(["#eceff1", "#1565c0", "#c62828", "#2e7d32", "#f9a825"])))
            t += stay + r.uniform(40, 160)
    k = r.randrange(4)
    mine = sorted(v for v in visits if v[2] == k)
    n = r.randrange(3, len(mine) - 2)
    clock = 6 * 3600 + r.randrange(3600)

    @lru_cache(8)
    def scene(state):
        im, d = blank(c["size"], "#6b7075")
        for dock in range(4):
            x, y = 640 * (dock % 2), 360 * (dock // 2)
            d.rectangle((x, y, x + 638, y + 358), fill="#7b8186")
            d.rectangle((x + 200, y + 40, x + 440, y + 200), fill="#3b4046")
            write(d, (x + 60, y + 40), f"Dock {dock + 1}", 26)
            v = visits[state[dock]] if state[dock] is not None else None
            if v:
                d.rectangle((x + 190, y + 60, x + 450, y + 280), fill=v[4], outline="#222", width=3)
                d.rectangle((x + 270, y + 286, x + 370, y + 312), fill="#fffde7")
                write(d, (x + 320, y + 299), v[3], 18, "#111")
        return im

    def frame(i, s):
        state = tuple(next((j for j, v in enumerate(visits) if v[2] == dock and v[0] <= s < v[1]), None) for dock in range(4))
        im = scene(state).copy()
        t = int(clock + s)
        write(ImageDraw.Draw(im), (640, 20), f"{t // 3600:02d}:{t // 60 % 60:02d}:{t % 60:02d}", 24, "#fff")
        return im
    nth = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"][n - 1]
    return dict(question=f'Loading dock cameras. What is the licence plate of the {nth} truck to use Dock {k + 1} in this recording? Return {{"plate":"..."}}.',
        gold={"plate": mine[n - 1][3]}, cues={"visits": [v[:4] for v in mine]}, frame=frame, audio=None)


LECTURE = ["Sampling bias", "Law of large numbers", "Confidence bands", "Null models", "Effect size", "Paired designs", "Blocking", "Outliers", "Power", "Simpson's paradox",
    "Regression to the mean", "Bootstrap", "Base rates", "Selection effects", "Rank tests", "Residual plots", "Interaction terms", "Pooling", "Priors", "Stopping rules"]


@clip(45 * 60, 2, rate=24000)
def long_lecture(r, c):
    cuts = [0, *spread(r, 57, c["seconds"], 25, 20), c["seconds"]]
    pages = [(f"{r.choice(LECTURE)} {'I' * r.randrange(1, 4)}", k + 1) for k in range(len(cuts) - 1)]
    at = held([(a, b, slide(r, c["size"], title, f"Page {n}")) for (title, n), a, b in zip(pages, cuts, cuts[1:])])
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .006)
    j = r.randrange(25, 48)
    for k, (a, b) in enumerate(zip(cuts, cuts[1:])):
        if k == j:
            add(audio, a + 8, say("lec_skip", rate), rate)
        else:
            for t in range(6, int(b - a) - 5, 14):
                add(audio, a + t + r.random() * 4, say(f"lec_{r.randrange(16)}", rate), rate)
    return dict(question='The lecturer says one slide will not be tested. What are that slide\'s title and page number? Return {"title":"...","page":integer}.',
        gold={"title": pages[j][0], "page": pages[j][1]}, cues={"start": cuts[j] + 8, "end": cuts[j + 1]}, frame=lambda i, s: at(s), audio=audio)


@clip(30 * 60, 5, rate=24000)
def long_match(r, c):
    goals = [(t, r.randrange(2)) for t in spread(r, 38, c["seconds"] - 20, 20, 30)]
    outs = [(t, side) for t, side in zip(spread(r, 7, c["seconds"] - 100, 150, 120), r.sample([0, 0, 0, 0, 1, 1, 1], 7))]
    outs = [(next((g - 9 for g, _ in goals if g - 7 < t < g + 7), t), side) for t, side in outs]
    t2 = [t for t, side in outs if side == 0][2]
    score = [sum(1 for g, side in goals if side == k and g <= t2) for k in (0, 1)]
    dots = [(r.uniform(100, 1180), r.uniform(150, 650), r.random() * 6, r.uniform(.2, .6), "#fdd835" if k % 2 else "#1e88e5") for k in range(14)]
    base, d = blank(c["size"], "#2e7d32")
    d.rectangle((60, 110, 1220, 690), outline="white", width=5)
    d.line((640, 110, 640, 690), fill="white", width=5)
    audio = noise(r, c["seconds"], c["rate"], .02, 10)
    for t, _ in goals:
        add(audio, t, noise(r, 3, c["rate"], .12, 10) * np.hanning(3 * c["rate"]).astype(np.float32), c["rate"])
    for t, _ in outs:
        add(audio, t, tone(c["rate"], [2300, 2360], .7), c["rate"], .3)

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for x, y, p, w, col in dots:
            x, y = x + 90 * math.sin(s * w + p), y + 50 * math.sin(s * w * 1.7 + p)
            d.ellipse((x - 13, y - 13, x + 13, y + 13), fill=col)
        a, b = (sum(1 for g, side in goals if side == k and g <= s) for k in (0, 1))
        d.rectangle((40, 20, 420, 84), fill="#111")
        write(d, (60, 52), f"HOME {a}", 34, "#fdd835", "lm")
        write(d, (240, 52), f"AWAY {b}", 34, "#64b5f6", "lm")
        for t, side in outs:
            if t <= s < t + 6:
                d.rectangle((400, 320, 880, 440), fill="#111")
                write(d, (640, 380), f"TIMEOUT  {('HOME', 'AWAY')[side]}", 44)
        return im
    return dict(question='What is the score when the home team takes its third timeout? Return {"home":integer,"away":integer}.',
        gold={"home": score[0], "away": score[1]}, cues={"start": t2, "timeouts": outs}, frame=frame, audio=audio)


# ---------- 10. Events that may not happen ----------
def street_clip(r, c, bike):
    n = 26
    kinds = r.choices(["walk", "umbrella", "van", "pram", "scooter"], k=n)
    passes = [(t, k, r.choice(["#5d4037", "#1a237e", "#00695c", "#ad1457"]), r.choice([-1, 1])) for t, k in zip(spread(r, n, c["seconds"] - 15, 12), kinds)]
    when = None
    if bike:
        when = 60 + r.random() * (c["seconds"] - 120)
        passes.append((when, "bike", "#e65100", 1))
    base = street(c["size"], r)

    def frame(i, s):
        im = base.copy()
        d = ImageDraw.Draw(im)
        for t, kind, col, way in passes:
            speed = {"van": 420, "bike": 560, "scooter": 260}.get(kind, 135)
            x = -140 + (s - t) * speed
            if not -140 <= x < 1420:
                continue
            x = x if way == 1 else 1280 - x
            if kind == "van":
                d.rounded_rectangle((x - 130, 530, x + 130, 640), 16, fill=col)
                for w in (-75, 75):
                    d.ellipse((x + w - 25, 620, x + w + 25, 670), fill="#111")
            elif kind == "bike":
                for w in (-42, 42):
                    d.ellipse((x + w - 32, 566, x + w + 32, 630), outline="#111", width=5)
                d.line([(x - 42, 598), (x - 10, 552), (x + 30, 552), (x + 42, 598), (x + 4, 598), (x - 10, 552)], fill=col, width=5)
                d.line((x - 8, 545, x + 10, 485), fill="#1a237e", width=20)
                d.line((x + 8, 500, x + 36, 542), fill="#d9a887", width=8)
                d.ellipse((x + 2, 450, x + 32, 480), fill="#d9a887")
            else:
                person(d, x, 500, col, 0 if kind == "scooter" else s, "#7b1fa2" if kind == "umbrella" else None)
                if kind == "pram":
                    d.pieslice((x + 25 * way - 30, 440, x + 45 * way + 40, 500), 0, 180, fill="#455a64")
                if kind == "scooter":
                    d.line((x - 30, 503, x + 34, 503, x + 34, 425), fill="#333", width=6)
                    for w in (-30, 34):
                        d.ellipse((x + w - 7, 502, x + w + 7, 516), fill="#111")
        return im
    return dict(question="Does anyone ride a bicycle past this camera? A kick scooter does not count. If so, at how many seconds do they first appear (within 3 s)? "
        'Return {"present":boolean,"time_s":number or null}, with null if it never happens.',
        gold={"present": bike, "time_s": round(when + .2, 2) if bike else None}, tol={"time_s": 3}, cues={"passes": passes}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .015, 16))


@clip(8 * 60, 10, rate=24000)
def absent_bike(r, c):
    return street_clip(r, c, False)


@clip(8 * 60, 10, rate=24000)
def present_bike(r, c):
    return street_clip(r, c, True)


@clip(6 * 60, 5, rate=24000)
def absent_word(r, c):
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .006)
    cities = ["Madrid", "Porto", "Lisbon", "Rome", "Lisbon", "Seville", "Coast road", "Turin"]
    spans = []
    for k, city in enumerate(cities):
        add(audio, 45 * k + 4, say(f"trip_{k}", rate), rate)
        im = landscape(r, c["size"])
        write(ImageDraw.Draw(im), (60, 650), city, 60, anchor="lm")
        spans.append((45 * k, 45 * k + 45, im))
    at = held(spans)
    return dict(question='Does the narrator ever say the word "Lisbon" out loud? If so, at how many seconds (within 3 s)? Return {"spoken":boolean,"time_s":number or null}, with null if it is never said.',
        gold={"spoken": False, "time_s": None}, tol={"time_s": 3}, cues={"captions": cities}, frame=lambda i, s: at(s), audio=audio)


# ---------- 11. Other languages ----------
@clip(4 * 60, 5, rate=24000)
def lang_es(r, c):
    rate, audio = c["rate"], noise(r, c["seconds"], c["rate"], .015, 12)
    for k, t in enumerate(spread(r, 6, c["seconds"] - 10, 30, 5)):
        add(audio, t, say(f"es_{k}", rate), rate, .8)
    trains = [("Sevilla", 2), ("Granada", 5), ("Valencia", 4), ("Toledo", 7), ("Bilbao", 1)]
    base, d = blank(c["size"], "#0d1b2a")
    write(d, (90, 60), "Salidas", 46, anchor="lm")
    times = {}
    for k, (city, via) in enumerate(trains):
        times[city] = f"{13 + k}:{r.choice([10, 25, 35, 40, 55])}"
        for x, s in ((90, times[city]), (320, city), (820, f"Via {via}")):
            write(d, (x, 180 + 95 * k), s, 44, "#ffd54f", "lm")
    return dict(question="A Spanish station announcement changes the platform (vía) of the train to Granada. Which platform does it leave from now, and what departure time does the board show for it? "
        'Return {"platform":integer,"departure":"HH:MM"}.', gold={"platform": 7, "departure": times["Granada"]}, cues={}, frame=lambda i, s: base, audio=audio)


@clip(4 * 60, 10, rate=24000)
def lang_ja(r, c):
    sheet = Image.open(ASSETS / "signs.png").convert("L")
    masks = [sheet.crop((0, 420 * k, 900, 420 * k + 420)) for k in range(4)]
    shops = r.sample(range(4), 4)
    cuts = [0, *spread(r, 3, c["seconds"] - 40, 40, 20), c["seconds"]]

    def draw(k):
        im = landscape(r, c["size"])
        d = ImageDraw.Draw(im)
        d.rectangle((60, 60, 1220, 700), fill=("#ead7c3", "#d7e3ea", "#e1e8d5", "#e6dbea")[k])
        m = masks[k].resize((540, 252), Image.Resampling.LANCZOS)
        d.rectangle((360, 200, 920, 470), fill="#fffdf5", outline="#5d4037", width=6)
        im.paste(Image.new("RGB", m.size, "#2b2b2b"), (370, 210), m)
        return im
    at = held([(a, b, draw(k)) for k, a, b in zip(shops, cuts, cuts[1:])])
    walkers = [(t, r.choice(["#5d4037", "#1a237e", "#00695c"])) for t in spread(r, 9, c["seconds"], 15)]

    def frame(i, s):
        im = at(s).copy()
        for t, col in walkers:
            x = -60 + (s - t) * 110
            if -60 < x < 1340:
                person(ImageDraw.Draw(im), x, 700, col, s)
        return im
    return dict(question='The video passes shops with Japanese signs. According to its sign, what time does the bakery close on Wednesdays? Return {"closes":"HH:MM"}.',
        gold={"closes": "14:45"}, cues={"order": shops}, frame=frame, audio=noise(r, c["seconds"], c["rate"], .02, 14))


@clip(4 * 60, 5, (960, 540), rate=24000)
def lang_fr(r, c):
    rate, audio, t = c["rate"], noise(r, c["seconds"], c["rate"], .004), 6.0
    for k, pause in enumerate([32, 34, 36, 3, 1.2, 1.2, 40, 5]):
        add(audio, t, say(f"fr_{k}", rate), rate)
        t += length(f"fr_{k}") + pause
    assert t < c["seconds"]
    level = [float(np.abs(audio[int(k * rate / 5):int((k + 1) * rate / 5)]).max()) for k in range(c["seconds"] * 5)]

    def frame(i, s):
        im, d = blank(c["size"], "#311b52")
        write(d, (480, 90), "Building podcast", 44)
        for k in range(24):
            h = 8 + 170 * level[min(i, len(level) - 1)] * abs(math.sin(k * 1.7 + i))
            d.rectangle((130 + 30 * k, 300 - h, 148 + 30 * k, 300 + h), fill="#b39ddb")
        return im
    return dict(question='In this podcast a French-speaking caller gives a new door code. What is the new code, as four digits? Return {"code":"0000"}.',
        gold={"code": "4792"}, cues={}, frame=frame, audio=audio)


# ---------- 12. Containers ----------
@clip(40, 25, container="ts", start=36000)
def box_ts(r, c):
    codes = [code(r, 6) for _ in range(10)]
    j = r.randrange(3, 9)
    t = 4 * j + r.uniform(1, 3)
    audio = noise(r, c["seconds"], c["rate"], .01, 10)
    add(audio, t, tone(c["rate"], [980], .35), c["rate"], .6)

    def frame(i, s):
        im, d = blank(c["size"], "#263238")
        write(d, (640, 120), "BROADCAST FEED", 36, "#90a4ae")
        write(d, (640, 360), codes[int((s + 1e-6) // 4)], 120)
        return im
    return dict(question='A code on screen changes every few seconds. Which code is showing when the single beep sounds? Return {"code":"..."}.',
        gold={"code": codes[j]}, cues={"beep": t}, frame=frame, audio=audio)


@clip(16, 10, (640, 360), container="gif", audio=False)
def box_gif(r, c):
    word = r.choice(["tangerine", "saxophone", "limestone", "butterfly"])
    clicks = spread(r, r.randrange(5, 8), 14.5, .7, 7)

    def frame(i, s):
        im, d = blank(c["size"], "#f5f5f5")
        d.rounded_rectangle((40, 40, 420, 84), 8, fill="white", outline="#999", width=2)
        typed = word[:max(0, int((s - 1) / .22))] if s < 5 else ""  # the field clears before the clicks
        write(d, (56, 62), typed, 22, "#222", "lm")
        down = any(t <= s < t + .3 for t in clicks)
        d.rounded_rectangle((440, 40, 600, 84), 8, fill="#0d47a1" if down else "#42a5f5")
        write(d, (520, 62), "Add", 22)
        x, y = (300, 200) if s < 5.5 else (530, 70)
        d.polygon([(x, y), (x, y + 24), (x + 16, y + 17)], fill="#222")
        return im
    return dict(question='What word is typed into the search box, and how many times is the Add button clicked? The button turns dark on each click. Return {"word":"...","clicks":integer}.',
        gold={"word": word, "clicks": len(clicks)}, cues={"clicks": clicks}, frame=frame, audio=None)


@clip(45, 30, (540, 960), rotate=True, vfr=True)
def box_mov(r, c):
    names = r.sample(["Hinges", "Brackets", "Washers", "Pulleys", "Casters"], 3)
    rate = c["rate"]
    first, second = noise(r, c["seconds"], rate, .02, 10), noise(r, c["seconds"], rate, .002)
    add(first, 3, say("mov_a", rate), rate)
    for k, t in enumerate((4, 20, 36)):
        add(second, t, say(f"mov_b{k}", rate), rate)
    boards = []
    for n in names:
        im, d = blank(c["size"], "#8d9aa3")
        d.rectangle((70, 260, 470, 560), fill="#fafafa", outline="#444", width=6)
        write(d, (270, 410), n, 64, "#1b2a66")
        boards.append(im)

    def frame(i, s):
        im = boards[min(2, int(s // 15))].copy()
        x = 270 + 150 * math.sin(s * .9)
        ImageDraw.Draw(im).ellipse((x - 40, 760, x + 40, 840), fill="#d9a887")
        return im
    return dict(question="This phone clip has two audio tracks. On the second one, a speaker orders a number of units. How many, and which item is written on the board at that moment? "
        'Return {"units":integer,"item":"..."}.', gold={"units": 86, "item": names[1]}, cues={}, frame=frame, audio=[first, second])
