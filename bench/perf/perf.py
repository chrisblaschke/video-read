# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.3.5", "pillow==12.1.1"]
# ///
"""Compare the speed and output of two checkouts. Local tool work only, no model.

uv run bench/perf/perf.py BASE NEW [--only name,name] [--runs 5] [--json FILE]

BASE and NEW are checkout folders. Runs alternate between them. Every run starts a new process with an empty
cache, so a case's first call is cold and later calls show what that cache buys. One run at a time per machine:
others wait for the lock, because timings taken side by side mean nothing.

Output columns: median time, change, and `same`, `media` (pixels or sound differ, with how much), or `TEXT` when a
receipt changed. Anything but `same` needs an explanation. See the details below the table.
"""
import argparse, fcntl, io, json, os, resource, shutil, statistics, subprocess, sys, tempfile, time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent.resolve()


def run(root, case, save=None):
    with tempfile.TemporaryDirectory(prefix="vr-perf-") as tmp:
        env = {**os.environ, "TMPDIR": tmp, "NODE_NO_WARNINGS": "1"}
        before, t = resource.getrusage(resource.RUSAGE_CHILDREN), time.perf_counter()
        p = subprocess.run(["node", "--experimental-strip-types", HERE / "worker.ts", root, json.dumps(case), *([save] if save else [])], env=env, capture_output=True, text=True)
        wall, after = time.perf_counter() - t, resource.getrusage(resource.RUSAGE_CHILDREN)
        if p.returncode:
            sys.exit(f"worker failed in {root}:\n{p.stderr[-2000:]}")
        return json.loads(p.stdout) | {"wall": wall, "cpu": after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime}


def psnr(a, b):
    x, y = (np.asarray(Image.open(io.BytesIO(p.read_bytes())).convert("RGB"), np.float64) for p in (a, b))
    if x.shape != y.shape:
        return f"{x.shape[1]}x{x.shape[0]} -> {y.shape[1]}x{y.shape[0]}"
    mse = ((x - y) ** 2).mean()
    return float("inf") if mse == 0 else 10 * np.log10(255**2 / mse)


def crc_entry(byte):
    # Ogg uses the non-reflected CRC-32 with zero initial and final values (RFC 3533).
    value = byte << 24
    for _ in range(8):
        value = ((value << 1) ^ (0x04C11DB7 if value & 0x80000000 else 0)) & 0xFFFFFFFF
    return value


OGG_CRC = tuple(map(crc_entry, range(256)))


def ogg_pages(path):
    """Ignore only a valid single stream's random serial and the checksum that covers it."""
    data = bytearray(path.read_bytes())
    serial = data[14:18]
    pos = 0
    while pos < len(data):
        if pos + 27 > len(data) or data[pos:pos + 5] != b"OggS\0" or data[pos + 14:pos + 18] != serial:
            return None
        header = pos + 27 + data[pos + 26]
        end = header + sum(data[pos + 27:header])
        flags = data[pos + 5]
        if end > len(data) or bool(flags & 2) != (pos == 0) or bool(flags & 4) != (end == len(data)):
            return None
        stored = int.from_bytes(data[pos + 22:pos + 26], "little")
        data[pos + 22:pos + 26] = bytes(4)
        crc = 0
        for byte in data[pos:end]:
            crc = ((crc << 8) & 0xFFFFFFFF) ^ OGG_CRC[(crc >> 24) ^ byte]
        if crc != stored:
            return None
        data[pos + 14:pos + 18] = bytes(4)
        pos = end
    if not data:
        return None
    # Also reject broken audio payloads. This runs outside the timed pass.
    check = subprocess.run(["ffmpeg", "-nostdin", "-v", "warning", "-xerror", "-i", path,
                            "-map", "0:a:0", "-f", "null", "-"], capture_output=True)
    return data if not check.returncode and not check.stderr else None


def compare(old, new, dirs):
    """One verdict per call, with the details behind anything but `same`."""
    # The budget line says how much is left, which media sizes and limits decide.
    text = lambda call: "\n".join(l for l in (call.get("receipt") or "").split("\n") if not l.startswith("budget left"))
    if (old.get("error"), text(old)) != (new.get("error"), text(new)):
        return "TEXT", f"  - {old.get('error') or old['receipt']}\n  + {new.get('error') or new['receipt']}"
    if old["media"] == new["media"]:
        return "same", ""
    files = [{p.name: p for p in sorted(d.glob("*"))} for d in dirs]
    if files[0].keys() != files[1].keys():
        return "TEXT", f"  different media: {sorted(files[0].keys() ^ files[1].keys())[:8]}"
    levels, notes = [], []
    # Spans, timestamps, item order and encoded lengths must still agree.
    def metadata(call):
        return [{k: v for k, v in m.items() if k != "sha" or "audio" not in m} for m in call["media"]]

    matched_audio = False
    for name, a in files[0].items():
        b = files[1][name]
        if a.read_bytes() == b.read_bytes():
            continue
        if name.endswith(".ogg") and (pages := ogg_pages(a)) and pages == ogg_pages(b):
            matched_audio = True
            continue
        level = psnr(a, b) if name.endswith("jpg") else f"sound differs, {a.stat().st_size} -> {b.stat().st_size} bytes"
        (levels if isinstance(level, float) else notes).append(level)
    if not levels and not notes:
        if matched_audio and metadata(old) == metadata(new):
            return "same", ""
        notes.append("media metadata differs")
    return "media", f"  {len(levels)} pictures differ" + (f", lowest PSNR {min(levels):.1f} dB" if levels else "") + "".join(f"\n  {n}" for n in notes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("base", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--only", default="")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--media", type=Path, default=HERE.parent / "media")
    p.add_argument("--cases", type=Path, default=HERE / "cases.json")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    cases = json.loads(a.cases.read_text())
    if a.only:
        cases = {k: cases[k] for k in a.only.split(",")}
    roots, results, details = [a.base.resolve(), a.new.resolve()], {}, []
    with open(Path(tempfile.gettempdir()) / f"vr-perf-{os.getuid()}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        print(f"load {os.getloadavg()[0]:.1f} on {os.cpu_count()} threads, {a.runs} runs each\n")
        print(f"{'case':<16}{'base ms':>10}{'new ms':>10}{'change':>9}{'spread':>9}{'cpu s':>14}  output")
        for name, case in cases.items():
            case = {**case, "file": str((a.media / case["file"]).resolve())}
            runs = [[], []]
            with tempfile.TemporaryDirectory(prefix="vr-perf-out-") as out:
                dirs = [Path(out) / "0", Path(out) / "1"]
                # The untimed first pass also fills the page cache.
                first = [run(r, case, d) for r, d in zip(roots, dirs)]
                for i in range(a.runs):
                    for k in (0, 1) if i % 2 == 0 else (1, 0):
                        runs[k].append(run(roots[k], case))
                for n, call in enumerate(case["calls"]):
                    for d in dirs:
                        (d / str(n)).mkdir(parents=True, exist_ok=True)
                        for f in d.glob(f"{n}-*"):
                            f.rename(d / str(n) / f.name)
                    ms = [[r["calls"][n]["ms"] for r in side] for side in runs]
                    mid, cpu = [statistics.median(m) for m in ms], [statistics.median(r["cpu"] for r in side) for side in runs]
                    verdict, why = compare(first[0]["calls"][n], first[1]["calls"][n], [d / str(n) for d in dirs])
                    # The same checkout must also agree with itself, or a difference means nothing.
                    steady = all(r["calls"][n].get("receipt") == f["calls"][n].get("receipt") for side, f in zip(runs, first) for r in side)
                    label = f"{name}" + (f"[{n}]" if len(case["calls"]) > 1 else "")
                    spread = max((max(m) - min(m)) / x for m, x in zip(ms, mid))
                    print(f"{label:<16}{mid[0]:>10.0f}{mid[1]:>10.0f}{mid[1] / mid[0] - 1:>+9.0%}{spread:>9.0%}{f'{cpu[0]:.1f}>{cpu[1]:.1f}' if n == 0 else '':>14}  {verdict}{'' if steady else ' (varies between runs)'}", flush=True)
                    if why:
                        details.append(f"{label}\n{why}")
                    results[label] = dict(base=ms[0], new=ms[1], output=verdict, steady=steady)
                results[name + ":process"] = dict(base=[r["wall"] for r in runs[0]], new=[r["wall"] for r in runs[1]])
    if details:
        print("\n" + "\n".join(details))
    if a.json:
        a.json.write_text(json.dumps(results, indent=1))


main()
