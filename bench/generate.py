# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.3.5", "pillow==12.1.1"]
# ///
"""Render the clips and check them. Needs ffmpeg with libx264 and libx265.

uv run bench/generate.py [--out DIR] [--only name,name] [--freeze]

--freeze rewrites cases.json. Without it the questions and answers must match the committed file.
"""
import argparse, hashlib, json, math, os, random, subprocess, sys, wave
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from clips import CLIPS, to_linear

HERE = Path(__file__).parent


def hdr(kind, frame):
    """sRGB drawing to BT.2020 PQ or HLG, with SDR white at 203 nits (ITU-R BT.2408)."""
    levels = to_linear(np.arange(256)).astype(np.float32)
    rgb = levels[np.asarray(frame)] @ np.array([[.6274, .0691, .0164], [.3293, .9195, .0880], [.0433, .0114, .8956]], np.float32)
    if kind == "pq":
        y = (rgb * 203 / 10000) ** .1593017578125
        out = ((.8359375 + 18.8515625 * y) / (1 + 18.6875 * y)) ** 78.84375
    else:  # HLG for a 1000 nit display: undo the display's 1.2 system gamma, then apply the camera curve
        light = rgb * .203
        luma = np.maximum(light @ np.array([.2627, .6780, .0593], np.float32), 1e-6)
        scene = np.clip(light * (luma ** (-1 / 6))[..., None], 0, 1)
        out = np.where(scene <= 1 / 12, np.sqrt(3 * scene), .17883277 * np.log(np.maximum(12 * scene - .28466892, 1e-6)) + .55991073)
    return np.round(np.clip(out, 0, 1) * 65535).astype("<u2").tobytes()


def render(job):
    name, out = job
    c = CLIPS[name]
    enc, (w, h), fps, n = c["encode"], c["size"], c["fps"], round(c["seconds"] * c["fps"])
    spec = c["fn"](random.Random(f"video-read-bench-2 {name}"), c)
    box = enc.get("container", "mov" if enc.get("rotate") else "mp4")
    path = out / f"{name}.{box}"
    tracks = [] if spec["audio"] is None else spec["audio"] if isinstance(spec["audio"], list) else [spec["audio"]]
    with TemporaryDirectory(dir=out) as tmp:
        args = ["ffmpeg", "-y", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb48le" if "hdr" in enc else "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
        for k, pcm in enumerate(tracks):
            wav = Path(tmp) / f"{k}.wav"
            with wave.open(str(wav), "wb") as f:
                f.setparams((1, 2, c["rate"], 0, "NONE", ""))
                f.writeframes((np.clip(pcm, -1, 1) * 32767).astype("<i2").tobytes())
            args += (["-itsoffset", str(enc["audio_delay"])] if "audio_delay" in enc else []) + ["-i", str(wav)]
        args += ["-map", "0:v", *(x for k in range(len(tracks)) for x in ("-map", f"{k + 1}:a")), "-map_metadata", "-1", "-fflags", "+bitexact"]
        vf = []
        if enc.get("vfr"):
            vf.append("select='not(between(mod(n,45),20,31))'")  # a phone dropping frames
        if enc.get("rotate"):
            vf.append("transpose=clock")
        if box == "gif":
            vf.append("split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none")
        elif "hdr" in enc:
            trc = {"pq": "smpte2084", "hlg": "arib-std-b67"}[enc["hdr"]]
            vf.append("scale=out_color_matrix=bt2020:out_range=tv,format=yuv420p10le")
            args += ["-c:v", "libx265", "-preset", "medium", "-crf", "16", "-tag:v", "hvc1", "-color_primaries", "bt2020", "-color_trc", trc, "-colorspace", "bt2020nc",
                "-x265-params", f"log-level=error:pools=4:colorprim=bt2020:transfer={trc}:colormatrix=bt2020nc" + (":hdr10=1:max-cll=600,200" if trc == "smpte2084" else "")]
        else:
            vf.append("scale=out_color_matrix=bt709:out_range=tv,format=yuv420p")
            args += ["-c:v", "libx264", "-threads:v", "4", "-preset", "veryfast", "-crf", "21", "-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709"]
        args += ["-vf", ",".join(vf), "-fps_mode", "vfr" if enc.get("vfr") else "cfr"]
        if tracks:
            args += ["-c:a", "aac", "-b:a", "96k"]
        if "start" in enc:
            args += ["-output_ts_offset", str(enc["start"])]
        with subprocess.Popen([*args, str(path)], stdin=subprocess.PIPE) as p:
            last = buf = None
            for i in range(n):
                im = spec["frame"](i, i / fps)
                if im is not last:
                    buf, last = hdr(enc["hdr"], im) if "hdr" in enc else im.tobytes(), im
                p.stdin.write(buf)
        assert p.returncode == 0, name
        if enc.get("rotate"):  # store landscape pixels with a rotation flag, as phones do
            turned = path.with_suffix(".tmp.mov")
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-display_rotation", "90", "-i", str(path), "-map", "0", "-c", "copy", "-fflags", "+bitexact", str(turned)], check=True)
            os.replace(turned, path)
    print(f"{name:16} {path.stat().st_size / 1e6:7.2f} MB", flush=True)
    clean = lambda v: json.loads(json.dumps(v))
    return dict(id=name, file=path.name, seconds=c["seconds"], question=spec["question"], gold=spec["gold"], tol=spec.get("tol", {}), cues=clean(spec["cues"]),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "media")
    p.add_argument("--only")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--freeze", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = a.only.split(",") if a.only else list(CLIPS)
    with ProcessPoolExecutor(a.jobs) as pool:
        made = {c["id"]: c for c in pool.map(render, [(n, a.out) for n in sorted(names, key=lambda n: -CLIPS[n]["seconds"])])}
    frozen = HERE / "cases.json"
    old = {c["id"]: c for c in json.loads(frozen.read_text())} if frozen.exists() else {}
    if a.freeze:
        frozen.write_text(json.dumps([made.get(n) or old[n] for n in CLIPS], indent=1, ensure_ascii=False) + "\n")
        return
    for n in names:
        want, got = old[n], made[n]
        wrong = [k for k in ("question", "gold", "tol", "cues") if want[k] != got[k]]
        assert not wrong, f"{n}: {wrong} differ from cases.json"
        if want["sha256"] != got["sha256"]:
            print(f"{n}: same content, different bytes (another ffmpeg build or CPU)")


if __name__ == "__main__":
    main()
