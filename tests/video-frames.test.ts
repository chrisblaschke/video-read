import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test, type TestContext } from "node:test";
import { readKeyframes, probeVideo, readFrames, readSparseJpegs, readThumbnails, runVideoTool, videoClock, videoPool, videoWorkers } from "../src/video-frames.ts";

function fixture(t: TestContext, name = "private clip.mkv") {
  const dir = mkdtempSync(join(tmpdir(), "pi-frames-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return join(dir, name);
}

function ffmpeg(args: string[], input?: Buffer) {
  return execFileSync("ffmpeg", ["-nostdin", "-v", "error", ...args], { input, timeout: 10_000 });
}

function checkImage(jpeg: string, width: number, height: number, rgb: number[]) {
  const bytes = Buffer.from(jpeg, "base64");
  assert.equal(bytes.readUInt16BE(0), 0xffd8);
  assert.equal(bytes.readUInt16BE(bytes.length - 2), 0xffd9);
  const image = ffmpeg(["-i", "pipe:0", "-c:v", "ppm", "-f", "image2pipe", "pipe:1"], bytes);
  const header = `P6\n${width} ${height}\n255\n`;
  assert.equal(image.subarray(0, header.length).toString(), header);
  const center = header.length + 3 * (Math.floor(height / 2) * width + Math.floor(width / 2));
  const pixel = [...image.subarray(center, center + 3)];
  assert.ok(rgb.every((value, i) => Math.abs(pixel[i] - value) < 15), `expected ${rgb}, got ${pixel}`);
}

const red = [255, 0, 0], green = [0, 255, 0], blue = [0, 0, 255], yellow = [255, 255, 0];
const window = { start: 0, end: 1, fps: 10, maxEdge: 640 };

test("VFR uses actual first PTS at/after each target once, preserving colors and half-open boundaries", async t => {
  const path = fixture(t);
  const raw = Buffer.concat([red, green, blue, yellow].map(rgb => Buffer.alloc(64 * 32 * 3, Buffer.from(rgb))));
  // PTS 0, .1, .6, .9. Only one picture crosses the five targets from .2 to .6.
  ffmpeg(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "64x32", "-framerate", "10", "-i", "pipe:0",
    "-vf", "setpts='N+4*gte(N,2)+2*gte(N,3)'", "-fps_mode", "passthrough", "-c:v", "ffv1", path], raw);
  const meta = await probeVideo(path);
  assert.equal(meta.audioStreams, 0);
  const frames = await readFrames(path, meta, { ...window, start: 0.05, end: 0.9 });
  assert.deepEqual(frames.map(f => f.timestamp), [0.1, 0.6]);
  checkImage(frames[0].jpeg, 64, 32, green);
  checkImage(frames[1].jpeg, 64, 32, blue);
  const next = await readFrames(path, meta, { ...window, start: 0.9 });
  assert.deepEqual(next.map(f => f.timestamp), [0.9]);
  checkImage(next[0].jpeg, 64, 32, yellow);
  assert.deepEqual(await readFrames(path, meta, { ...window, start: 0.11, end: 0.6 }), []);
  assert.deepEqual((await readFrames(path, meta, { ...window, fps: 2 })).map(f => f.timestamp), [0, 0.6]);
});

test("seek stays on the file clock with a large nonzero origin and a late window", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "lavfi", "-i", "color=red:s=64x32:r=4:d=3601", "-vf", "drawbox=color=blue:t=fill:enable='gte(t,3600)'",
    "-c:v", "ffv1", "-g", "8", "-output_ts_offset", "40", path]);
  const meta = await probeVideo(path);
  assert.equal(meta.origin, 40);
  assert.equal(meta.duration, 3601);
  assert.equal(meta.fps, 4);
  const sparse = await readFrames(path, meta, { ...window, start: 0.1, end: 3600.1, fps: 1 / 900 });
  assert.deepEqual(sparse.map(f => f.timestamp), [0.25, 900.25, 1800.25, 2700.25]);
  const frames = await readFrames(path, meta, { ...window, start: 3599.51, end: 3600.5, fps: 3, maxEdge: 31 });
  assert.deepEqual(frames.map(f => f.timestamp), [3599.75, 3600, 3600.25]);
  checkImage(frames[0].jpeg, 31, 16, red);
  checkImage(frames[1].jpeg, 31, 16, blue);
});

test("parallel sparse seeks preserve serial PTS, display crop and JPEG bytes in target order", async t => {
  const path = fixture(t, "sparse.mp4");
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=96x64:r=4:d=72,setsar=2", "-c:v", "mpeg4", "-bf", "2", "-g", "24", path]);
  const meta = await probeVideo(path);
  const opts = { ...window, start: .1, end: 70.25, fps: 1 / 7, crop: { x: 102, y: 3, width: 69, height: 53 } };
  const serial = await readFrames(path, meta, { ...opts, workers: 1 });
  const parallel = await readFrames(path, meta, opts);
  assert.deepEqual(parallel.map(f => f.timestamp), Array.from({ length: 10 }, (_, i) => i * 7 + .25));
  const hash = (frames: typeof serial) => createHash("sha256").update(JSON.stringify(frames)).digest("hex");
  assert.equal(hash(parallel), hash(serial));
  await assert.rejects(readFrames(path, meta, { ...opts, workers: videoWorkers + 1 }), /workers/);
  const controller = new AbortController();
  const pending = readFrames(path, meta, opts, controller.signal);
  controller.abort(new Error(path));
  await assert.rejects(pending, { name: "AbortError", message: "Video read cancelled" });
});

test("dense select matches independent seeks byte for byte across VFR gaps, B-frames and a nonzero origin", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=160x96:r=24:d=10", "-vf", "select='not(between(t,2,3))'",
    "-fps_mode", "passthrough", "-output_ts_offset", "5", "-c:v", "mpeg4", "-bf", "2", "-g", "24", path]);
  const meta = await probeVideo(path);
  const targets = [...Array.from({ length: 16 }, (_,i) => i/4 + 1/12), 5.2, 8.1, 8.6], size = { width: 88, height: 55 };
  const dense = await readThumbnails(path, meta, targets, 9, size);
  const sparse = [];
  for (const [i, time] of targets.entries())
    sparse.push(...await readThumbnails(path, meta, [time], targets[i+1] ?? 9, size));
  assert.ok(dense.length < targets.length && dense.length > 12);
  assert.deepEqual(dense, sparse);
  const jpeg = await readSparseJpegs(path, meta, targets, 9, { maxEdge: 144 });
  const single = [];
  for (const [i, time] of targets.entries())
    single.push(...await readSparseJpegs(path, meta, [time], targets[i+1] ?? 9, { maxEdge: 144 }));
  assert.deepEqual(jpeg, single);
});

test("sharing a decode between targets changes neither frames nor times", async t => {
  const targets = [0, 0.05, 1.3, 1.95, 2, 2.04, 3.7, 9.1, 9.98, 10, 14.6, 15.21, 19.9], size = { width: 80, height: 48 };
  for (const [name, args] of Object.entries({
    "open.mp4": ["-c:v", "mpeg2video", "-bf", "2", "-g", "25", "-sc_threshold", "1000000000"],
    "offset.mkv": ["-c:v", "mpeg4", "-bf", "2", "-g", "60", "-output_ts_offset", "5"],
    "slow.mkv": ["-c:v", "mpeg4", "-bf", "2", "-g", "9", "-r", "3"],
    "gaps.mp4": ["-c:v", "mpeg4", "-g", "50", "-vf", "select='not(between(t,2.02,9))'", "-fps_mode", "passthrough"],
    "short.avi": ["-c:v", "mpeg4", "-g", "30"],
    "stream.ts": ["-c:v", "mpeg2video", "-bf", "2", "-g", "40"],
    "fields.mkv": ["-c:v", "mpeg2video", "-g", "30", "-vf", "interlace", "-flags", "+ilme+ildct"],
  })) {
    const path = fixture(t, name);
    ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=20", ...args, path]);
    // Supply early hints on the first probe; later probes of the same file reuse its metadata.
    const seeks = name === "gaps.mp4" ? targets : [];
    const hinted = await probeVideo(path, undefined, seeks);
    const alone: Awaited<ReturnType<typeof readThumbnails>> = [], meta = { ...hinted, landings: [], exact: undefined };
    for (const [i, time] of targets.entries()) alone.push(...await readThumbnails(path, meta, [time], targets[i+1] ?? 20, size));
    // As if decoding were slow, so that every keyframe lookup is worth its process.
    const shared = await readThumbnails(path, { ...hinted, load: 1000 }, targets, 20, size);
    assert.deepEqual(shared.map(f => f.timestamp), alone.map(f => f.timestamp), name);
    shared.forEach((f, i) => assert.ok(f.data.equals(alone[i].data), `${name} ${f.timestamp}`));
  }
});

test("one-frame seeks use an exact MP4 keyframe only when its decoded time agrees", async t => {
  const frame = { ...window, start: 2, end: 2.5, fps: 2 };
  const path = fixture(t, "keys.mp4");
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=96x64:r=8:d=5", "-c:v", "mpeg4", "-g", "8", path]);
  const meta = await probeVideo(path, undefined, [1.998]);
  const key = videoClock(meta).boundary(frame.start);
  assert.equal(meta.exact?.key, key);
  assert.ok(meta.landings.every(l => l.key !== key));
  const reference = await readFrames(path, { ...meta, landings: [], exact: undefined }, frame);
  assert.deepEqual(reference.map(f => f.timestamp), [2]);
  assert.deepEqual(await readFrames(path, { ...meta, load: 1000 }, frame), reference);
  // This bad hint seeks beyond the target. Retry with the usual guarded landing.
  assert.deepEqual(await readFrames(path, { ...meta, load: 1000, exact: { seek: 4, key } }, frame), reference);
  const mkv = fixture(t, "keys.mkv");
  ffmpeg(["-i", path, "-c", "copy", mkv]);
  assert.equal((await probeVideo(mkv, undefined, [1.998])).exact, undefined);
});

for (const vfr of [false, true]) {
  test(`sparse ${vfr ? "VFR Matroska" : "CFR MP4"} seeks preserve dense interior half-ticks and strict starts`, async t => {
    const path = fixture(t, vfr ? "phase.mkv" : "phase.mp4");
    ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=96x64:r=8:d=22",
      ...(vfr ? ["-vf", "select='not(eq(mod(n,7),3))'", "-output_ts_offset", "5"] : []),
      "-fps_mode", "passthrough", "-c:v", "mpeg4", "-g", "8", path]);
    const meta = await probeVideo(path);
    // Start 0.3 source ticks after a frame. Only the first target must skip it.
    const [num, den] = meta.timeBase.split("/").map(Number);
    const start = 1 + 0.3 * num / den;
    for (const [span, fps] of [[15, 0.8], [20, 0.5]]) {
      const opts = { ...window, start, end: start + span, fps };
      const dense = await readFrames(path, meta, { ...opts, fps: 2 * fps });
      const sparse = await readFrames(path, meta, opts);
      assert.equal(sparse.length, span * fps);
      assert.equal(sparse[0].timestamp, 1.125);
      assert.equal(sparse[2].timestamp, 1 + 2 / fps);
      assert.deepEqual(sparse, dense.filter((_, i) => i % 2 === 0));
    }
  });
}

test("sparse workers share one cumulative byte budget", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x640", "-framerate", "1/8", "-i", "pipe:0",
    "-vf", "loop=9:1:0", "-c:v", "ffv1", "-g", "1", path], randomBytes(640 * 640 * 3));
  const meta = await probeVideo(path);
  await assert.rejects(readFrames(path, meta, { ...window, end: 80, fps: 1/8 }), /too large/);
});

test("negative presentation origin keeps delayed video on the audio timeline", async t => {
  const path = fixture(t);
  ffmpeg(["-itsoffset", "-0.5", "-f", "lavfi", "-i", "anullsrc=r=16000:d=6",
    "-f", "lavfi", "-i", "color=blue:s=64x32:r=4:d=6", "-map", "0:a", "-map", "1:v",
    "-c:a", "pcm_s16le", "-c:v", "ffv1", "-avoid_negative_ts", "disabled", path]);
  const meta = await probeVideo(path);
  assert.equal(meta.origin, -0.5);
  assert.equal(meta.duration, 6.5);
  assert.equal(meta.audioStreams, 1);
  assert.equal(meta.streamIndex, 1);
  assert.deepEqual((await readFrames(path, meta, window)).map(f => f.timestamp), [0.5, 0.75]);
  const late = await readFrames(path, meta, { ...window, start: 5.9, end: 6.5 });
  assert.deepEqual(late.map(f => f.timestamp), [6, 6.25]);
});

test("anamorphic display pixels agree with the reported width and crop", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "lavfi", "-i", "color=red:s=64x32:r=1:d=1,drawbox=x=32:w=32:h=32:color=blue:t=fill,setsar=2",
    "-c:v", "ffv1", path]);
  const meta = await probeVideo(path);
  assert.equal(meta.width, 128);
  const frames = await readFrames(path, meta, { ...window, crop: { x: 90, y: 0, width: 32, height: 32 } });
  checkImage(frames[0].jpeg, 32, 32, blue);
});

test("rotate before display-space crop; preserve odd dimensions without upscaling", async t => {
  const path = fixture(t, "rotated.mp4"), plain = path + ".mp4";
  ffmpeg(["-f", "lavfi", "-i", "color=red:s=96x48:r=2:d=1,drawbox=x=48:w=48:h=48:color=blue:t=fill", "-c:v", "mpeg4", plain]);
  ffmpeg(["-display_rotation:v:0", "90", "-i", plain, "-c", "copy", path]);
  const meta = await probeVideo(path);
  assert.deepEqual([meta.width, meta.height, meta.rotation], [48, 96, 90]);
  for (const [i, color] of [blue, red].entries()) {
    const crop = { x: 3, y: i * 48 + 1, width: 41, height: 45 };
    const frames = await readFrames(path, meta, { ...window, fps: 1, crop });
    assert.equal(frames.length, 1);
    checkImage(frames[0].jpeg, 41, 45, color);
  }
  await assert.rejects(readFrames(path, meta, { ...window, crop: { x: 47, y: 0, width: 2, height: 10 } }), /crop/);
});

test("24 fps on a millisecond clock keeps rounded-down frames without crossing either boundary", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "lavfi", "-i", "color=red:s=64x32:r=24:d=7", "-vf", "drawbox=color=blue:t=fill:enable='eq(n,128)'",
    "-c:v", "ffv1", path]);
  const meta = await probeVideo(path);
  const opts = { ...window, start: 5, end: 6.3, fps: 24 };
  const frames = await readFrames(path, meta, opts);
  assert.deepEqual(frames.map(f => f.timestamp), Array.from({ length: 32 }, (_, i) => 5 + Math.round(i * 1000 / 24) / 1000));
  checkImage(frames[8].jpeg, 64, 32, blue);
  const edge = await readFrames(path, meta, { ...opts, start: 5.3331, end: 5.417 });
  assert.deepEqual(edge.map(f => f.timestamp), [5.375]);
});

test("fractional frame rates and B-frames retain presentation ticks at adjacent boundaries", async t => {
  const path = fixture(t, "b-frames.mp4");
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=64x32:r=30000/1001:d=5", "-c:v", "mpeg4", "-bf", "2", "-g", "30", path]);
  const meta = await probeVideo(path);
  const time = (n: number) => n * 1001 / 30000;
  const opts = { ...window, start: time(90), end: time(96), fps: 30000 / 1001 };
  const frames = await readFrames(path, meta, opts);
  assert.deepEqual(frames.map(f => f.timestamp), [90, 91, 92, 93, 94, 95].map(time));
  const next = await readFrames(path, meta, { ...opts, start: opts.end, end: time(97) });
  assert.deepEqual(next.map(f => f.timestamp), [time(96)]);
});

test("reading at the source rate returns every frame from any start", async t => {
  // AVI's 1/25 clock and Matroska's rounded milliseconds each made a target grid lose one.
  for (const [name, rate, codec] of [["a.avi", 25, "mpeg4"], ["b.mkv", 24, "ffv1"]] as const) {
    const path = fixture(t, name);
    ffmpeg(["-f", "lavfi", "-i", `testsrc2=s=32x32:r=${rate}:d=3`, "-c:v", codec, path]);
    const meta = await probeVideo(path);
    const all = Array.from({ length: 3 * rate }, (_, i) => Math.round(i * 1000 / rate) / 1000);
    for (const offset of [0.0004, 0.01, 0.0204, 0.03, 0.0396]) {
      const start = 1 + offset, end = start + 3 / rate;
      const frames = await readFrames(path, meta, { ...window, start, end, fps: rate });
      assert.deepEqual(frames.map(f => +f.timestamp.toFixed(3)), all.filter(p => p >= start && p < end), `${name} from ${start}`);
    }
  }
});

test("JPEG and RGB colors are right for tagged BT.709, untagged HD and HDR", async t => {
  // Limited-range BT.709 green, then the BT.2020 HLG and PQ codes for an SDR-white patch.
  const cases = [
    ["1280x720", "yuv420p", [139, 60, 48], "colorspace=bt709", [0, 200, 0]],
    ["1280x720", "yuv420p", [139, 60, 48], "colorspace=unknown", [0, 200, 0]],
    ["640x480", "yuv420p", [81, 90, 240], "colorspace=unknown", [254, 0, 0]],
    ["640x480", "yuv420p10le", [721, 512, 512], "colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67", [243, 243, 243]],
    ["640x480", "yuv420p10le", [573, 512, 512], "colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084", [243, 243, 243]],
    // An ordinary bright color must not be dimmed to make room for highlights.
    ["640x480", "yuv420p10le", [463, 481, 553], "colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084", [230, 120, 100]],
  ] as const;
  for (const [size, format, [y, u, v], tags, rgb] of cases) {
    const path = fixture(t), [width, height] = size.split("x").map(Number);
    ffmpeg(["-f", "lavfi", "-i", `color=s=${size}:r=2:d=1,format=${format},geq=lum=${y}:cb=${u}:cr=${v},setparams=range=tv:${tags}`, "-c:v", "ffv1", path]);
    const meta = await probeVideo(path);
    const [frame] = await readFrames(path, meta, { ...window, fps: 1, maxEdge: 64 });
    checkImage(frame.jpeg, 64, Math.round(64 * height / width), [...rgb]);
    const [tile] = await readThumbnails(path, meta, [0], 1, { width: 16, height: 16 });
    assert.ok(rgb.every((value, i) => Math.abs(tile.data[i] - value) < 8), `${tags}: expected ${rgb}, got ${[...tile.data.subarray(0, 3)]}`);
  }
});

test("containers without a keyframe index still return the exact frame from inside a long GOP", async t => {
  const reference = fixture(t, "clip.mkv");
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=30", "-c:v", "mpeg2video", "-g", "150", "-bf", "2", "-sc_threshold", "1000000000", reference]);
  const expected = await readThumbnails(reference, await probeVideo(reference), [3.02, 14, 22.5], 30, { width: 64, height: 48 });
  for (const name of ["clip.ts", "clip.mpg", "clip.flv", "clip.gif", "clip.wmv"]) {
    const path = fixture(t, name);
    const encode = /ts|mpg/.test(name) ? ["-c", "copy"] : ["-g", "150"];
    ffmpeg(["-i", reference, ...encode, path]);
    const meta = await probeVideo(path);
    const frames = await readThumbnails(path, meta, [3.02, 14, 22.5], 30, { width: 64, height: 48 });
    assert.deepEqual(frames.map(f => +f.timestamp.toFixed(1)), expected.map(f => +f.timestamp.toFixed(1)), name);
    if (encode[0] === "-c") frames.forEach((f, i) => assert.ok(f.data.equals(expected[i].data), `${name} ${i}`));
  }
});

test("interlaced motion is deinterlaced without moving timestamps", async t => {
  const path = fixture(t, "interlaced.ts");
  ffmpeg(["-f", "lavfi", "-i", "color=black:s=320x240:r=50:d=2", "-f", "lavfi", "-i", "color=white:s=40x240:r=50:d=2",
    "-filter_complex", "overlay=x='mod(n*12,280)',format=yuv420p,interlace=scan=tff:lowpass=0", "-c:v", "mpeg2video", "-flags", "+ilme+ildct", "-q:v", "2", path]);
  const meta = await probeVideo(path);
  const [frame] = await readThumbnails(path, meta, [1.05], 2, { width: 320, height: 240 });
  const packets = execFileSync("ffprobe", ["-v", "error", "-show_entries", "packet=pts", "-of", "csv=p=0", path]).toString().match(/\d+/g)!.map(Number);
  assert.ok(packets.some(pts => Math.abs((pts - 90_000 * meta.origin) / 90_000 - frame.timestamp) < 1e-6));
  // Woven fields put the bar 12 pixels apart on alternate lines.
  let combed = 0;
  for (let y = 100; y < 140; y += 2) for (let x = 0; x < 320; x++) {
    if (Math.abs(frame.data[3 * (y * 320 + x)] - frame.data[3 * ((y + 1) * 320 + x)]) > 100) combed++;
  }
  assert.ok(combed < 40, `${combed} combed pixels`);
});

test("cut-off files and mid-stream size changes still return their good frames", async t => {
  const path = fixture(t, "cut.avi");
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=4", "-c:v", "mjpeg", path]);
  writeFileSync(path, readFileSync(path).subarray(0, 60_000));
  const cut = await probeVideo(path);
  const times = (await readFrames(path, cut, { ...window, end: cut.duration! })).map(f => f.timestamp);
  assert.ok(times.length > 5 && times.every((time, i) => Math.abs(time - i / 10) < 1e-6), `${times}`);
  const resized = fixture(t, "resized.ts");
  for (const [i, size] of ["64x48", "128x96"].entries()) {
    ffmpeg(["-f", "lavfi", "-i", `color=${i ? "blue" : "red"}:s=${size}:r=10:d=1`, "-c:v", "mpeg2video", "-output_ts_offset", String(i), "-f", "mpegts", `${resized}.${i}`]);
  }
  writeFileSync(resized, Buffer.concat([0, 1].map(i => readFileSync(`${resized}.${i}`))));
  const frames = await readFrames(resized, await probeVideo(resized), { ...window, end: 2, fps: 5 });
  assert.equal(frames.length, 10);
  checkImage(frames[1].jpeg, 64, 48, [254, 0, 0]);
  checkImage(frames[8].jpeg, 64, 48, [0, 0, 254]);
});

test("over-budget output is rejected, never truncated or silently downscaled", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x640", "-framerate", "25", "-i", "pipe:0",
    "-vf", "loop=15:1:0", "-c:v", "ffv1", path], randomBytes(640 * 640 * 3));
  const meta = await probeVideo(path);
  await assert.rejects(readFrames(path, meta, { ...window, fps: 25 }), /too large; reduce/);
  await assert.rejects(readFrames(path, meta, { ...window, fps: 97 }), /budget/);
});

test("attached album art is not a video stream", async t => {
  const path = fixture(t, "cover.mp4");
  ffmpeg(["-f", "lavfi", "-i", "anullsrc=d=1", "-f", "lavfi", "-i", "color=red:s=64x32:r=1:d=1",
    "-c:a", "aac", "-c:v", "mjpeg", "-disposition:v", "attached_pic", path]);
  await assert.rejects(probeVideo(path), /No playable video/);
});

test("a pool deadline reports a timeout, not user cancellation", async t => {
  const deadline = new AbortController();
  t.mock.method(AbortSignal, "timeout", () => deadline.signal);
  const read = videoPool(1, 1, undefined, (_, stop) => runVideoTool("ffmpeg", ["-version"], stop));
  deadline.abort(new DOMException("expired", "TimeoutError"));
  await assert.rejects(read, /Video decode timed out/);
});

test("reject playlists and redact decoder errors, including abort reasons", async t => {
  const path = fixture(t, "private name.mp4");
  const video = join(dirname(path), "clip.mkv");
  ffmpeg(["-f", "lavfi", "-i", "color=red:s=64x32:d=1", "-c:v", "ffv1", video]);
  writeFileSync(path, "ffconcat version 1.0\nfile clip.mkv\n");
  await assert.rejects(probeVideo(path), /^Error: Cannot probe video; expected MP4\/MOV, Matroska\/WebM, AVI, /);
  const meta = await probeVideo(video);
  await assert.rejects(readFrames(path, meta, window), /^Error: Cannot decode video frames \(requires FFmpeg 6\+\)$/);
  const controller = new AbortController();
  const read = readFrames(video, meta, window, controller.signal);
  controller.abort(new Error(path));
  await assert.rejects(read, { name: "AbortError", message: "Video read cancelled" });
  await assert.rejects(probeVideo(video, controller.signal), { name: "AbortError", message: "Video read cancelled" });
});

test("keyframe reads keep every keyframe at its own time when there are B-frames", async t => {
  const path = fixture(t, "bframes.mp4"), times = Array.from({ length: 10 }, (_, i) => i * 3);
  ffmpeg(["-f", "lavfi", "-i", "testsrc2=s=160x90:r=10:d=30", "-c:v", "mpeg2video", "-bf", "2", "-g", "30", "-sc_threshold", "1000000000", path]);
  const frames = await readKeyframes(path, await probeVideo(path), times, times.length, 30, { maxEdge: 160 });
  assert.deepEqual(frames.map(f => +f.timestamp.toFixed(3)), times);
});
