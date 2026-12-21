import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash, randomBytes } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { test, type TestContext } from "node:test";
import { probeVideo, readFrames, readSparseJpegs, readThumbnails, runVideoTool, videoPool, videoWorkers } from "../src/video-frames.ts";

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

test("over-budget output is rejected, never truncated or silently downscaled", async t => {
  const path = fixture(t);
  ffmpeg(["-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x640", "-framerate", "25", "-i", "pipe:0",
    "-vf", "loop=15:1:0", "-c:v", "ffv1", path], randomBytes(640 * 640 * 3));
  const meta = await probeVideo(path);
  await assert.rejects(readFrames(path, meta, { ...window, fps: 25 }), /too large; reduce/);
  await assert.rejects(readFrames(path, meta, { ...window, fps: 33 }), /budget/);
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
  await assert.rejects(probeVideo(path), /^Error: Cannot probe video; expected MP4\/MOV, Matroska\/WebM or AVI$/);
  const meta = await probeVideo(video);
  await assert.rejects(readFrames(path, meta, window), /^Error: Cannot decode video frames \(requires FFmpeg 6\+\)$/);
  const controller = new AbortController();
  const read = readFrames(video, meta, window, controller.signal);
  controller.abort(new Error(path));
  await assert.rejects(read, { name: "AbortError", message: "Video read cancelled" });
  await assert.rejects(probeVideo(video, controller.signal), { name: "AbortError", message: "Video read cancelled" });
});
