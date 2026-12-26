import assert from "node:assert/strict";
import { ChildProcess, execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { videoReader } from "../src/video-read.ts";
import { probeVideo } from "../src/video-frames.ts";
import { analyzeAudioEvents, analyzePacketStats, briefChanges, packetScan } from "../src/video-events.ts";

async function fixture(t: TestContext, video: string, input?: Buffer) {
  const dir = mkdtempSync(join(tmpdir(), "pi-events-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "private.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", video,
    ...(input ? ["-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-c:a", "pcm_s16le"] : []),
    "-output_ts_offset", "2", "-c:v", "ffv1", "-g", "1", path], { input, timeout: 10000 });
  return { path, meta: await probeVideo(path) };
}

function pulses(seconds: number, stamps: number[]) {
  const pcm = Buffer.alloc(seconds * 16000 * 2);
  for (const t of stamps) for (let i = 0; i < 160; i++) {
    pcm.writeInt16LE(Math.round(26000 * Math.sin(i*Math.PI/4)), (Math.round(t*16000) + i)*2);
  }
  return pcm;
}

test("packet timeline uses source seconds, excludes partial troughs, enforces spacing and finds bursts", async t => {
  const { path, meta } = await fixture(t, "testsrc2=s=160x96:r=5:d=8,drawbox=color=black:t=fill:enable='not(between(t,3,4.9))'");
  const stats = await analyzePacketStats(path, meta, { start: 1, end: 7.2, minSpacing: 3 });
  assert.deepEqual(stats.timeline.map(s => s.packets), [5,5,5,5,5,5,1]);
  assert.ok([3,4].includes(stats.highMotionWindows[0].start));
  assert.ok(stats.highMotionWindows[0].bytes > 5 * stats.lowMotionWindows[0].bytes);
  assert.ok(stats.lowMotionWindows.every(s => s.start !== 7));
  for (const list of [stats.lowMotionWindows, stats.highMotionWindows]) {
    assert.ok(list.length > 1);
    assert.ok(list.every((s,i) => list.slice(i+1).every(other => Math.abs(other.start-s.start) >= 3)));
  }
});

test("video-only has no audio map", async t => {
  const { path, meta } = await fixture(t, "color=black:s=96x54:r=4:d=2,drawbox=color=white:t=fill:enable='eq(n,3)'");
  assert.deepEqual(await analyzeAudioEvents(path, meta), { events: [], silence: [] });
});

test("PCM impulse times, spectral flux, silence and strict interval end survive an offset seek", async t => {
  const { path, meta } = await fixture(t, "color=black:s=32x32:r=4:d=5", pulses(5, [.4,1.5,2.342,4]));
  const { events, silence } = await analyzeAudioEvents(path, meta, { start: 1, end: 4 });
  assert.equal(events.length, 2);
  for (const [i,expected] of [1.5,2.342].entries()) {
    assert.ok(Math.abs(events[i].time - expected) <= .005);
    assert.ok(events[i].score > .3 && events[i].flux > .3);
  }
  assert.deepEqual(silence, [{ start: 1, end: 1.5 }, { start: 1.51, end: 2.34 }, { start: 2.36, end: 4 }]);
});

test("dense recovers rapid doublets but suppresses <=50 ms pairs and an 80 ms echo below 35% of the strike", async t => {
  const pcm = pulses(4.5, [.5, .58, 1.5, 1.65, 2.5, 2.58, 3.5, 3.545]);
  for (let i = 2580 * 16 * 2; i < 2590 * 16 * 2; i += 2)
    pcm.writeInt16LE(Math.round(pcm.readInt16LE(i) * .32), i);
  const { path, meta } = await fixture(t, "color=black:s=32x32:r=4:d=4.5", pcm);
  const stock = await analyzeAudioEvents(path, meta);
  assert.deepEqual(await analyzeAudioEvents(path, meta, { dense: false }), stock);
  assert.equal(stock.events.length, 4);
  const dense = await analyzeAudioEvents(path, meta, { dense: true });
  assert.deepEqual(dense.events.map(e => e.time), [.5, .58, 1.5, 1.65, 2.5, 3.5]);
  assert.deepEqual(dense.silence, stock.silence);
});

test("an onset on a two-minute chunk boundary is detected once, without splitting silence or shifting later peaks", async t => {
  const { path, meta } = await fixture(t, "color=black:s=32x32:r=1:d=122", pulses(122, [120,121.236]));
  const { events, silence } = await analyzeAudioEvents(path, meta);
  assert.deepEqual(events.map(e => Math.round(e.time * 1000)), [120000,121236]);
  assert.deepEqual(silence[0], { start: 0, end: 120 });
  assert.deepEqual(silence.at(-1), { start: 121.25, end: 122 });
});

test("invalid budgets and private cancellation reasons are rejected before decode", async t => {
  const { path, meta } = await fixture(t, "color=black:s=32x32:r=1:d=1", pulses(1, []));
  await assert.rejects(analyzeAudioEvents(path, meta, { end: 7201 }), /two hours/);
  await assert.rejects(analyzePacketStats(path, meta, { minSpacing: -1 }), /spacing/);
  const signal = AbortSignal.abort(new Error(path));
  for (const analyze of [analyzeAudioEvents, analyzePacketStats]) {
    await assert.rejects(analyze(path, meta, {}, signal), { name: "AbortError", message: "Video read cancelled" });
  }
});

async function clip(t: TestContext, args: string[]) {
  const dir = mkdtempSync(join(tmpdir(), "pi-events-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "clip.mkv");
  execFileSync("ffmpeg", ["-v", "error", ...args, path], { timeout: 20000 });
  return { path, meta: await probeVideo(path) };
}

test("a window finds the same onsets as the whole file, up to both edges", async t => {
  const { path, meta } = await clip(t, ["-f", "lavfi", "-i", "color=s=32x32:r=4:d=6", "-f", "lavfi", "-i",
    "aevalsrc='0.8*sin(1600*PI*t)*between(mod(t,1),0.008,0.03)':s=16000:d=6", "-c:v", "ffv1", "-c:a", "pcm_s16le"]);
  const whole = (await analyzeAudioEvents(path, meta)).events.map(e => e.time);
  assert.ok(whole.length >= 5);
  for (const [start, end] of [[2, 4], [1, 3.012]]) {
    const { events } = await analyzeAudioEvents(path, meta, { start, end });
    assert.deepEqual(events.map(e => e.time), whole.filter(t => t >= start && t < end));
    assert.ok(events.some(e => e.time < start + 0.015));
  }
});

test("events show a one-frame flash between 5 Hz samples on both short and long reads", async t => {
  const { path } = await clip(t, ["-f", "lavfi", "-i",
    "color=black:s=320x180:r=25:d=64,drawbox=x=40:y=40:w=100:h=50:c=red:t=fill:enable='eq(n,125)'",
    "-c:v", "libx264", "-g", "250", "-sc_threshold", "0"]);
  const read = videoReader();
  for (const end of [10, 64]) {
    const result = await read(path, "id", { file: path, mode: "events", end });
    assert.match(result.receipt, end === 10 ? /sampled at ~25 fps/ : /large non-keyframes/);
    assert.ok(result.blocks?.some(b => b.frames.some(f => f.timestamp === 5)), result.receipt);
  }
});

test("a brief change in a still scene outranks periodic keyframes", async t => {
  const { path, meta } = await clip(t, ["-f", "lavfi", "-i",
    "mandelbrot=s=320x180:r=10:end_scale=0.3,trim=end_frame=1,loop=600:1:0,setpts=N/10/TB,drawbox=x=40:y=40:w=30:h=20:c=red:t=fill:enable='between(n,372,374)'",
    "-t", "60", "-c:v", "libx264", "-g", "20", "-preset", "veryfast"]);
  const { highMotionWindows } = await analyzePacketStats(path, meta, { limit: 12, minSpacing: 1 });
  assert.ok(highMotionWindows.some(w => w.start === 37), JSON.stringify(highMotionWindows.map(w => w.start)));
  assert.equal(highMotionWindows.length, 12);
});

test("an MP4's own index gives the same packets as reading the whole file", async t => {
  const { path } = await clip(t, ["-f", "lavfi", "-i", "testsrc2=s=160x96:r=25:d=6", "-c:v", "libx264", "-g", "40", "-preset", "veryfast"]);
  const copy = (name: string, ...args: string[]) => {
    const out = path.replace("clip.mkv", name);
    execFileSync("ffmpeg", ["-v", "error", "-y", ...args, "-c", "copy", out]);
    return out;
  };
  const whole = copy("whole.mp4", "-i", path);
  // The last two can't be answered from the index: a cut between two pictures, and fragments.
  for (const [file, indexed] of [[whole, true], [copy("front.mp4", "-itsoffset", "1.4", "-i", whole, "-movflags", "+faststart"), true],
    [copy("cut.mp4", "-ss", "2.51", "-i", whole), false], [copy("parts.mp4", "-i", whole, "-movflags", "frag_keyframe+empty_moov"), false]] as const) {
    const meta = await probeVideo(file), range = { start: 0, end: meta.duration! };
    const proto = ChildProcess.prototype as any, spawn = proto.spawn;
    let probes = 0;
    const mock = t.mock.method(proto, "spawn", function(this: ChildProcess, options: any) { probes++; return spawn.call(this, options); });
    const found = await packetScan(file, meta, range);
    mock.mock.restore();
    assert.equal(probes, indexed ? 0 : 1, file);
    const lines = execFileSync("ffprobe", ["-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,size,flags", "-of", "csv=p=0", file]).toString()
      .trim().split("\n").map(l => l.split(",")).filter(([pts, , flags]) => Number(pts) >= 0 && !flags.includes("D"));
    assert.equal(found.timeline.reduce((n, b) => n + b.packets, 0), lines.length);
    assert.equal(found.timeline.reduce((n, b) => n + b.bytes, 0), lines.reduce((n, l) => n + Number(l[1]), 0));
    const [num, den] = meta.timeBase.split("/").map(Number);
    const keys = lines.filter(l => l[2].startsWith("K")).map(l => Number(l[0]) * num / den - meta.origin);
    assert.ok(found.keys.length === keys.length && keys.every((k, i) => Math.abs(k - found.keys[i]) < 1e-6), String(found.keys));
  }
});

test("brief changes find what appears and vanishes, not a lasting change, in source seconds", async t => {
  const box = (x: number, when: string) => `drawbox=x=${x}:y=40:w=24:h=12:color=red:t=fill:enable='${when}'`;
  const { path, meta } = await fixture(t, `testsrc2=s=320x180:r=10:d=40,drawbox=color=gray:t=fill,${box(40, "between(t,20,20.9)")},${box(200, "gte(t,30)")}`);
  for (const start of [0, 7.3]) {
    const { changes, scannedTo } = await briefChanges(path, meta, { start });
    assert.equal(changes.length, 1);
    assert.ok(changes[0].time >= 20 && changes[0].time <= 21, String(changes[0].time));
    assert.ok(Math.abs(scannedTo - 40) < 0.3);
  }
  assert.deepEqual((await briefChanges(path, meta, { start: 21, end: 29 })).changes, []);
  await assert.rejects(briefChanges(path, meta, { start: 0 }, AbortSignal.abort()), { name: "AbortError" });
});

test("one-off changes of up to 7 s, long holds and unindexed starts all work", async t => {
  const box = (from: number, to: number) => `drawbox=x=40:y=40:w=60:h=30:color=red:t=fill:enable='between(t,${from},${to})'`;
  const gray = "testsrc2=s=320x180:r=10:d=90,drawbox=color=gray:t=fill";
  for (const length of [2, 3.5, 5, 7]) {
    const { path, meta } = await fixture(t, `${gray},${box(40, 40 + length)}`);
    const { changes } = await briefChanges(path, meta, {});
    assert.ok(changes.length && changes.every(c => c.time >= 39.9 && c.time <= 40.1 + length), `${length}: ${JSON.stringify(changes)}`);
  }
  const { path } = await fixture(t, `${gray},${box(12, 13)}`);
  const ts = path.replace(".mkv", ".ts");
  execFileSync("ffmpeg", ["-v", "error", "-i", path, "-c:v", "mpeg2video", "-g", "150", "-sc_threshold", "1000000000", ts]);
  const early = await briefChanges(ts, await probeVideo(ts), { start: 8, end: 40 });
  assert.ok(early.changes.length && Math.abs(early.changes[0].time - 12.5) < 0.8, JSON.stringify(early));
  // A picture held far past the end of the range must not overflow the buffer.
  const held = path.replace(".mkv", "-held.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-i", path, "-vf", "select='lt(t,5)+gte(t,89)'", "-fps_mode", "passthrough", "-c:v", "ffv1", held]);
  assert.deepEqual((await briefChanges(held, await probeVideo(held), { start: 0, end: 10 })).changes, []);
  const abort = new AbortController(), pending = briefChanges(path, await probeVideo(path), {}, abort.signal);
  setTimeout(() => abort.abort(new Error("/private/reason")), 30);
  await assert.rejects(pending, { name: "AbortError", message: "Video read cancelled" });
});

test("a light that blinks all the time is not a brief change, but a pop-up beside it is", async t => {
  const { path, meta } = await fixture(t, "testsrc2=s=320x180:r=10:d=120,drawbox=color=gray:t=fill,"
    + "drawbox=x=200:y=100:w=60:h=40:color=white:t=fill:enable='lt(mod(t,3),1)',drawbox=x=40:y=40:w=60:h=30:color=red:t=fill:enable='between(t,60.5,63)'");
  const { changes } = await briefChanges(path, meta, {});
  assert.ok(changes.length && changes.every(c => c.time >= 60 && c.time <= 63.5), JSON.stringify(changes));
});
