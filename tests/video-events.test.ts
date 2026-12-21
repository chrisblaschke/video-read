import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { probeVideo } from "../src/video-frames.ts";
import { analyzeAudioEvents, analyzePacketStats } from "../src/video-events.ts";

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
