import assert from "node:assert/strict";
import { ChildProcess, execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { probeVideo } from "../src/video-frames.ts";
import { generateStoryboard, storyboardTimes } from "../src/video-storyboard.ts";

async function fixture(t: TestContext, size = "96x54", duration = 10, filter = "") {
  const dir = mkdtempSync(join(tmpdir(), "pi-storyboard-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "clip.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", `color=red:s=${size}:r=4:d=${duration}${filter}`,
    "-output_ts_offset", "3", "-c:v", "ffv1", "-g", "4", path], { timeout: 10000 });
  return { path, meta: await probeVideo(path) };
}

function decode(data: string) {
  return execFileSync("ffmpeg", ["-v", "error", "-i", "pipe:0", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
    { input: Buffer.from(data, "base64"), maxBuffer: 3 * 1024 * 1024, timeout: 10000 });
}

test("layout geometry, actual nonzero-origin PTS, dedicated high contrast strips and blank unused cells", async t => {
  const { path, meta } = await fixture(t);
  const opts = { start: 0.1, end: 3.1, samples: 3 };
  const full = await generateStoryboard(path, meta, opts);
  const small = await generateStoryboard(path, meta, { ...opts, maxBytes: full.totalBytes - 1 });
  for (const [result, w, h, strip] of [[full,256,160,22], [small,192,128,20]] as const) {
    assert.equal(result.totalMoments, 3);
    const [sheet] = result.sheets;
    assert.deepEqual([sheet.width, sheet.height], [4*w, 4*h]);
    assert.equal(sheet.mimeType, "image/jpeg");
    assert.equal(result.totalBytes, sheet.data.length);
    assert.deepEqual(sheet.tiles, [1,2,3].map(id => ({ id, pts: id - .75, timecode: `00:0${id-1}` })));
    const pixels = decode(sheet.data);
    assert.equal(pixels.length, sheet.width * sheet.height * 3);
    const pixel = (x: number, y: number) => [...pixels.subarray((y*sheet.width+x)*3, (y*sheet.width+x+1)*3)];
    const [r,g,b] = pixel(w/2, h-strip-3-Math.max(0, (h-strip-w*9/16)/2));
    assert.ok(r > 220 && g < 25 && b < 25, "video clear to bottom edge");
    let white = 0;
    for (let y = h-strip; y < h; y++) for (let x = 0; x < w; x++) if (pixel(x,y).every(v => v > 220)) white++;
    assert.ok(white > 300 && white < w*strip/2, `white glyph pixels: ${white}`);
    assert.ok(pixel(5, h-5).every(v => v < 16));
    assert.ok(pixel(w/2, h+h/2).every(v => v < 16));
  }
});

test("portrait sheets preserve aspect fit and hour timestamps across sheets", async t => {
  const { path, meta } = await fixture(t, "48x96", 3900);
  const opts = { start: 3852, end: 3869, samples: 17 };
  const full = await generateStoryboard(path, meta, opts);
  const small = await generateStoryboard(path, meta, { ...opts, maxBytes: full.totalBytes - 1 });
  for (const [result, width, height] of [[full,640,1024], [small,512,896]] as const) {
    assert.equal(result.sheets.length, 2);
    const sheet = result.sheets[0];
    assert.deepEqual([sheet.width,sheet.height], [width,height]);
    assert.deepEqual(sheet.tiles[0], { id: 1, pts: 3852, timecode: "1:04:12" });
    assert.deepEqual(result.sheets[1].tiles, [{ id: 17, pts: 3868, timecode: "1:04:28" }]);
    const pixels = decode(sheet.data);
    assert.ok(pixels[width*3*100] < 20 && pixels[width*3*100+3*width/8] > 220);
  }
});

test("uniform samples select exact source PTS and deduplicate repeated frames", async t => {
  const { path, meta } = await fixture(t);
  const board = await generateStoryboard(path, meta, { start: 1, end: 9, samples: 5 });
  assert.equal(board.sampling, "uniform");
  assert.deepEqual(board.sheets[0].tiles.map(t => t.pts), [1, 2.75, 4.25, 6, 7.5]);
  const dense = await generateStoryboard(path, meta, { samples: 8, start: 0.01, end: 0.5 });
  assert.deepEqual(dense.sheets[0].tiles, [{ id: 1, pts: 0.25, timecode: "00:00" }]);
});

test("scene sampling finds a one-frame clue on the source clock after a fractional seek", async t => {
  const { path, meta } = await fixture(t, "96x54", 18, ",drawbox=c=white:t=fill:enable='eq(n,24)'");
  const opts = { start: 1.125, end: 17.125, samples: 5 };
  const stock = await generateStoryboard(path, meta, opts);
  assert.equal(stock.sampling, "uniform");
  assert.ok(!stock.sheets[0].tiles.some(t => t.pts === 6));
  const board = await generateStoryboard(path, meta, { ...opts, scene: true });
  assert.equal(board.sampling, "scene");
  const [sheet] = board.sheets;
  assert.deepEqual(sheet.tiles.map(t => t.pts), [1.25, 5.25, 6, 9.25, 13.25]);
  assert.ok(decode(sheet.data)[(70 * sheet.width + 2 * 256 + 128) * 3 + 1] > 220);
});

test("scene sampling scales spacing on short spans and falls back on scan timeout", async t => {
  const shortPlan = storyboardTimes(0, 30, 48, [13.8], { minSpacingSec: 0.5 });
  assert.equal(shortPlan.sampling, "hybrid");
  assert.ok(shortPlan.targets.includes(13.8));
  const { path, meta } = await fixture(t, "96x54", 18, ",drawbox=c=white:t=fill:enable='eq(n,24)'");
  const opts = { start: 1.125, end: 17.125, samples: 5 };
  const stock = await generateStoryboard(path, meta, opts);
  const timeout = AbortSignal.timeout;
  let timedOut = 0;
  t.mock.method(AbortSignal, "timeout", (ms: number) => {
    if (ms === 15_000) { timedOut++; return AbortSignal.abort(new DOMException("Timed out", "TimeoutError")); }
    return timeout.call(AbortSignal, ms);
  });
  const fallback = await generateStoryboard(path, meta, { ...opts, scene: true });
  assert.equal(timedOut, 1);
  assert.equal(fallback.sampling, "uniform");
  assert.deepEqual(fallback.sheets[0].tiles, stock.sheets[0].tiles);
});

test("scene sampling falls back to the original uniform grid without cuts", async t => {
  const { path, meta } = await fixture(t);
  const opts = { start: 1, end: 9, samples: 5 };
  const stock = await generateStoryboard(path, meta, opts);
  for (const scene of [false, true]) {
    const board = await generateStoryboard(path, meta, { ...opts, scene });
    assert.equal(board.sampling, "uniform");
    assert.deepEqual(board.sheets[0].tiles, stock.sheets[0].tiles);
  }
});

test("hybrid keeps 80% uniform, rejects close cues, and spreads spare slots without duplicates", () => {
  const { targets, sampling } = storyboardTimes(10, 810, 100, [9, 10, 13.49, 13.5, 13.6, 14, 427, 625, 810, NaN]);
  assert.equal(sampling, "hybrid");
  assert.equal(targets.length, 100);
  assert.ok(targets.includes(13.5) && targets.includes(625));
  for (const t of [13.49, 13.6, 14, 427]) assert.ok(!targets.includes(t));
  assert.ok(targets.every((t,i) => t >= 10 && t < 810 && (!i || t - targets[i-1] >= 3.5)));
  for (let i = 0; i < 80; i++) assert.ok(targets.includes(10 + i * 10));
  for (let i = 0; i < 8; i++) assert.ok(targets.filter(t => t >= 10 + i*100 && t < 110 + i*100).length >= 11);
  for (const candidates of [[], [10, 10.1, 810]])
    assert.deepEqual(storyboardTimes(10, 810, 100, candidates), { sampling: "uniform", targets: Array.from({length: 100}, (_,i) => 10 + i*8) });
});

test("hybrid prioritizes spaced candidates in input order", () => {
  const { targets } = storyboardTimes(0, 10, 10, [10, 5, 8.1, 8.2, 1.1, 3, 4.5]);
  assert.deepEqual(targets, [0,1.25,2.5,3,3.75,5,6.25,7.5,8.1,8.75]);
});

test("failed scene scan retains packet peaks and troughs; packet failure restores the exact uniform grid", async t => {
  const { path } = await fixture(t);
  execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=96x54:r=2:d=1020", "-vf",
    "drawbox=c=black:t=fill:enable='eq(floor(t),49)',noise=alls=100:allf=t+u:enable='eq(floor(t),149)'", "-c:v", "ffv1", "-g", "1", path]);
  const meta = await probeVideo(path);
  const opts = { start: 0, end: 1020, samples: 64 };
  const board = await generateStoryboard(path, meta, opts);
  assert.equal(board.sampling, "hybrid");
  const pts = board.sheets.flatMap(s => s.tiles.map(t => t.pts));
  assert.ok(pts.includes(49.5) && pts.includes(149.5), String(pts));
  for (let i = 0; i < 51; i++) assert.ok(pts.includes(i * 20));
  const proto = ChildProcess.prototype as any, spawn = proto.spawn;
  let failures = 0, scans = 0, failPackets = false;
  t.mock.method(proto, "spawn", function(this: ChildProcess, options: any) {
    if (options.args.includes("-skip_frame")) {
      scans++;
      options.file = "missing-scene-scanner-for-test";
    } else if (failPackets && options.file === "ffprobe" && options.args.includes("packet=pts,size,flags")) {
      failures++;
      options.file = "missing-ffprobe-for-test";
    }
    return spawn.call(this, options);
  });
  const hybrid = await generateStoryboard(path, meta, { ...opts, scene: true });
  assert.equal(scans, 1);
  assert.equal(hybrid.sampling, "hybrid");
  assert.deepEqual(hybrid.sheets.flatMap(s => s.tiles.map(t => t.pts)), pts);
  failPackets = true;
  const fallback = await generateStoryboard(path, { ...meta }, opts); // The packets are remembered per recording.
  assert.equal(failures, 1);
  assert.equal(fallback.sampling, "uniform");
  assert.deepEqual(fallback.sheets.flatMap(s => s.tiles.map(t => t.pts)),
    Array.from({ length: 64 }, (_, i) => Math.ceil(i * 1020 / 64 * 2) / 2));
});

test("balanced falls back only on serialized byte overflow, retaining targets", async t => {
  const { path, meta } = await fixture(t);
  const opts = { start: 0, end: 8, samples: 16 };
  const full = await generateStoryboard(path, meta, opts);
  const exact = await generateStoryboard(path, meta, { ...opts, maxBytes: full.totalBytes });
  assert.equal(exact.layout, "balanced");
  assert.equal(exact.sheets[0].width, 1024);
  const smaller = await generateStoryboard(path, meta, { ...opts, maxBytes: full.totalBytes - 1 });
  assert.equal(smaller.layout, "economy");
  assert.equal(smaller.sheets[0].width, 768);
  assert.deepEqual(smaller.sheets[0].tiles, full.sheets[0].tiles);
  assert.ok(smaller.totalBytes < full.totalBytes);
});

test("sheet count, serialized bytes and cancellation are hard limits", async t => {
  const { path, meta } = await fixture(t);
  const opts = { start: 0, end: 10, samples: 16 };
  for (const invalid of [{ maxSheets: 9 }, { samples: 129 }, { samples: 17, maxSheets: 1 },
    { samples: 0 }, { start: -1 }, { end: NaN }, { end: 0 }, { samples: 1.5 }])
    await assert.rejects(generateStoryboard(path, meta, { ...opts, ...invalid }), /budget/);
  await assert.rejects(generateStoryboard(path, meta, { ...opts, maxBytes: 100 }), /byte budget/);
  for (const scene of [false, true]) {
    const abort = new AbortController();
    const pending = generateStoryboard(path, meta, { ...opts, scene }, abort.signal);
    abort.abort(new Error(path));
    await assert.rejects(pending, { name: "AbortError", message: "Video read cancelled" });
  }
});
