import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { printTime } from "../src/video-frames.ts";
import { videoReader } from "../src/video-read.ts";

function clip(t: TestContext, name: string, args: string[]) {
	const dir = mkdtempSync(join(tmpdir(), "video-timing-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, name);
	execFileSync("ffmpeg", ["-nostdin", "-v", "error", ...args, file]);
	return file;
}
const pts = (receipt: string) => JSON.parse(/"framePTS":(\[[^\]]*\])/.exec(receipt)![1]) as number[];

test("printed times never pass the frame and keep exact milliseconds", () => {
	for (let ms = 0; ms < 20_000; ms++) assert.equal(printTime(ms / 1000), ms / 1000);
	for (let n = 0; n < 20_000; n++) {
		const time = n / 24, printed = printTime(time);
		assert.ok(printed <= time + 1e-9 && time - printed < 0.001 + 1e-9, `${time} printed as ${printed}`);
	}
	assert.equal(printTime(1.0416666666666667), 1.041);
	assert.equal(printTime(12.39, 1), 12.3);
});

test("a frame can be read again from its printed time", async t => {
	const file = clip(t, "film.mp4", ["-f", "lavfi", "-i", "testsrc=s=64x64:r=24:d=2", "-c:v", "libx264"]);
	const read = videoReader();
	for (const time of pts((await read(file, "id", { file, start: 1, end: 1.5, fps: 24, mode: "frames" })).receipt))
		assert.equal(pts((await read(file, "id", { file, start: time, end: time + 0.08, fps: 24, mode: "frames" })).receipt)[0], time);
});

test("a window inside a held picture says when that picture appeared", async t => {
	// Slides at 0, 10, 20 s.
	const file = clip(t, "slides.mkv", ["-f", "lavfi", "-i", "testsrc=s=64x64:r=1/10:d=30", "-fps_mode", "passthrough", "-c:v", "libx264"]);
	const receipt = async (start: number, end: number) => (await videoReader()(file, "id", { file, start, end, mode: "frames" })).receipt;
	assert.match(await receipt(5, 6), /on screen at 5 s appeared at 0 s/);
	assert.match(await receipt(12, 21), /"framePTS":\[20\].*on screen at 12 s appeared at 10 s/);
	assert.doesNotMatch(await receipt(10, 11), /appeared at/);
});

test("a subsecond hold at the start is identified even if a later frame is attached", async t => {
	const file = clip(t, "pause.mp4", ["-f", "lavfi", "-i", "testsrc=s=64x64:r=25:d=4",
		"-vf", "select='not(between(n,26,39))'", "-fps_mode", "vfr", "-c:v", "libx264"]);
	const { receipt } = await videoReader()(file, "id", { file, start: 1.3, end: 1.8, mode: "frames" });
	assert.match(receipt, /"framePTS":\[1.6\].*on screen at 1.3 s appeared at 1 s/);
});

test("held pictures are found behind B-frames, and never before the start of the recording", async t => {
	// Slides at 0, 60, … 300 s with forced B-frames: 240 s is stored before 60, 120 and 180 s.
	const file = clip(t, "bframes.mp4", ["-f", "lavfi", "-i", "testsrc=s=64x64:r=1/60:d=360", "-fps_mode", "passthrough",
		"-c:v", "libx264", "-bf", "3", "-x264-params", "b-adapt=0:scenecut=0"]);
	for (const [start, held] of [[70, 60], [130, 120], [190, 180]])
		assert.match((await videoReader()(file, "id", { file, start, end: start + 1, mode: "frames" })).receipt, new RegExp(`appeared at ${held} s`));
	const late = clip(t, "late.mkv", ["-f", "lavfi", "-i", "sine=d=8", "-itsoffset", "5", "-f", "lavfi", "-i", "testsrc=s=64x64:r=10:d=2", "-c:v", "libx264"]);
	assert.doesNotMatch((await videoReader()(late, "id", { file: late, start: 0, end: 1, mode: "frames" })).receipt, /appeared at/);
});
