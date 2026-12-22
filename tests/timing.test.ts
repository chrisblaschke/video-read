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
	assert.match(await receipt(5, 6), /No new frame until after this window\. Start at 0 to see/);
	assert.match(await receipt(12, 21), /"framePTS":\[20\].*No new frame until 20 s\. Start at 10 to see/);
	assert.doesNotMatch(await receipt(10, 11), /No new frame/);
});
