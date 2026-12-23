// Runs one case's calls in order against one checkout and prints what came back and how long it took.
// Usage: node worker.ts CHECKOUT CASE_JSON [SAVE_DIR]. Started by perf.py, which owns the cache folder.
import { createHash } from "node:crypto";
import { mkdirSync, statSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const [root, json, save] = process.argv.slice(2);
const { file, calls, text = false } = JSON.parse(json);
const hash = (data: string) => createHash("sha256").update(data, "base64").digest("hex").slice(0, 16);
const begun = performance.now();
const { videoReader } = await import(join(root, "src/video-read.ts"));
const { audioText } = text ? await import(join(root, "src/audio-text.ts")) : {} as any;
const loaded = performance.now() - begun;
const read = videoReader(), { dev, ino, size, mtimeMs } = statSync(file), out = [];
for (const [n, args] of calls.entries()) {
	const t = performance.now();
	let result: any, error: string | undefined;
	try {
		result = await read(file, [dev, ino, size, mtimeMs].join(":"), { file, ...args }, undefined, { rawAudio: !text });
		// What a model that can't hear waits for as well.
		if (text && result.blocks) result.receipt += "\n" + await audioText(file, args.stream ?? 0, result.blocks);
	} catch (e: any) { error = e.message; }
	const ms = performance.now() - t, media: object[] = [];
	const keep = (name: string, data: string) => { if (save) { mkdirSync(save, { recursive: true }); writeFileSync(join(save, `${n}-${name}`), data, "base64"); } };
	for (const [b, block] of (result?.blocks ?? []).entries()) {
		if (block.sheet) { media.push({ sheet: hash(block.sheet), bytes: block.sheet.length }); keep(`${b}-sheet.jpg`, block.sheet); }
		for (const f of block.frames) { media.push({ frame: f.timestamp, sha: hash(f.jpeg), bytes: f.jpeg.length }); keep(`${b}-${f.timestamp.toFixed(3)}.jpg`, f.jpeg); }
		if (block.audio) { media.push({ audio: block.audio.spans, sha: hash(block.audio.ogg), bytes: block.audio.ogg.length }); keep(`${b}.ogg`, block.audio.ogg); }
	}
	out.push({ ms, error: error ?? null, receipt: result?.receipt ?? null, media });
}
process.stdout.write(JSON.stringify({ loaded, calls: out }));
