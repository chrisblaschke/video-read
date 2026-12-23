// Time several reads made in one response, through the Pi extension, the way Pi runs them.
// node --experimental-strip-types bench/perf/batch.mjs CHECKOUT MEDIA [RUNS]
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [checkout, media, runs = 5] = process.argv.slice(2);
const { default: register } = await import(resolve(checkout, "src/index.ts"));
const model = { id: "claude-opus-5-6", provider: "anthropic", api: "anthropic-messages", baseUrl: "https://api.anthropic.com", input: ["text", "image"], contextWindow: 1e6 };
const short = ["color_bt709.mp4", "impact_hall.mp4", "sync_late.mp4", "count_jacks.mp4", "count_hoop.mp4"];
const batches = {
	"five clips": short.map(file => ({ file, start: 0, end: 8, mode: "frames" })),
	"storyboard, text search, events": [{ file: "flash_toast.mp4", mode: "storyboard" }, { file: "flash_toast.mp4", kind: "text", query: "failed" }, { file: "flash_toast.mp4", mode: "events" }],
	"storyboard, speech outline": [{ file: "say_price.mp4", mode: "storyboard" }, { file: "say_price.mp4", kind: "speech", query: "*" }],
	"two halves of the sound": [{ file: "say_price.mp4", mode: "audio", start: 0, end: 210 }, { file: "say_price.mp4", mode: "audio", start: 210, end: 420 }],
};
for (const [name, calls] of Object.entries(batches)) {
	const times = [];
	for (let i = 0; i < runs; i++) {
		const cache = process.env.TMPDIR = mkdtempSync(join(tmpdir(), "batch-")); // a cold cache each time
		let tool;
		const hooks = {};
		register({ registerTool: t => { tool = t; }, on: (event, f) => { hooks[event] = f; } });
		const run = (args, k) => tool.execute(String(k), args, undefined, undefined, { cwd: resolve(media), model });
		const began = performance.now();
		if (tool.executionMode === "sequential") for (const [k, args] of calls.entries()) {
			await run(args, k);
			hooks.message_end({ message: { role: "assistant", stopReason: "toolUse" } });
		} else await Promise.all(calls.map(run));
		times.push((performance.now() - began) / 1000);
		process.env.TMPDIR = resolve(cache, "..");
		rmSync(cache, { recursive: true, force: true });
	}
	times.sort((a, b) => a - b);
	console.log(`${name}: median ${times[runs >> 1].toFixed(2)} s (${times[0].toFixed(2)}-${times.at(-1).toFixed(2)}), ${runs} runs`);
}
