import assert from "node:assert/strict";
import { ChildProcess, execFileSync } from "node:child_process";
import {
	appendFileSync, copyFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync,
	symlinkSync, truncateSync, utimesSync, writeFileSync,
} from "node:fs";
import { syncBuiltinESMExports } from "node:module";
import os, { availableParallelism, homedir, tmpdir } from "node:os";
import { basename, delimiter, join } from "node:path";
import { test, type TestContext } from "node:test";
import { searchVideoSpeech, searchVideoText, sentences, similar, speechDigest } from "../src/video-search.ts";

// Isolate both backend discovery and cache state. Mock only inference: packet
// selection, the media demuxer and the data fed to each backend are real.
function sandbox(t: TestContext) {
	const dir = mkdtempSync(join(tmpdir(), "video-search-test-"));
	const old = { ...process.env };
	const env = { PATH: dir, HOME: dir, TMPDIR: dir, WHISPER_CLI: "", WHISPER_MODEL: "",
		VIDEO_READ_WHISPER_MODEL: join(dir, "model.bin"), VIDEO_READ_FASTER_WHISPER_PYTHON: join(dir, "python3"), VIDEO_READ_FASTER_WHISPER_MODEL: join(dir, "absent") };
	t.after(() => {
		for (const name of Object.keys(env)) {
			if (old[name] === undefined) delete process.env[name];
			else process.env[name] = old[name];
		}
		rmSync(dir, { recursive: true, force: true });
	});
	Object.assign(process.env, env);
	const file = join(dir, "sidecarsecret.mkv");
	const cache = join(dir, `video-read-cache-${process.getuid?.() ?? "user"}`);
	const mock = (name: string, body: string) => {
		rmSync(join(dir, name), { force: true }); // media() links the real FFmpeg here. Never write through it.
		writeFileSync(join(dir, name), `#!${process.execPath}\nconst fs = require('node:fs');\n${body}`, { mode: 0o700 });
	};
	function media(videoSeconds = 4, audioSeconds = 4) {
		for (const tool of ["ffprobe", "ffmpeg"]) {
			const path = (old.PATH ?? "").split(delimiter).map(p => join(p, tool)).find(existsSync);
			assert.ok(path, `Install ${tool} to run video search tests`);
			symlinkSync(path, join(dir, tool));
		}
		const captions = "1\n00:00:00,000 --> 00:00:03,000\nsidecarsecret\n";
		writeFileSync(join(dir, "sidecarsecret.srt"), captions);
		execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", `color=white:size=160x90:rate=10:duration=${videoSeconds}`,
			"-f", "lavfi", "-i", `anullsrc=r=8000:d=${audioSeconds}`, "-f", "lavfi", "-i", "sine=frequency=440:duration=4",
			"-f", "srt", "-i", "pipe:0", "-map", "0", "-map", "1", "-map", "2", "-map", "3", "-metadata", "title=sidecarsecret",
			"-metadata", "description=sidecarsecret", "-c:v", "ffv1", "-c:a", "pcm_s16le", "-c:s", "srt", file], { input: captions });
		writeFileSync(join(dir, "model.bin"), "test model");
	}
	return { dir, file, cache, mock, media };
}

const ocr = `
const pages = fs.readFileSync(0, "utf8").trimEnd().split("\\n").map(path => {
  const input = fs.readFileSync(path);
  if (input.readUInt16BE() !== 0xffd8 || input.readUInt16BE(input.length-2) !== 0xffd9 ||
      input.includes('sidecarsecret') || process.argv.join().includes('sidecarsecret') || path.includes("sidecarsecret")) process.exit(1);
  return 'Chapter Two   W-392 DB   R0LL1NG';
});
process.stdout.write(pages.join("\\f"));`;
const asr = `
const value = name => process.argv[process.argv.indexOf(name) + 1];
const wav = fs.readFileSync(value('-f'));
if (wav.toString('ascii', 0, 4) !== 'RIFF' || wav.readUInt16LE(22) !== 1 || wav.readUInt32LE(24) !== 16000 ||
    wav.readUInt16LE(34) !== 16 || wav.includes('sidecarsecret') || process.argv.join().includes('sidecarsecret')) process.exit(1);
const last = wav.subarray(500, 1500).some(Boolean) ? 'tone' : 'silence';
const row = (from, to, text) => ({ offsets: {from, to}, text });
fs.writeFileSync(value('-of')+'.json',JSON.stringify({transcription:[row(0,500,'The quick brown'),
    row(500,1000,'fox jumps'),row(1000,1800,'over the '+last),row(1800,2500,'final words')]}));`;

test("unavailable local backends give a structured result without triggering any download", async t => {
	const { file } = sandbox(t);
	for (const search of [searchVideoText, searchVideoSpeech]) {
		const result = await search({ file, query: "unused" });
		assert.equal(result.backend, "unavailable");
		assert.ok(result.unavailable);
		assert.deepEqual(result.hits, []);
		assert.equal(result.cached, false);
	}
});

test("input validation and abort precede backend discovery", async t => {
	const { file } = sandbox(t);
	const options = { file, query: "x" };
	for (const search of [searchVideoText, searchVideoSpeech]) {
		await assert.rejects(search({ ...options, start: 2, end: 2 }), /Invalid/);
		await assert.rejects(search({ ...options, end: Infinity }), /Invalid/);
		await assert.rejects(search({ ...options, limit: 0 }), /Invalid/);
		await assert.rejects(search({ ...options, signal: AbortSignal.abort() }), { name: "AbortError" });
	}
	await assert.rejects(searchVideoText({ ...options, maxCandidates: 1000 }), /Invalid/);
	await assert.rejects(searchVideoSpeech({ ...options, stream: -1 }), /Invalid/);
});

test("OCR reads only JPEGs, normalizes plate punctuation and confusables, deduplicates browse cards", async t => {
	const { file, mock, media, cache, dir } = sandbox(t);
	media();
	mock("tesseract", ocr);
	const options = { file, maxCandidates: 3, start: 0.5, end: 3.5 };
	const first = await searchVideoText({ ...options, query: "w392db" });
	assert.equal(first.indexedFrames, 3);
	assert.equal(first.cached, false);
	assert.equal(first.backend, "tesseract");
	assert.deepEqual(first.hits, [{ source: "ocr", pts: 1, score: 1, text: "Chapter Two W-392 DB R0LL1NG",
		snippet: "Chapter Two W-392 DB R0LL1NG" }]);
	const copy = join(dir, "different-name");
	copyFileSync(file, copy);
	for (const query of ["ROLLING", "CHAPTER two", "W392D8", "Chapfer Two", "*", "  "]) {
		const result = await searchVideoText({ ...options, file: copy, query });
		assert.equal(result.cached, true);
		assert.equal(result.hits.length, 1, query);
		assert.ok(result.hits[0].score > 0);
	}
	assert.deepEqual((await searchVideoText({ ...options, query: "sidecarsecret" })).hits, []);
	const [json] = readdirSync(cache).filter(f => f.endsWith(".json"));
	const index = JSON.parse(readFileSync(join(cache, json), "utf8"));
	assert.deepEqual(index.map((x: { pts: number }) => x.pts), [1, 2, 3]);
	assert.deepEqual(Object.keys(index[0]).sort(), ["pts", "text"]);
	writeFileSync(join(cache, json), "[");
	assert.equal((await searchVideoText({ ...options, query: "chapter" })).cached, false);
	assert.equal((await searchVideoText({ ...options, query: "chapter", maxCandidates: 1 })).indexedFrames, 1);
});

test("OCR alternatives score whole phrases once per card, deduplicate, then apply one global limit", async t => {
	const { dir, file, mock, media } = sandbox(t);
	media();
	mock("tesseract", `
	const cards = ['Alpha River ' + 'x'.repeat(20000), 'Beta Stone', 'Gamma Hall', 'unrelated'];
	const pages = fs.readFileSync(0, 'utf8').trimEnd().split('\\n').map(path => {
		fs.appendFileSync(process.env.HOME+'/pages', '1');
		return cards[parseInt(require('node:path').basename(path))];
	});
	process.stdout.write(pages.join('\\f'));`);
	const search = (query: string, limit = 8) => searchVideoText({ file, query, maxCandidates: 4, limit });
	const query = " | Alphx river | | beta stone | alpha river | gamma hall | ";
	const first = await search(query);
	assert.equal(first.cached, false);
	assert.deepEqual(first.hits.map(h => [h.pts, h.score]), [[0.5,1], [1.5,1], [2.5,1]]);
	assert.equal(first.hits[0].text.length, 16384);
	assert.equal(first.hits[0].snippet.length, 240);
	const warm = await search(query, 2);
	assert.equal(warm.cached, true);
	assert.deepEqual(warm.hits, first.hits.slice(0,2));
	assert.deepEqual((await search(" | | ")).hits, []);
	assert.deepEqual((await search(" | * | --- ")).hits, []);
	assert.deepEqual((await search("Alpha River | * | ---")).hits, [first.hits[0]]);
	assert.deepEqual((await search("Alpha River Beta Stone")).hits.map(h => [h.pts, h.score]), [[0.5,0.4],[1.5,0.4]]);
	assert.deepEqual((await search("alphx river | alpha river | ALPHA   RIVER")).hits, [first.hits[0]]);
	assert.equal(readFileSync(join(dir, "pages"), "utf8"), "1111");
});

test("sparse OCR combines spaced troughs, sustained spikes and stratified samples", async t => {
	const { file, cache, mock, media, dir } = sandbox(t);
	media(48);
	mock("tesseract", ocr);
	const probe = join(dir, "ffprobe");
	const original = join(dir, "real-ffprobe");
	renameSync(probe, original);
	mock("ffprobe", `
	if (process.argv.includes('packet=pts,size,flags')) {
		for (let t = 0; t < 48; t++) {
			const low = t < 6 || t >= 10 && t < 16;
			const high = t >= 21 && t < 27 || t >= 37 && t < 43;
			console.log(t*1000 + ',' + (low ? 1 : high ? 100 : 10));
		}
	} else process.stdout.write(require('node:child_process').execFileSync(${JSON.stringify(original)}, process.argv.slice(2)));`);
	const result = await searchVideoText({ file, query: "*", maxCandidates: 8 });
	assert.equal(result.indexedFrames, 8);
	const json = readdirSync(cache).find(f => f.endsWith(".json"))!;
	const cards: { pts: number }[] = JSON.parse(readFileSync(join(cache, json), "utf8"));
	assert.deepEqual(cards.map(c => c.pts), [3, 6, 13, 18, 24, 30, 40, 42]);
});

test("a failed packet scan falls back to uniformly spaced OCR samples", async t => {
	const { file, cache, mock, media, dir } = sandbox(t);
	media(48);
	mock("tesseract", ocr);
	const original = join(dir, "real-ffprobe");
	renameSync(join(dir, "ffprobe"), original);
	mock("ffprobe", `
	if (process.argv.includes('packet=pts,size,flags')) process.exit(1);
	process.stdout.write(require('node:child_process').execFileSync(${JSON.stringify(original)}, process.argv.slice(2)));`);
	const result = await searchVideoText({ file, query: "*", maxCandidates: 4 });
	assert.equal(result.indexedFrames, 4);
	const json = readdirSync(cache).find(f => f.endsWith(".json"))!;
	const cards: { pts: number }[] = JSON.parse(readFileSync(join(cache, json), "utf8"));
	assert.deepEqual(cards.map(c => c.pts), [6, 18, 30, 42]);
});

test("OCR shards retain blank pages and reject incomplete output without caching", async t => {
	const { file, mock, media, cache } = sandbox(t);
	media();
	mock("tesseract", `
	const pages = fs.readFileSync(0, "utf8").trimEnd().split("\\n").map(path => {
		const i = parseInt(require("node:path").basename(path));
		return i % 3 === 1 ? "page "+i : "";
	});
	process.stdout.write(pages.join("\\f"));`);
	assert.equal((await searchVideoText({ file, query: "*", maxCandidates: 15 })).indexedFrames, 15);
	const index = JSON.parse(readFileSync(join(cache, readdirSync(cache).find(n => n.endsWith(".json"))!), "utf8"));
	assert.deepEqual(index.map((c: any) => c.text), Array.from({ length: 15 }, (_, i) => i % 3 === 1 ? "page "+i : ""));
	const before = readdirSync(cache).sort(); // Vision discovery also creates bin/ on macOS.
	mock("tesseract", "process.stdin.resume(); console.log('missing pages');");
	await assert.rejects(searchVideoText({ file, query: "*", maxCandidates: 30 }), /Incomplete OCR/);
	assert.deepEqual(readdirSync(cache).sort(), before);
});

// Pretend to be a Mac with this Darwin version. swiftc "compiles" to a mock named after the program.
function mac(t: TestContext, mock: (name: string, body: string) => void, darwin: string) {
	const descriptor = Object.getOwnPropertyDescriptor(process, "platform")!;
	Object.defineProperty(process, "platform", { value: "darwin" });
	const release = t.mock.method(os, "release", () => darwin);
	syncBuiltinESMExports();
	t.after(() => {
		Object.defineProperty(process, "platform", descriptor);
		release.mock.restore();
		syncBuiltinESMExports();
	});
	mock("xcode-select", "process.stdin.resume()");
	// macOS drops its compiled models when this name changes, so the copy fails for any other.
	mock("swiftc", `process.stdin.resume(); const out = process.argv.at(-1); fs.copyFileSync(process.env.HOME+"/"+require("node:path").basename(out), out);`);
}

test("cold Vision primes a single image before four ordered shards on macOS 14", async t => {
	const { dir, file, mock, media, cache } = sandbox(t);
	media();
	mac(t, mock, "23.6.0");
	mock("video-read-ocr", `
	const home = process.env.HOME, input = fs.readFileSync(0, "utf8").trim().split("\\n");
	if (!fs.existsSync(home+"/warm")) {
		if (input.length !== 1) process.exit(1);
		fs.writeFileSync(home+"/warm", "");
	}
	fs.appendFileSync(home+"/batches", input.length+"\\n");
	for (let i = 0; i < input.length; i++) console.log(JSON.stringify([input.length+"."+i]));`);
	const result = await searchVideoText({ file, query: "*", maxCandidates: 15 });
	assert.equal(result.backend, "vision");
	assert.equal(result.indexedFrames, 15);
	const batches = readFileSync(join(dir, "batches"), "utf8").trim().split("\n").map(Number);
	assert.equal(batches[0], 1);
	assert.deepEqual(batches.slice(1).sort(), [3,3,4,4]);
	const index = JSON.parse(readFileSync(join(cache, readdirSync(cache).find(n => n.endsWith(".json"))!), "utf8"));
	assert.deepEqual(index.map((c: any) => c.text), [1,3,4,3,4].flatMap(n => Array.from({length:n}, (_,i) => n+"."+i)));
});

test("bounded edits must reach the end of both words", () => {
	assert.equal(similar("march", "marcos"), false);
	assert.equal(similar("march", "marco"), true);
});

test("faster-whisper checks imports before WAV decode, with venv libraries only in children", { skip: process.platform !== "linux" }, async t => {
	const { file, mock, dir, media } = sandbox(t);
	media();
	process.env.VIDEO_READ_FASTER_WHISPER_MODEL = dir;
	const lib = join(dir, "lib/python3.13/site-packages/nvidia/cudnn/lib");
	mkdirSync(lib, { recursive: true });
	mkdirSync(join(dir, "bin"));
	process.env.VIDEO_READ_FASTER_WHISPER_PYTHON = join(dir, "bin/python");
	const original = process.env.LD_LIBRARY_PATH;
	mock("bin/python", `
	if (!process.env.LD_LIBRARY_PATH.startsWith(${JSON.stringify(lib)})) process.exit(2);
	if (process.argv[4].includes("libcudnn.so.9") && process.argv[4].includes("faster_whisper")) {
		fs.writeFileSync(process.env.HOME+"/checked",""); process.exit(1);
	}`);
	renameSync(join(dir, "ffmpeg"), join(dir, "real-ffmpeg"));
	mock("ffmpeg", "fs.writeFileSync(process.env.HOME+'/decoded',''); process.exit(1);");
	const failed = await searchVideoSpeech({ file, query: "example" });
	assert.equal(failed.backend, "unavailable");
	assert.ok(existsSync(join(dir, "checked")));
	assert.ok(!existsSync(join(dir, "decoded")));
	assert.equal(process.env.LD_LIBRARY_PATH, original);
});

test("Linux ASR distinguishes missing models, Python modules and cuDNN without echoing stderr", { skip: process.platform !== "linux" }, async t => {
	const { file, dir, media, mock } = sandbox(t);
	media();
	const options = { file, query: "example" };
	assert.match((await searchVideoSpeech(options)).unavailable!, /VIDEO_READ_FASTER_WHISPER_MODEL/);
	process.env.VIDEO_READ_FASTER_WHISPER_MODEL = dir;
	for (const [message, expected] of [
		["ModuleNotFoundError: No module named 'faster_whisper'", /faster_whisper.*VIDEO_READ_FASTER_WHISPER_PYTHON/],
		["CPU limit: cuDNN 9 not found", /^cuDNN 9 not found, and CPU speech search takes at most 900 s/],
		["CPU limit: /home/private", /^CUDA unavailable, and CPU/],
		["av.error.TypeError: open() got an unexpected keyword", /^faster-whisper failed \(TypeError\)\. Retrying will not help/],
	] as const) {
		mock("python3", `console.error(process.env.HOME, "secret", ${JSON.stringify(message)}); process.exit(1);`);
		const result = await searchVideoSpeech(options);
		assert.match(result.unavailable!, expected);
		assert.ok(!result.unavailable!.includes(dir));
		assert.doesNotMatch(result.unavailable!, /secret/);
	}
});

test("CUDA transcribes with venv libraries and falls back to whisper-cli on runtime failure", { skip: process.platform !== "linux" }, async t => {
	const { file, mock, dir, media } = sandbox(t);
	media();
	const snapshots = join(dir, "models/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots");
	mkdirSync(join(snapshots, "00-broken"), { recursive: true });
	mkdirSync(join(snapshots, "01-good"), { recursive: true });
	symlinkSync(join(dir, "missing-blob"), join(snapshots, "00-broken/model.bin"));
	writeFileSync(join(snapshots, "01-good/model.bin"), "ok");
	const oldCache = process.env.HF_HUB_CACHE;
	process.env.HF_HUB_CACHE = join(dir, "models");
	t.after(() => {
		if (oldCache === undefined) delete process.env.HF_HUB_CACHE;
		else process.env.HF_HUB_CACHE = oldCache;
	});
	delete process.env.VIDEO_READ_FASTER_WHISPER_MODEL;
	const lib = join(dir, "lib/python3.13/site-packages/nvidia/cudnn/lib");
	mkdirSync(lib, { recursive: true });
	mkdirSync(join(dir, "bin"));
	process.env.VIDEO_READ_FASTER_WHISPER_PYTHON = join(dir, "bin/python");
	mock("bin/python", `
	if (!process.env.LD_LIBRARY_PATH.startsWith(${JSON.stringify(lib)})) process.exit(2);
	if (process.env.OPENBLAS_NUM_THREADS !== "1") process.exit(2);
	if (process.env.FAIL_CUDA) process.exit(1);
	if (!process.argv[5].endsWith("/01-good")) process.exit(3);
	fs.writeSync(1, "ready\\n");
	if (!fs.existsSync(fs.readFileSync(0, "utf8").trim())) process.exit(4);
	fs.appendFileSync(process.env.HOME+"/runs", "1");
	console.log(JSON.stringify([[0.2, 0.4, " After"], [0.4, 0.8, " twenty"], [0.8, 0.9, "-five"], [1.5, 1.6, " cuda"], [1.6, 2, " signals"]]));`);
	const ok = await searchVideoSpeech({ file, query: "cuda" });
	assert.equal(ok.backend, "faster-whisper");
	assert.deepEqual([ok.hits[0].start, ok.hits[0].end, ok.hits[0].at, ok.hits[0].snippet], [0.2, 2, 1.5, "After twenty-five cuda signals"]);
	assert.equal((await searchVideoSpeech({ file, query: "25" })).hits[0].at, 0.4);
	for (const query of ["25", "twenty five", "signal"]) assert.equal((await searchVideoSpeech({ file, query })).hits.length, 1, query);
	// Word times let a slice cut a cached segment instead of transcribing again.
	const cut = await searchVideoSpeech({ file, query: "*", start: 0.5, end: 1.55 });
	assert.equal(cut.cached, true);
	assert.match(cut.digest!, /\[0.8s\] -five cuda$/m);
	assert.equal(readFileSync(join(dir, "runs"), "utf8"), "1");
	process.env.FAIL_CUDA = "1";
	t.after(() => delete process.env.FAIL_CUDA);
	mock("whisper-cli", asr);
	const fallback = await searchVideoSpeech({ file, start: 1, end: 3, stream: 1, query: "brown fox" });
	assert.equal(fallback.backend, "whisper-cli");
	assert.equal(fallback.hits.length, 1);
	// Python waits for the audio while FFmpeg writes it, so a failed decode has to stop it.
	delete process.env.FAIL_CUDA;
	await assert.rejects(searchVideoSpeech({ file, query: "cuda", stream: 12 }), /^Error: Audio stream decode failed$/);
	assert.equal(readFileSync(join(dir, "runs"), "utf8"), "1");
});

test("faster-whisper is found in uv, pipx and ~/.venvs environments, skipping broken ones", { skip: process.platform !== "linux" }, async t => {
	const { file, mock, dir, media } = sandbox(t);
	media();
	process.env.VIDEO_READ_FASTER_WHISPER_MODEL = dir;
	delete process.env.VIDEO_READ_FASTER_WHISPER_PYTHON;
	const names = ["UV_TOOL_DIR", "XDG_DATA_HOME", "VIRTUAL_ENV", "CONDA_PREFIX"], old = names.map(name => process.env[name]);
	names.forEach(name => delete process.env[name]);
	t.after(() => names.forEach((name, i) => { if (old[i] !== undefined) process.env[name] = old[i]; }));
	for (const [env, body] of [[".venvs/old", "process.exit(1);"], [".local/share/uv/tools/any-name", "fs.writeSync(1, 'ready\\n'); fs.readFileSync(0); console.log(JSON.stringify([[0, 1, ' found']]));"]]) {
		mkdirSync(join(dir, env, "lib/python3.12/site-packages/faster_whisper"), { recursive: true });
		writeFileSync(join(dir, env, "lib/python3.12/site-packages/faster_whisper/__init__.py"), "");
		mkdirSync(join(dir, env, "bin"));
		mock(join(env, "bin/python"), body);
	}
	assert.equal((await searchVideoSpeech({ file, query: "found" })).hits[0].snippet, "found");
});

test("words become sentences bounded by pauses, punctuation and length", () => {
	const rows = (n: number, from = 0): [number, number, string][] => Array.from({ length: n }, (_, i) => [from + i, from + i + 0.9, ` w${i}`]);
	assert.deepEqual(sentences([]), []);
	assert.deepEqual(sentences([[0, 1, " Hi."], [1, 2, " All"], [2, 3.5, " done."], [3.5, 60, " Next"], [61, 62, " one"]])
		.map(s => [s.start, s.end, s.text]), [[0, 3.5, "Hi. All done."], [3.5, 5.5, "Next"], [61, 62, "one"]]);
	assert.ok(sentences(rows(60)).every(s => s.end - s.start <= 11));
});

test("an OCR miss reads more of the video once, and reports how much", async t => {
	const { file, mock, media, dir } = sandbox(t);
	media(200);
	mock("tesseract", `
	const pages = fs.readFileSync(0, "utf8").trimEnd().split("\\n");
	fs.appendFileSync(process.env.HOME+"/pages", "1".repeat(pages.length));
	process.stdout.write(pages.map((_, i) => "Common "+pages.length+" "+i).join("\\f"));`);
	const read = () => readFileSync(join(dir, "pages"), "utf8").length;
	const first = (await searchVideoText({ file, query: "common" })).indexedFrames;
	assert.ok(first >= 56 && first <= 64 && read() === first);
	const miss = await searchVideoText({ file, query: "absent" });
	assert.equal(miss.cached, false);
	assert.ok(miss.indexedFrames > 128, String(miss.indexedFrames));
	assert.equal(read(), miss.indexedFrames);
	const again = await searchVideoText({ file, query: "missing" });
	assert.deepEqual([again.cached, again.indexedFrames, read()], [true, miss.indexedFrames, miss.indexedFrames]);
});

test("one RapidOCR process serves a whole search, stops at a clear hit, and gives way to Tesseract", { skip: process.platform !== "linux" }, async t => {
	const { dir, file, mock, media } = sandbox(t);
	media(200);
	const venv = join(dir, ".venvs/rapidocr"), python = join(venv, "bin"), module = join(venv, "lib/python3/site-packages/rapidocr");
	for (const path of [python, module]) mkdirSync(path, { recursive: true });
	writeFileSync(join(module, "__init__.py"), "");
	const log = join(dir, "log"), runs = () => { const text = existsSync(log) ? readFileSync(log, "utf8") : ""; rmSync(log, { force: true }); return text; };
	mock("tesseract", `fs.appendFileSync("${log}", "T"); process.stdout.write(fs.readFileSync(0, "utf8").trimEnd().split("\\n").map(() => "tesseract").join("\\f"));`);
	const rapid = (device: string, line: string) => {
		mock("python3", `fs.appendFileSync("${log}", "R"); console.log("${device}"); let n = 0;
require("node:readline").createInterface({ input: process.stdin }).on("line", line => {
	if (Buffer.from(line, "base64").readUInt16BE() !== 0xffd8) process.exit(1);
	n++; ${line}
});`);
		renameSync(join(dir, "python3"), join(python, "python"));
	};
	rapid("cuda", `console.log(JSON.stringify(["Frame " + n, n > 70 ? "gate open" : "gate shut"]));`);
	const base = await searchVideoText({ file, query: "frame 7" });
	assert.deepEqual([base.backend, base.cached, runs()], ["rapidocr", false, "R"]);
	assert.equal(base.hits[0].snippet, "Frame 7 gate shut");
	const deep = await searchVideoText({ file, query: "gate open", start: 2 });
	assert.equal(runs(), "R", "the second look reuses the process");
	assert.ok(deep.hits.length && deep.indexedFrames > 64 && deep.indexedFrames <= 112, String(deep.indexedFrames));
	const more = await searchVideoText({ file, query: "absent", start: 2 });
	assert.ok(more.indexedFrames > deep.indexedFrames, "a hit's partial index can still grow");
	runs();
	for (const [device, line] of [["cpu", ""], ["cuda", "process.exit(1);"]]) {
		rapid(device, line);
		const { backend } = await searchVideoText({ file, query: "tesseract", start: device === "cpu" ? 3 : 4 });
		assert.equal(backend, "tesseract");
		assert.match(runs(), /^R?T+R?T*$/);
	}
});

test("snippets center on exact, fuzzy and split matches deep in a dense screen", async t => {
	const { file, mock, media } = sandbox(t);
	media();
	mock("tesseract", `process.stdin.resume(); process.stdout.write("filler words ".repeat(400) + "near G\u00f6rlitz station W-392 DB " + "more filler ".repeat(400));`);
	for (const [query, expected] of [["G\u00f6rlitz", /G\u00f6rlitz/], ["gorlitz", /G\u00f6rlitz/], ["Gorlitx", /G\u00f6rlitz/], ["w392db", /W-392 DB/], ["station missing", /station/]] as const) {
		const [hit] = (await searchVideoText({ file, query, maxCandidates: 1 })).hits;
		assert.match(hit.snippet, expected, query);
		assert.equal(hit.snippet.length, 240);
	}
});

test("single-frame Vision OCR skips empty shard pool cleanly", { skip: process.platform !== "darwin" }, async t => {
	const { file, mock, media } = sandbox(t);
	media();
	mock("xcode-select", "console.log('/Library/Developer/CommandLineTools');");
	mock("swiftc", `
	const out = process.argv[process.argv.indexOf("-o") + 1];
	fs.writeFileSync(out, "#!" + process.execPath + "\\nconst fs = require('node:fs'); const lines = fs.readFileSync(0,'utf8').trim().split('\\\\n').filter(Boolean); console.log(lines.map(() => JSON.stringify(['ONLYONE'])).join('\\\\n'));\\n");
	fs.chmodSync(out, 0o755);`);
	const res = await searchVideoText({ file, query: "onlyone", maxCandidates: 1 });
	assert.equal(res.backend, "vision");
	assert.equal(res.indexedFrames, 1);
	assert.equal(res.hits.length, 1);
});

test("explicit CLI and model overrides take precedence over local discovery", async t => {
	const { file, dir, media, mock } = sandbox(t);
	media();
	process.env.WHISPER_CLI = join(dir, "custom-processor");
	process.env.WHISPER_MODEL = join(dir, "fallback.bin");
	writeFileSync(process.env.WHISPER_MODEL, "alternate model");
	mock("custom-processor", asr + `
	if (value("-m") !== (process.env.VIDEO_READ_WHISPER_MODEL || process.env.WHISPER_MODEL)) process.exit(1);`);
	const options = { file, query: "brown fox" };
	assert.equal((await searchVideoSpeech(options)).hits.length, 1);
	delete process.env.VIDEO_READ_WHISPER_MODEL;
	const fallback = await searchVideoSpeech(options);
	assert.equal(fallback.cached, false);
	assert.equal(fallback.hits.length, 1);
});

test("Linux whisper-cli auto-detects language except with English-only models", { skip: process.platform !== "linux" }, async t => {
	const { file, dir, media, mock } = sandbox(t);
	media();
	for (const [model, language] of [["base", "auto"], ["large-v3-turbo-q5_0", "auto"], ["base.en", "en"], ["small.en-q5_1", "en"]]) {
		process.env.VIDEO_READ_WHISPER_MODEL = join(dir, "ggml-" + model + ".bin");
		writeFileSync(process.env.VIDEO_READ_WHISPER_MODEL, "test");
		mock("whisper-cli", asr + `if (value("-l") !== "${language}") process.exit(1);`);
		const result = await searchVideoSpeech({ file, query: "fox" });
		assert.equal(result.backend, "whisper-cli", model);
		assert.equal(result.note, language === "en" ? "English-only backend" : undefined);
	}
});

test("ASR receives only mono PCM, joins adjacent segments and keeps absolute file time", async t => {
	const { file, cache, media, mock } = sandbox(t);
	media();
	mock("whisper-cli", asr);
	const options = { file, start: 1, end: 3, stream: 1 };
	const first = await searchVideoSpeech({ ...options, query: "brown fox" });
	assert.equal(first.totalSegments, 4);
	assert.equal(first.backend, "whisper-cli");
	assert.equal(first.cached, false);
	assert.deepEqual({ ...first.hits[0], score: undefined }, { label: "machine_asr_lead", start: 1, end: 2,
		snippet: "The quick brown fox jumps", score: undefined });
	const warm = await searchVideoSpeech({ ...options, query: "TONE" });
	assert.equal(warm.cached, true);
	assert.equal(warm.hits[0].start, 2);
	assert.equal((await searchVideoSpeech({ ...options, query: "finel" })).hits[0].end, 3);
	assert.equal((await searchVideoSpeech({ ...options, query: "*", limit: 2 })).hits.length, 2);
	assert.deepEqual((await searchVideoSpeech({ ...options, query: "sidecarsecret" })).hits, []);
	const alternate = await searchVideoSpeech({ ...options, stream: 0, query: "silence" });
	assert.equal(alternate.cached, false);
	assert.equal(alternate.hits.length, 1);
	assert.equal((await searchVideoSpeech({ ...options, query: "brown" })).cached, true);
	assert.equal((await searchVideoSpeech({ ...options, query: "brown", start: 1e-7 })).cached, false);
	assert.equal(readdirSync(cache).length, 3);
	for (const json of readdirSync(cache)) {
		assert.match(json, /^[a-f0-9]{64}\.json$/);
		assert.deepEqual(Object.keys(JSON.parse(readFileSync(join(cache, json), "utf8"))[0]).sort(), ["end", "start", "text"]);
	}
});

test("ASR alternatives retain the best overlapping phrase, clip snippets and reuse a single transcript", async t => {
	const { dir, file, mock, media } = sandbox(t);
	media();
	mock("whisper-cli", `
	fs.appendFileSync(process.env.HOME+'/runs', '1');
	const transcription = ['quick brown', 'fox jumps', 'unrelated', 'final words ' + 'x'.repeat(800)]
		.map((text, i) => ({text, offsets: {from: i*500, to: (i+1)*500}}));
	fs.writeFileSync(process.argv.at(-1)+'.json', JSON.stringify({ transcription }));`);
	const search = (query: string, limit = 8) => searchVideoSpeech({ file, query, limit });
	const query = " | quick | final | | brown fox | final words | ";
	const first = await search(query);
	assert.equal(first.cached, false);
	assert.equal(first.digest, undefined);
	const phrase = await search("brown fox");
	assert.equal(phrase.cached, true);
	assert.deepEqual(phrase.hits.map(h => [h.start, h.end, h.snippet]), [[0,1,"quick brown fox jumps"]]);
	const last = await search("final words");
	assert.equal(last.hits[0].snippet.length, 240);
	assert.ok(last.hits[0].score > (await search("final")).hits[0].score);
	assert.deepEqual(first.hits, [last.hits[0], phrase.hits[0]].sort((a,b) => b.score - a.score));
	assert.deepEqual((await search(query, 1)).hits, [first.hits[0]]);
	assert.deepEqual((await search("brown | | fox")).hits.map(h => [h.start, h.end]), [[0,0.5],[0.5,1]]);
	assert.deepEqual((await search(" | | ")).hits, []);
	assert.deepEqual((await search(" | * | ? ")).hits, []);
	assert.deepEqual((await search("final | *")).hits.map(h => [h.start, h.end]), [[1.5,2]]);
	assert.equal(readFileSync(join(dir, "runs"), "utf8"), "1");
});

test("speech slices re-transcribe cut segments and prefer exact indexes, even empty ones", async t => {
	const { file, media, mock } = sandbox(t);
	media();
	mock("whisper-cli", asr);
	const query = "silence";
	assert.equal((await searchVideoSpeech({ file, query })).hits[0].snippet, "over the silence");
	const whole = await searchVideoSpeech({ file, query, start: 1, end: 1.8 });
	assert.equal(whole.cached, true);
	assert.equal(whole.hits.length, 1);
	assert.equal(whole.note, undefined);
	const narrow = { file, query, start: 1, end: 1.1 };
	mock("whisper-cli", `
	const wav = fs.readFileSync(process.argv.at(-1));
	if (wav.readUInt32LE(wav.indexOf("data") + 4) !== 3200) process.exit(1);
	fs.writeFileSync(process.argv.at(-1)+".json", '{"transcription":[]}');`);
	const empty = await searchVideoSpeech(narrow);
	assert.equal(empty.cached, false);
	assert.equal(empty.backend, "whisper-cli");
	assert.deepEqual(empty.hits, []);
	mock("whisper-cli", asr);
	const tail = { file, start: 1.5, end: 1.8, query: "brown" };
	const fresh = await searchVideoSpeech(tail);
	assert.equal(fresh.cached, false);
	assert.equal(fresh.hits[0].start, 1.5);
	mock("whisper-cli", "process.exit(1)");
	assert.deepEqual(await searchVideoSpeech(narrow), { ...empty, cached: true });
	assert.deepEqual(await searchVideoSpeech(tail), { ...fresh, cached: true });
});

test("offline speech fallback warns about mixed coverage and keeps original segment bounds", async t => {
	const { file, media, mock, cache } = sandbox(t);
	media();
	mock("whisper-cli", asr + `
	if (wav.readUInt32LE(wav.indexOf('data') + 4) !== 32000) process.exit(1);`);
	const cold = await searchVideoSpeech({ file, start: 2, end: 3, query: " * " });
	assert.equal(cold.cached, false);
	assert.match(cold.digest!, /\[2s\] The quick brown fox jumps/);
	assert.doesNotMatch(cold.digest!, /silence|final words/);
	mock("whisper-cli", asr);
	assert.equal((await searchVideoSpeech({ file, query: "fox" })).cached, false);
	mock("whisper-cli", "process.exit(1)");
	const range = { file, start: 0.5, end: 1.2 };
	const warm = await searchVideoSpeech({ ...range, query: "silence" });
	assert.equal(warm.cached, true);
	assert.equal(warm.totalSegments, 2);
	assert.deepEqual([warm.hits[0].start, warm.hits[0].end], [1, 1.8]);
	assert.match(warm.note!, /outside the requested window/);
	const partial = await searchVideoSpeech({ file, start: 1.1, end: 1.2, query: "silence" });
	assert.equal(partial.backend, "unavailable");
	assert.deepEqual(partial.hits, []);
	const digest = (await searchVideoSpeech({ ...range, query: "*" })).digest!;
	assert.match(digest, /\[0.5s\] fox jumps over the silence/);
	assert.doesNotMatch(digest, /brown|final words/);
	assert.equal(readdirSync(cache).length, 2);
});

test("speech indexes drop standalone cues, preserve real words and distinguish empty ranges from misses", async t => {
	const { file, media, mock } = sandbox(t);
	media();
	mock("whisper-cli", `
	const transcription = ['[BLANK_AUDIO]', '[MUSIC]', '(music)', '[Applause]', '♪ [Music] ♪', '[Music] Guten Morgen']
		.map((text,i) => ({text, offsets:{from:i*500, to:i*500+500}}));
	fs.writeFileSync(process.argv.at(-1)+'.json', JSON.stringify({transcription}));`);
	const empty = await searchVideoSpeech({ file, query: "*", end: 2.5 });
	assert.deepEqual(empty.hits, []);
	assert.equal(empty.totalSegments, 0);
	assert.equal(empty.digest, undefined);
	assert.equal(empty.note, 'No intelligible speech detected in this range; use storyboard or kind:"text".');
	const miss = await searchVideoSpeech({ file, query: "absent" });
	assert.deepEqual(miss.hits, []);
	assert.equal(miss.note, undefined);
	assert.equal(miss.totalSegments, 1);
	assert.match((await searchVideoSpeech({ file, query: "*" })).digest!, /Guten Morgen/);
	const warm = await searchVideoSpeech({ file, query: "music", end: 2 });
	assert.equal(warm.cached, true);
	assert.equal(warm.note, empty.note);
});

test("Mac Whisper probes audible range PCM once, routes by confidence and invalidates on model changes", {
	skip: process.platform !== "darwin",
}, async t => {
	const { dir, media, mock } = sandbox(t);
	media();
	delete process.env.VIDEO_READ_WHISPER_MODEL;
	const models = join(dir, ".cache/whisper");
	mkdirSync(models, { recursive: true });
	const base = join(models, "ggml-base.en.bin"), turbo = join(models, "ggml-large-v3-turbo-q5_1.bin");
	writeFileSync(base, "base");
	writeFileSync(turbo, "turbo");
	// The requested span starts at 10s. Its 15% probe is silent, its midpoint is not.
	const file = join(dir, "delayed.wav");
	execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "sine=d=30:r=16000", "-af", "adelay=70000,apad=whole_dur=130", file]);
	for (const [detected, expected] of [["en (p = 0.750000)", "ggml-base.en.bin en"],
		["en (p = 0.749999)", "ggml-large-v3-turbo-q5_1.bin auto"],
		["de (p = 0.998000)", "ggml-large-v3-turbo-q5_1.bin de"]]) {
		appendFileSync(turbo, "updated");
		mock("whisper-cli", `
		const arg = key => process.argv[process.argv.indexOf(key)+1];
		if (process.argv.includes('-dl')) {
			const wav = fs.readFileSync(arg('-f'));
			if (arg('-m') !== ${JSON.stringify(turbo)} || wav.readUInt32LE(wav.indexOf('data')+4) !== 30*32000 ||
				!wav.subarray(500,1500).some(Boolean)) process.exit(1);
			console.error('whisper_full_with_state: auto-detected language: ${detected}');
		} else {
			const text = require('node:path').basename(arg('-m'))+' '+arg('-l');
			fs.writeFileSync(arg('-of')+'.json', JSON.stringify({transcription:[{text,offsets:{from:60000,to:61000}}]}));
		}`);
		const opts = { file, query: "*", start: 10, end: 130 };
		const result = await searchVideoSpeech(opts);
		assert.equal(result.cached, false);
		assert.equal(result.hits[0]?.snippet, expected);
		assert.equal(result.hits[0].start, 70);
		mock("whisper-cli", "process.exit(1)");
		assert.equal((await searchVideoSpeech(opts)).cached, true);
	}
});

test("macOS 26 uses Apple speech for English and Whisper for the rest, or when Apple speech fails", async t => {
	const { dir, file, mock, media } = sandbox(t);
	media();
	mac(t, mock, "25.0.0");
	delete process.env.VIDEO_READ_WHISPER_MODEL;
	const models = join(dir, ".cache/whisper"), turbo = join(models, "ggml-large-v3-turbo-q5_0.bin");
	mkdirSync(models, { recursive: true });
	writeFileSync(join(models, "ggml-base.en.bin"), "base");
	const apple = 'console.log(JSON.stringify([[0.5,0.9,"Dock"],[0.9,1.4," seven."]]))';
	for (const [language, body, backend] of [["en", apple, "apple-speech"], ["de", apple, "whisper-cli"], ["en", "process.exit(3)", "whisper-cli"]]) {
		rmSync(join(dir, `video-read-cache-${process.getuid?.() ?? "user"}`), { recursive: true, force: true });
		mock("video-read-speech", body);
		mock("whisper-cli", `if (process.argv.includes("-dl")) console.error("auto-detected language: ${language} (p = 0.99)"); else { ${asr} }`);
		writeFileSync(turbo, "turbo");
		const result = await searchVideoSpeech({ file, query: "*", stream: 1 });
		assert.equal(result.backend, backend);
		if (backend !== "apple-speech") continue;
		assert.equal(result.segments![0].text, "Dock seven.");
		// Word times let a cached transcript answer a narrower range.
		const slice = await searchVideoSpeech({ file, query: "*", stream: 1, start: 0.8, end: 2 });
		assert.deepEqual([slice.cached, slice.segments![0].text], [true, "seven."]);
	}
});

test("Mac Whisper recognizes synthetic English and German with local base.en and turbo-q5", {
	skip: process.platform !== "darwin",
}, async t => {
	const models = [".cache/whisper", ".local/share/whisper.cpp/models", ".local/share/whisper"]
		.map(root => join(homedir(), root)).concat("/opt/homebrew/share/whisper-cpp", "/usr/local/share/whisper-cpp")
		.find(dir => ["base.en", "large-v3-turbo-q5_0"].every(name => existsSync(join(dir, `ggml-${name}.bin`))));
	if (!models || !process.env.PATH?.split(delimiter).some(dir => existsSync(join(dir, "whisper-cli"))))
		return t.skip("Requires cached Whisper models and whisper-cli");
	const voices = execFileSync("say", ["-v", "?"], { encoding: "utf8" });
	if (!voices.includes("Samantha") || !voices.includes("Anna")) return t.skip("Requires Samantha and Anna voices");
	const path = process.env.PATH;
	const { dir } = sandbox(t);
	process.env.PATH = path;
	mkdirSync(join(dir, ".cache"));
	symlinkSync(models, join(dir, ".cache/whisper"));
	delete process.env.VIDEO_READ_WHISPER_MODEL;
	const calls: string[] = [];
	const proto = ChildProcess.prototype as any;
	const spawn = proto.spawn;
	t.mock.method(proto, "spawn", function(this: ChildProcess, options: any) {
		const args: string[] = options.args;
		if (basename(options.file) === "whisper-cli" && args.includes("-l"))
			calls.push(basename(args[args.indexOf("-m")+1]) + " " + args[args.indexOf("-l")+1]);
		return spawn.call(this, options);
	});
	for (const [voice, line, expected, phrase] of [
		["Samantha", "Good morning and welcome to the program. Today we are talking about the weather in the mountains. We will take the train to the city in the afternoon and visit a small museum with our friends.", "ggml-base.en.bin en", /good morning/i],
		["Anna", "Guten Morgen und herzlich willkommen zu unserer Sendung. Heute sprechen wir über das Wetter in Deutschland und die schönsten Wanderwege im Süden. Am Nachmittag wird es in den Bergen regnen.", "ggml-large-v3-turbo-q5_0.bin de", /guten morgen/i],
	] as const) {
		const file = join(dir, voice + ".aiff");
		execFileSync("say", ["-v", voice, "-o", file, line]);
		const result = await searchVideoSpeech({ file, query: "*" });
		if (result.backend === "apple-speech") assert.equal(voice, "Samantha"); // macOS 26 and later
		else assert.equal(calls.at(-1), expected);
		assert.match(result.digest!, phrase);
	}
	const file = join(dir, "blank.wav"), before = calls.length;
	execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono:d=4", file]);
	assert.match((await searchVideoSpeech({ file, query: "*" })).note!, /No intelligible speech/);
	assert.equal(calls.length, before);
});

test("Mac Whisper merges four overlapped PCM chunks on the file clock without repeating seam words", {
	skip: process.platform !== "darwin" || availableParallelism() < 8,
}, async t => {
	const { file, media, mock, cache } = sandbox(t);
	media(4, 370);
	mock("whisper-cli", `
	const path = process.argv.at(-1);
	const i = Number(path.match(/(\\d+)\\.wav$/)[1]);
	const row = (from, to, text) => ({ offsets: {from, to}, text });
	const wav = fs.readFileSync(path);
	if (wav.readUInt32LE(wav.indexOf('data')+4) !== [92,94,94,92][i]*32000) process.exit(1);
	const transcription = [
		[row(89500, 91000, 'shared line.')],
		[row(1500, 3000, 'Shared line'), row(91000, 93000, 'before the break')],
		[row(1800, 4000, 'the break continues'), row(40500, 41250, 'middle'), row(88000, 94000, 'we began at the station yesterday')],
		[row(0, 1500, 'discard'), row(1500, 7000, 'at the station this morning'), row(85000, 87000, 'last')],
	][i];
	fs.writeFileSync(path+'.json', JSON.stringify({transcription}));`);
	const result = await searchVideoSpeech({ file, start: 10, end: 370, query: "*" });
	assert.equal(result.backend, "whisper-cli");
	const rows = JSON.parse(readFileSync(join(cache, readdirSync(cache)[0]), "utf8"));
	assert.deepEqual(rows.map((s: any) => [s.start, s.text]), [[99.5,"shared line."], [189,"before the break"],
		[189.8,"continues"], [228.5,"middle"], [276,"we began"], [279.5,"at the station this morning"], [363,"last"]]);
});

test("spoken digest budgets excerpts across the whole interval, including the final bucket", () => {
	const segments = Array.from({ length: 240 }, (_, i) => ({ start: 30 + i * 45, end: 32 + i * 45,
		text: `section ${i}\n${"detail ".repeat(100)}` }));
	const digest = speechDigest(segments, 30);
	assert.ok(digest.length >= 4000 && digest.length <= 6000);
	assert.ok(digest.startsWith("[machine-generated ASR digest; verify exact wording/tone with native audio/frames]"));
	const times = [...digest.matchAll(/^\[(\d+)s\] section/gm)].map(m => Number(m[1]));
	assert.equal(times[0], 30);
	assert.equal(times.at(-1), segments.at(-1)!.start);
	assert.ok(times.slice(1).every((time, i) => time > times[i] && time - times[i] <= 6 * 45));
	assert.match(speechDigest([], 0), /not proof of silence/);
});

test("failed and cancelled ASR discard temporary PCM and never cache partial work", async t => {
	const { media, mock, file, cache } = sandbox(t);
	media();
	mock("whisper-cli", "process.exit(1)");
	const opts = { file, query: "example" };
	assert.match((await searchVideoSpeech(opts)).unavailable ?? "", /failed/);
	assert.deepEqual(readdirSync(cache), []);
	mock("whisper-cli", "setInterval(()=>{}, 10000)");
	await assert.rejects(searchVideoSpeech({ ...opts, signal: AbortSignal.timeout(150) }), { name: "TimeoutError" });
	assert.deepEqual(readdirSync(cache), []);
	await assert.rejects(searchVideoSpeech({ ...opts, stream: 12 }), /^Error: Audio stream decode failed$/);
	assert.deepEqual(readdirSync(cache), []);
	// Aborted during the last fallback decode, where nothing else catches the reason.
	mock("ffmpeg", "if (process.argv.includes('-xerror')) process.exit(1); setInterval(()=>{}, 10000)");
	const abort = new AbortController();
	setTimeout(() => abort.abort(new Error("/private/reason")), 300);
	await assert.rejects(searchVideoSpeech({ ...opts, signal: abort.signal }), { name: "AbortError", message: "Video read cancelled" });
	assert.deepEqual(readdirSync(cache), []);
});

test("LRU evicts old indexes, retains unrelated files and invalidates when middle bytes change", async t => {
	const { file, cache, mock, media } = sandbox(t);
	media();
	mock("whisper-cli", asr);
	const opts = { file, query: "fox" };
	await searchVideoSpeech(opts);
	const old = join(cache, "f".repeat(64) + ".json");
	writeFileSync(old, "");
	truncateSync(old, 512 * 1024 ** 2); // sparse
	utimesSync(old, 1, 1);
	const stale = mkdtempSync(join(cache, "asr-"));
	const recent = mkdtempSync(join(cache, "asr-"));
	writeFileSync(join(stale, "audio.wav"), "partial");
	utimesSync(stale, 1, 1);
	const unrelated = join(cache, "unrelated");
	writeFileSync(unrelated, "preserve");
	const bytes = readFileSync(file);
	assert.ok(bytes.length > 3 * 65536);
	bytes[Math.floor(bytes.length / 2)] ^= 1;
	writeFileSync(file, bytes);
	assert.equal((await searchVideoSpeech(opts)).cached, false);
	assert.equal(existsSync(old), false);
	assert.equal(existsSync(stale), false);
	assert.equal(existsSync(recent), true);
	assert.equal(readFileSync(unrelated, "utf8"), "preserve");
});
