// Discovery leads only. The caller authorizes a local file. Never pass its path to
// an inference engine: the only inputs to OCR/ASR are decoded JPEGs or PCM.
import { VideoError } from "./errors.ts";
import { execFile } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import {
	accessSync, closeSync, constants, existsSync, fstatSync, globSync, lstatSync, mkdirSync, mkdtempSync, openSync,
	readFileSync, readSync, readdirSync, renameSync, rmSync, statSync, utimesSync, writeFileSync,
} from "node:fs";
import { availableParallelism, homedir, tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { ffmpegTime } from "./media-audio.ts";
import { probeVideo, readSparseJpegs, videoPool, type VideoMeta } from "./video-frames.ts";
import { packetBins, pickDistinct } from "./video-events.ts";

interface Search {
	file: string; query: string; start?: number; end?: number; limit?: number; signal?: AbortSignal;
}
interface Status { cached: boolean; backend: string; unavailable?: string }
interface Segment { start: number; end: number; text: string }
interface Card { pts: number; text: string }
interface SpeechResult extends Status {
	hits: { start: number; end: number; score: number; snippet: string; label: "machine_asr_lead" }[];
	totalSegments: number; segments?: Segment[]; digest?: string; note?: string;
}
interface TextResult extends Status {
	hits: (Card & { score: number; source: "ocr" })[];
	indexedFrames: number;
}

function validate({ start = 0, end, limit = 8, signal, query }: Search) {
	signal?.throwIfAborted();
	if (!Number.isFinite(start) || start < 0 || (end !== undefined && (!Number.isFinite(end) || end <= start)) ||
		!Number.isSafeInteger(limit) || limit < 1 || limit > 100 || typeof query !== "string" || query.length > 512) {
		throw new VideoError("Invalid search window, query or limit");
	}
}

function directory(...parts: string[]) {
	let path = tmpdir();
	const root = `video-read-cache-${typeof process.getuid === "function" ? process.getuid() : "user"}`;
	for (const part of [root, ...parts]) {
		path = join(path, part);
		mkdirSync(path, { recursive: true, mode: 0o700 });
		const info = lstatSync(path);
		if (!info.isDirectory() || (process.getuid && (info.uid !== process.getuid() || info.mode & 0o077))) {
			throw new VideoError("Video cache must be a private directory");
		}
	}
	return path;
}

// Approximate identity, not an integrity check. Neither the media path nor
// modification time, query or semantic container fields enter the key.
function cachePath(opts: Search, version: unknown[]) {
	let fd: number;
	try { fd = openSync(opts.file, constants.O_RDONLY | constants.O_NONBLOCK); }
	catch { throw new VideoError("Cannot open local media file"); }
	const hash = createHash("sha256");
	try {
		const info = fstatSync(fd), size = info.size;
		if (!info.isFile() || !size) throw new VideoError("Expected a nonempty local media file");
		hash.update(JSON.stringify([size, opts.start ?? 0, opts.end, ...version]));
		const block = Buffer.allocUnsafe(Math.min(size, 65536));
		const last = size - block.length;
		for (const offset of new Set([0, Math.floor(last / 2), last])) {
			if (readSync(fd, block, 0, block.length, offset) !== block.length) throw new VideoError("Media changed during search");
			hash.update(block);
		}
	} finally { closeSync(fd); }
	return join(directory(), hash.digest("hex") + ".json");
}

function cached<T>(path: string, valid: (row: T) => boolean): T[] | undefined {
	try {
		const rows = JSON.parse(readFileSync(path, "utf8"));
		if (!Array.isArray(rows) || !rows.every(row => row && valid(row))) return;
		const now = new Date();
		utimesSync(path, now, now);
		return rows;
	} catch { return; } // Missing, corrupt, or evicted by a concurrent search.
}

function save(path: string, rows: Card[] | Segment[]) {
	const temp = path + "." + randomUUID();
	try {
		writeFileSync(temp, JSON.stringify(rows), { flag: "wx", mode: 0o600 });
		renameSync(temp, path);
	} finally { rmSync(temp, { force: true }); }
	const root = directory();
	const stale = Date.now() - 3600_000;
	const files = readdirSync(root).flatMap(n => {
		const file = join(root, n);
		if (/^(asr|ocr)-/.test(n)) {
			const dir = lstatSync(file, { throwIfNoEntry: false });
			if (dir?.isDirectory() && dir.mtimeMs < stale) rmSync(file, { recursive: true, force: true });
			return [];
		}
		if (!/^[a-f0-9]{64}\.json$/.test(n)) return [];
		const info = statSync(file, { throwIfNoEntry: false });
		return info ? [{ file, size: info.size, time: info.mtimeMs }] : [];
	});
	let bytes = 0;
	for (const entry of files.sort((a, b) => b.time - a.time)) {
		bytes += entry.size;
		if (bytes > 512 * 1024 ** 2) rmSync(entry.file, { force: true });
	}
}

function executable(name: string) {
	const suffixes = process.platform === "win32" ? (process.env.PATHEXT || ".EXE").split(";").filter(Boolean) : [""];
	for (const dir of (process.env.PATH ?? "").split(delimiter).filter(Boolean)) for (const ext of suffixes) {
		const path = join(dir, name + ext);
		try { accessSync(path, constants.X_OK); return path; } catch { /* try next */ }
	}
}

function run(bin: string, args: string[], task: string, signal?: AbortSignal, timeout = 30_000,
	{ input, threads = 1, diagnostics = false, env }: { input?: string | Buffer; threads?: number; diagnostics?: boolean; env?: NodeJS.ProcessEnv } = {}) {
	signal?.throwIfAborted();
	return new Promise<string>((ok, fail) => {
		const proc = execFile(bin, args, { signal, timeout, killSignal: "SIGKILL", maxBuffer: 48 * 1024 ** 2,
			env: { ...process.env, ...env, HF_HUB_OFFLINE: "1", OMP_THREAD_LIMIT: String(threads) } }, (err, stdout, stderr) => {
			// Never surface argv, decoder diagnostics, or media bytes to tool history.
			if (signal?.aborted) return fail(signal.reason);
			if (err) {
				if (err.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") return fail(new VideoError(`${task} exceeded output limit`));
				if (err.killed || err.code === "ETIMEDOUT") return fail(new VideoError(`${task} timed out`));
				if (task === "CUDA preflight" || task === "CUDA ASR") {
					if (err.code === "ENOENT" || err.code === "EACCES") return fail(new VideoError("Python not found; check VIDEO_READ_FASTER_WHISPER_PYTHON"));
					if (/No module named ['"]faster_whisper['"]/.test(stderr))
						return fail(new VideoError("Python module faster_whisper not found; set VIDEO_READ_FASTER_WHISPER_PYTHON to the interpreter with faster-whisper installed"));
					if (/libcudnn|cuDNN.*(?:missing|not found|cannot open)/i.test(stderr)) return fail(new VideoError("Cannot load cuDNN 9 for faster-whisper CUDA"));
				}
				return fail(new VideoError(`${task} failed`));
			}
			ok(diagnostics ? stdout + "\n" + stderr : stdout);
		});
		proc.stdin?.on("error", () => {}).end(input);
	});
}

const words = (s: string): string[] => s.normalize("NFKC").toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
const fold = (s: string) => s.replace(/0/g, "o").replace(/[1l]/g, "i");

// Bounded Levenshtein: reject on length or once an entire row exceeds budget.
export function similar(a: string, b: string) {
	if (a === b) return true;
	const budget = a.length >= 9 ? 2 : 1;
	if (a.length < 4 || a.length > 64 || Math.abs(a.length - b.length) > budget) return false;
	const row = Array.from({ length: b.length + 1 }, (_, i) => i);
	for (let i = 1; i <= a.length; i++) {
		let prev = row[0], min = row[0] = i;
		for (let j = 1; j <= b.length; j++) {
			const old = row[j];
			row[j] = Math.min(old + 1, row[j - 1] + 1, prev + Number(a[i - 1] !== b[j - 1]));
			min = Math.min(min, row[j]);
			prev = old;
		}
		if (min > budget) return false;
	}
	return row[b.length] <= budget;
}

// Only an explicit pipe changes phrase matching. Empty or punctuation-only
// branches must not become browse requests, while standalone "*" and blank queries still can.
function alternatives(query: string) {
	if (!query.includes("|")) return [query];
	const seen = new Set<string>(), out: string[] = [];
	for (const part of query.split("|")) {
		const key = words(part).join(" ");
		if (!key || seen.has(key)) continue;
		seen.add(key);
		out.push(part.trim());
	}
	return out;
}

function speechHits(segments: Segment[], query: string, limit: number) {
	const phrases = alternatives(query).map(words);
	const hit = (i: number, last: number, score: number) => ({
		start: segments[i].start, end: segments[last].end, score, label: "machine_asr_lead" as const,
		snippet: segments.slice(i, last + 1).map(s => s.text).join(" ").slice(0, 600),
	});
	// Outline/browse requests need evenly spaced examples, not a ranked index.
	const browse = () => {
		const n = Math.min(limit, segments.length);
		return Array.from({ length: n }, (_, i) => Math.floor(i * segments.length / n)).map(i => hit(i,i,1));
	};
	if (!phrases.length) return [];
	if (phrases.length === 1 && !phrases[0].length) return browse();
	// Share tokenization and word locations across alternatives. A word counts
	// once per segment for document frequency, even when spoken repeatedly.
	const locations = new Map<string, number[]>();
	const tokens = segments.map((s, i) => {
		const row = words(s.text);
		for (const word of new Set(row)) {
			const indices = locations.get(word);
			if (indices) indices.push(i);
			else locations.set(word, [i]);
		}
		return row;
	});
	const avg = tokens.reduce((n, row) => n + row.length, 0) / segments.length || 1;
	// Singles (even i+last) and adjacent pairs (odd) have unique keys.
	const best = new Map<number, SpeechResult["hits"][number]>();
	for (const parts of phrases) {
		if (!parts.length) continue;
		const phrase = parts.join(" ");
		const { candidates, weights } = speechCandidates(parts, locations, segments.length);
		for (const i of candidates) {
			const pair = parts.length > 1 && candidates.has(i + 1) && segments[i + 1].start - segments[i].end <= 3;
			for (let last = i; last <= (pair ? i+1 : i); last++) {
				const window = last === i ? tokens[i] : tokens[i].concat(tokens[last]);
				const freq = new Map<string, number>();
				for (const t of window) if (weights.has(t)) freq.set(t, (freq.get(t) ?? 0) + 1);
				let score = 0;
				for (const [t, f] of freq) score += weights.get(t)! * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * window.length / avg));
				if (` ${window.join(" ")} `.includes(` ${phrase} `)) score += 20;
				const key = i + last;
				if (score > (best.get(key)?.score ?? -Infinity)) best.set(key, hit(i, last, score));
			}
		}
	}
	const results = [...best.values()];
	return pickDistinct(results.sort((a,b) => b.score - a.score || a.start - b.start), limit,
		(a,b) => a.start < b.end && a.end > b.start);
}

function speechCandidates(parts: string[], locations: Map<string, number[]>, total: number) {
	const candidates = new Set<number>(), weights = new Map<string, number>();
	for (const term of new Set(parts)) {
		if (locations.has(term)) weights.set(term, 1);
		else if (term.length >= 4) for (const word of locations.keys()) {
			if (!weights.has(word) && similar(term, word)) weights.set(word, 0.55);
		}
	}
	for (const [word, weight] of weights) {
		const indices = locations.get(word)!;
		for (const i of indices) candidates.add(i);
		const count = indices.length;
		weights.set(word, Math.log(1 + (total - count + 0.5) / (count + 0.5)) * weight);
	}
	return { candidates, weights };
}

// Extractive, not a generated summary. Sample non-empty 45 s buckets in
// chronological order, retaining both ends even on multi-hour recordings.
export function speechDigest(segments: Segment[], start: number) {
	const label = "[machine-generated ASR digest; verify exact wording/tone with native audio/frames]";
	if (!segments.length) return label + "\nNo indexed speech; not proof of silence.";
	const buckets = new Map<number, string>();
	for (const s of segments) {
		const i = Math.floor((s.start - start) / 45);
		const line = buckets.get(i) ?? `[${Number(s.start.toFixed(3))}s]`;
		if (line.length < 5600) buckets.set(i, line + " " + s.text.replace(/\s+/g, " "));
	}
	const lines = [...buckets.values()], count = Math.min(lines.length, 48);
	const width = Math.floor(5600 / count) - 1;
	return [label, ...Array.from({ length: count }, (_, i) => {
		const line = lines[Math.round(i * (lines.length - 1) / Math.max(1, count - 1))];
		if (line.length <= width) return line;
		const space = line.lastIndexOf(" ", width - 1);
		return line.slice(0, space > width / 2 ? space : width - 1) + "…";
	})].join("\n");
}

const fasterWhisper = `
import json, sys
from faster_whisper import WhisperModel, BatchedInferencePipeline
model = WhisperModel(sys.argv[2], device='cuda', compute_type='float16', local_files_only=True)
segments, _ = BatchedInferencePipeline(model=model).transcribe(sys.argv[1], beam_size=1, batch_size=16,
    vad_filter=True, without_timestamps=False, word_timestamps=False)
print(json.dumps([dict(start=s.start, end=s.end, text=s.text) for s in segments]))
`;

// Align the overlapping phrases, not just identical segments. The left
// transcript may invent a different ending where its audio was cut short.
function seam(left: Segment, right: Segment) {
	const tokens = (s: string) => [...s.matchAll(/[\p{L}\p{N}]+/gu)];
	// Only the tail/head can overlap. Bound comparisons on repetitive speech.
	const a = tokens(left.text).slice(-48), b = tokens(right.text).slice(0, 49);
	let best = 0, i = 0, j = 0;
	for (let x = 0; x < a.length; x++) {
		for (let y = 0; y < b.length; y++) {
			let n = 0;
			while (a[x+n] && y+n < 48 && b[y+n] && a[x+n][0].toLowerCase() === b[y+n][0].toLowerCase()) n++;
			if (n > best) { best = n; i = x; j = y; }
		}
	}
	if (!best || (best < 3 && (j || i + best !== a.length))) return;
	if (j + best === b.length) {
		left.end = Math.max(left.end, right.end);
		right.text = "";
	} else if (i + best === a.length) right.text = right.text.slice(b[j + best].index);
	else left.text = left.text.slice(0, a[i].index).trim();
}

function mergeSpeech(chunks: { offset: number; from: number; to: number; rows: Segment[] }[]) {
	const out: Segment[] = [];
	for (const { offset, from, to, rows } of chunks) {
		const previous = out.at(-1);
		for (const row of rows) {
			const start = offset + row.start, end = offset + row.end;
			if (end <= from || start >= to || end <= start) continue;
			const next = { start, end, text: row.text.trim() };
			if (previous && previous === out.at(-1) && previous.end > start) {
				seam(previous, next);
				if (!previous.text) out.pop();
			}
			if (next.text) out.push(next);
		}
	}
	return out.sort((a, b) => a.start - b.start);
}

// Probe only the private, range-limited PCM. Silence can look confidently
// English to Whisper, so try the middle before committing to a language.
async function detectLanguage(cli: string, turbo: string, wav: string, seconds: number, signal?: AbortSignal) {
	const sample = wav + ".probe.wav";
	const first = seconds >= 60 ? Math.floor(seconds * 0.15) : 0;
	const middle = Math.max(0, Math.min(seconds - 30, Math.floor(seconds / 2)));
	for (const offset of [first, middle]) {
		const log = await run(process.env.FFMPEG || "ffmpeg", ["-nostdin", "-y", "-ss", ffmpegTime(offset), "-t", "30", "-f", "wav", "-i", wav,
			"-af", "volumedetect", "-c:a", "pcm_s16le", sample], "Language sample", signal, 30_000, { diagnostics: true });
		const volume = Number(/mean_volume:\s*(-?[\d.]+) dB/.exec(log)?.[1]);
		if (volume > -50) break;
		if (middle <= offset && /max_volume: -91\.0 dB/.test(log)) {
			// Turbo can invent words even on digital silence. Check the full range
			// before returning empty: two silent excerpts don't rule out speech.
			const full = seconds < 30 ? log : await run(process.env.FFMPEG || "ffmpeg", ["-nostdin", "-nostats", "-f", "wav", "-i", wav,
				"-af", "volumedetect", "-f", "null", "-"], "Silence check", signal, 30_000, { diagnostics: true });
			if (/max_volume: -91\.0 dB/.test(full)) return null;
		}
		if (middle <= offset) break;
	}
	const log = await run(cli, ["-m", turbo, "-dl", "-f", sample], "Whisper language detection", signal, 30_000, { diagnostics: true });
	const match = /auto-detected language:\s*([a-z]{2,3})\s*\(p\s*=\s*([\d.]+)\)/i.exec(log);
	return match && Number(match[2]) >= 0.75 ? match[1].toLowerCase() : "auto";
}

const englishOnly = /\.en(?:-[^.]+)?\.bin$/i;
const autoLanguage = (model: string) => process.platform === "linux" && !englishOnly.test(model);

async function whisper(cli: string, fallback: string, turbo: string | undefined, wav: string, signal?: AbortSignal) {
	// The decoder always writes mono 16 kHz s16. Use size only to choose
	// whole-second seams; the last worker reads through EOF.
	const seconds = Math.floor(statSync(wav).size / 32_000);
	const language = turbo ? await detectLanguage(cli, turbo, wav, seconds, signal) : autoLanguage(fallback) ? "auto" : "en";
	if (language === null) return [];
	const model = turbo && language !== "en" ? turbo : fallback;
	// Keep Metal enabled. M4 Max: three turbo-q5 workers edged out two;
	// four increased contention. The smaller base.en benefits from four.
	const cores = availableParallelism();
	const workers = process.platform === "darwin" && seconds > 180
		? Math.min(model === turbo ? 3 : 4, Math.floor(cores / 2) || 1, Math.ceil(seconds / 90)) : 1;
	const threads = Math.min(4, Math.floor(cores / workers));
	const chunks = await videoPool(workers, workers, signal, async (i, stop) => {
		const from = Math.floor(i * seconds / workers);
		const to = i + 1 === workers ? Infinity : Math.floor((i + 1) * seconds / workers);
		const offset = Math.max(0, from - 2);
		const file = workers === 1 ? wav : wav + "." + i + ".wav";
		if (workers > 1) {
			await run(process.env.FFMPEG || "ffmpeg", ["-nostdin", "-v", "error", "-xerror", "-ss", ffmpegTime(offset), "-f", "wav", "-i", wav,
				...(Number.isFinite(to) ? ["-t", ffmpegTime(to + 2 - offset)] : []), "-c:a", "pcm_s16le", file], "Chunk decode", stop);
		}
		await run(cli, ["-m", model, "-f", file, ...(workers > 1 ? ["-t", String(threads)] : []),
			"-bs", "1", "-bo", "1", "-nf", "-l", language, "-oj", "-of", file], "Whisper ASR", stop, 600_000, { threads: workers > 1 ? threads : 1 });
		const result: { transcription: { offsets: { from: number; to: number }; text: string }[] } = JSON.parse(readFileSync(file + ".json", "utf8"));
		const rows = result.transcription.map(s => ({ start: s.offsets.from / 1000, end: s.offsets.to / 1000, text: s.text }));
		return { offset, from, to, rows };
	}, 630_000);
	return workers === 1 ? chunks[0].rows : mergeSpeech(chunks);
}

interface Engine {
	backend: string;
	note?: string;
	models: string[];
	preflight?: (signal?: AbortSignal) => Promise<string>;
	transcribe: (wav: string, signal?: AbortSignal) => Promise<Segment[]>;
}
const filesIn = (cwd: string, pattern: string) => existsSync(cwd) ? globSync(pattern, { cwd }).map(file => join(cwd, file)).filter(existsSync) : [];
function engines() {
	const choices: Engine[] = [], missing: string[] = [];
	const home = homedir();
	if (process.platform === "linux") {
		const python = process.env.VIDEO_READ_FASTER_WHISPER_PYTHON ||
			[".venvs/faster-whisper", ".local/share/uv/tools/faster-whisper"].map(p => join(home, p, "bin/python")).find(existsSync) ||
			executable("python3");
		const modelCaches = [...new Set([
			process.env.HF_HUB_CACHE,
			join(process.env.HF_HOME || join(home, ".cache/huggingface"), "hub"),
			join(home, ".cache/faster-whisper"),
		].filter((dir): dir is string => Boolean(dir)))];
		const models = ["mobiuslabsgmbh--faster-whisper-large-v3-turbo", "Systran--faster-whisper-large-v3", "Systran--faster-whisper-base.en"];
		const model = process.env.VIDEO_READ_FASTER_WHISPER_MODEL || models.flatMap(name =>
			modelCaches.flatMap(cache => filesIn(join(cache, `models--${name}`, "snapshots"), "*/model.bin"))).map(dirname)[0];
		if (python && model && existsSync(join(model, "model.bin"))) {
			const libs = filesIn(join(dirname(python), "../lib"), "python*/site-packages/nvidia/*/lib");
			const env = libs.length ? { LD_LIBRARY_PATH: [...libs, process.env.LD_LIBRARY_PATH].filter(Boolean).join(delimiter) } : {};
			const check = "from faster_whisper import WhisperModel, BatchedInferencePipeline\nimport ctypes\nctypes.CDLL('libcudnn.so.9')";
			choices.push({ backend: "faster-whisper-cuda", models: [join(model, "model.bin")],
				preflight: signal => run(python, ["-I", "-c", check], "CUDA preflight", signal, 30_000, { env }),
				transcribe: async (wav, signal) => JSON.parse(await run(python, ["-I", "-c", fasterWhisper, wav, model], "CUDA ASR", signal, 600_000, { env })) });
		} else if (python) missing.push("Local faster-whisper model not found. Set VIDEO_READ_FASTER_WHISPER_MODEL to a directory containing model.bin.");
		else if (model) missing.push("Python not found. Set VIDEO_READ_FASTER_WHISPER_PYTHON.");
	}
	const cli = process.env.WHISPER_CLI || executable("whisper-cli");
	if (cli) {
		const dirs = [".cache/whisper", ".local/share/whisper.cpp/models", ".local/share/whisper"].map(dir => join(home, dir));
		if (process.platform === "darwin") dirs.push("/opt/homebrew/share/whisper-cpp", "/usr/local/share/whisper-cpp");
		const find = (...names: string[]) => names.flatMap(name => dirs.map(dir => join(dir, `ggml-${name}.bin`))).find(existsSync);
		// An explicit model pin takes precedence over local model discovery.
		const pinned = process.env.VIDEO_READ_WHISPER_MODEL || process.env.WHISPER_MODEL;
		let turbo: string | undefined;
		if (process.platform === "darwin") {
			if (pinned) turbo = /ggml-large-v3-turbo.*\.bin$/.test(pinned) ? pinned : undefined;
			else turbo = find("large-v3-turbo-q5_0", "large-v3-turbo") ??
				dirs.flatMap(cwd => filesIn(cwd, "ggml-large-v3-turbo*.bin"))[0];
		}
		const fallback = pinned || find("base.en") || turbo || find("large-v3-turbo-q5_0", "large-v3-turbo", "base", "small.en");
		if (fallback && existsSync(fallback)) choices.push({ backend: "whisper-cli",
			note: process.platform === "linux" && englishOnly.test(fallback) ? "English-only backend" : undefined,
			models: turbo && turbo !== fallback ? [fallback, turbo] : [fallback],
			transcribe: (wav, signal) => whisper(cli, fallback, turbo, wav, signal) });
		else missing.push("Local whisper-cli model not found. Set VIDEO_READ_WHISPER_MODEL to a local GGML model.");
	}
	return { choices, missing };
}

// Keep utterances that also contain a sound cue, but not standalone cues.
function intelligible(text: string) {
	const withoutCues = text.replace(/[\[(]\s*(?:blank[_ ]audio|(?:instrumental )?music(?: playing)?|applause|silence)\s*[\])]/gi, "");
	return /[\p{L}\p{N}]/u.test(withoutCues);
}

const validSegment = (s: Segment) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start && typeof s.text === "string";
export async function searchVideoSpeech(opts: Search & { stream?: number }): Promise<SpeechResult> {
	validate(opts);
	const { start = 0, end, signal, stream = 0, limit = 8 } = opts;
	if (!Number.isSafeInteger(stream) || stream < 0 || stream > 0x7fffffff) throw new VideoError("Invalid audio stream");
	const slice = start > 0 || end !== undefined;
	const { choices, missing } = engines();
	const indexes = choices.map(engine => {
		// Key both candidate models so warm reads need no language probe.
		const version = ["speech-v4-vad", stream, engine.backend, ...engine.models.map(path => {
			const { size, mtimeMs } = statSync(path);
			return [path, size, mtimeMs];
		})];
		// Don't reuse multilingual CLI transcripts previously forced to English.
		if (engine.backend === "whisper-cli" && autoLanguage(engine.models[0])) version.push("auto");
		return { ...engine, path: cachePath(opts, version), version };
	});
	function result({ backend, note }: Engine, segments: Segment[], warm: boolean) {
		const totalSegments = segments.length;
		if (!totalSegments) note = (note ? note + ". " : "") + 'No intelligible speech detected in this range; use storyboard or kind:"text".';
		const digest = totalSegments && opts.query.trim() === "*" ? speechDigest(segments, start) : undefined;
		return { hits: totalSegments ? speechHits(segments, opts.query, limit) : [], digest, backend, note, cached: warm, totalSegments, segments };
	}
	// An exact index, even an empty one, takes precedence over any full transcript.
	for (const engine of indexes) {
		const rows = cached(engine.path, validSegment);
		if (rows) return result(engine, rows, true);
	}
	let fallback: { engine: Engine; segments: Segment[] } | undefined;
	if (slice) for (const engine of indexes) {
		const full = cachePath({ ...opts, start: 0, end: undefined }, engine.version);
		const rows = cached(full, validSegment);
		if (!rows) continue;
		const stop = end ?? Infinity;
		const selected = rows.filter(s => s.start < stop && s.end > start);
		const whole = (s: Segment) => s.start >= start && s.end <= stop;
		if (selected.every(whole)) return result(engine, selected, true);
		// No word offsets: transcribe the slice. If that fails, keep the true
		// bounds of overlapping context only when we also have whole segments.
		if (!fallback && selected.some(whole)) fallback = { engine, segments: selected };
	}
	const failures: string[] = [];
	function failed(err: unknown) {
		signal?.throwIfAborted();
		failures.push(err instanceof VideoError ? err.message : "Local ASR failed");
	}
	// Check cold CUDA dependencies before writing up to 1 GiB of PCM. Keep CLI fallback.
	if (indexes[0]?.preflight) {
		try { await indexes[0].preflight(signal); }
		catch (err) { failed(err); indexes.shift(); }
	}
	if (indexes.length) {
		const dir = mkdtempSync(join(directory(), "asr-"));
		const wav = join(dir, "audio.wav");
		try {
			// Align to the same file-relative clock as video, including delayed
			// audio tracks and discontinuities. Do not copy tags or chapters.
			const decode = (strict: string[]) => run(process.env.FFMPEG || "ffmpeg", ["-nostdin", "-y", "-v", "error", ...strict, "-filter_threads", "1", "-threads", "1", "-protocol_whitelist", "file", "-format_whitelist",
				"mov,matroska,avi,wav,mp3,ogg,flac,aac,aiff,caf,asf,mpeg,mpegts,flv", "-ss", ffmpegTime(start), "-i", resolve(opts.file),
				"-map", `0:a:${stream}`, "-vn", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
				"-af", "aresample=16000:async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
				...(end === undefined ? [] : ["-t", ffmpegTime(end - start)]), "-fs", "1073741824", wav], "Audio stream decode", signal, 120_000);
			// MPEG-PS seeks can start mid-frame, and broadcast captures drop packets. A gap is silence.
			await decode(["-xerror"]).catch(err => {
				signal?.throwIfAborted();
				if (!/failed$/.test(err.message)) throw err;
				return decode([]);
			});
			if (statSync(wav).size >= 1073741824) throw new VideoError("Audio too long. Search a shorter interval.");
			for (const engine of indexes) {
				let segments: Segment[];
				try {
					segments = (await engine.transcribe(wav, signal)).map(s => ({ start: start + Math.max(0, s.start),
						end: Math.min(end ?? Infinity, start + s.end), text: s.text.trim() })).filter(s => validSegment(s) && intelligible(s.text));
				} catch (err) { failed(err); continue; }
				signal?.throwIfAborted();
				save(engine.path, segments);
				return result(engine, segments, false);
			}
		} finally { rmSync(dir, { recursive: true, force: true }); }
	}
	if (fallback) {
		const { engine, segments } = fallback;
		const note = [engine.note, ...failures, "Full transcript segments may include words outside the requested window."].filter(Boolean).join("; ");
		return result({ ...engine, note }, segments, true);
	}
	return { hits: [], totalSegments: 0, backend: "unavailable", cached: false,
		unavailable: failures.join("; ") || missing.join(" ") ||
			"Install whisper-cli and set VIDEO_READ_WHISPER_MODEL to a local GGML model, or configure faster-whisper CUDA." };
}

const visionSource = `
import Foundation
import Vision
while let line = readLine() {
    try autoreleasepool {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        request.usesLanguageCorrection = false
        guard let data = Data(base64Encoded: line) else { exit(1) }
        try VNImageRequestHandler(data: data, options: [:]).perform([request])
        let lines = (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
        print(String(decoding: try JSONEncoder().encode(lines), as: UTF8.self))
    }
}
`;
const visionHash = createHash("sha256").update(visionSource).digest("hex").slice(0, 16);
let visionCompileFailed = false;
async function vision(signal?: AbortSignal) {
	const path = join(directory("bin"), `vision-ocr-${visionHash}`);
	if (existsSync(path)) return path;
	if (visionCompileFailed || !executable("swiftc")) return;
	const temp = path + "." + randomUUID();
	try {
		// /usr/bin/swiftc is a GUI installer stub when Command Line Tools are missing.
		await run("xcode-select", ["-p"], "Developer tools check", signal, 2000);
		await run("swiftc", ["-", "-o", temp], "Vision compiler", signal, 90_000, { input: visionSource });
		renameSync(temp, path);
		return path;
	} catch {
		signal?.throwIfAborted();
		visionCompileFailed = true;
	} finally { rmSync(temp, { force: true }); }
}

// Rolling six-second sums suppress I-frame spikes. Low-motion runs tend to
// contain slates; sustained high bitrate catches cuts and detailed objects.
function candidates(start: number, end: number, count: number, seconds: number[]) {
	const windows: { t: number; size: number }[] = [];
	let sum = 0;
	for (let i = 0; i < seconds.length; i++) {
		sum += seconds[i] - (seconds[i - 6] ?? 0);
		if (i >= 5 && sum > 0) windows.push({ t: start + i - 2, size: sum });
	}
	// Reserve at least a quarter for uniform coverage, even on short clips.
	const overlap = (a: number, b: number) => Math.abs(a-b) < 8;
	const ranked = windows.sort((a, b) => a.size - b.size).map(w => w.t);
	const times = pickDistinct(ranked, Math.min(Math.floor(count / 2), Math.floor((end - start) / 24)), overlap);
	pickDistinct(ranked.reverse(), times.length + Math.floor(count / 4), overlap, times);
	const remaining = count - times.length;
	for (let i = 0; i < remaining; i++) times.push(start + (i + 0.5) * (end - start) / remaining);
	return times.sort((a, b) => a - b);
}

async function extract(opts: Search & { meta?: VideoMeta }, count: number) {
	const file = resolve(opts.file);
	const { signal, start = 0 } = opts;
	const meta = opts.meta ?? await probeVideo(file, signal);
	const end = Math.min(opts.end ?? Infinity, meta.duration ?? Infinity);
	if (!Number.isFinite(end) || end - start > 86400) throw new VideoError("Set an OCR search interval of at most 24 hours");
	if (end <= start) return [];
	const bins = end - start >= 24 && count >= 3 ? await packetBins(file, meta, { start, end }, signal).catch(() => {
		signal?.throwIfAborted();
		return []; // Uniform coverage without packet stats.
	}) : [];
	const times = candidates(start, end, count, bins.slice(0, Math.floor(end - start)).map(b => b.bytes));
	const maxEdge = Math.max(1, Math.min(1280, Math.floor(720 * Math.max(meta.width, meta.height) / meta.height)));
	return readSparseJpegs(file, meta, [...new Set(times)], end, { maxEdge, horizon: 2 }, signal);
}

function textScorer(query: string) {
	const terms = words(query), needle = terms.join(""), normalized = fold(needle);
	return (tokens: string[], joined: string) => {
		let score = 0;
		if (!needle) score = Math.min(40, joined.length) / 40;
		else if (joined.includes(needle)) score = 1;
		else if (needle.length >= 3 && fold(joined).includes(normalized)) score = 0.95;
		else {
			const folded = tokens.map(fold);
			const matched = terms.filter(q => folded.some(t => similar(fold(q), t))).length;
			if (matched * 2 >= terms.length) score = 0.8 * matched / terms.length;
			// OCR often splits a plate or hyphenates a card across lines.
			for (let i = 0; i < folded.length && score < 0.85; i++) {
				let phrase = "";
				for (let j = i; j < folded.length && phrase.length < normalized.length + 2; j++) {
					phrase += folded[j];
					if (similar(normalized, phrase) && (terms.length === 1 || matched === terms.length)) { score = 0.85; break; }
				}
			}
		}
		return score;
	};
}

function textHits(cards: Card[], query: string, limit: number) {
	const scorers = alternatives(query).map(textScorer);
	const results: TextResult["hits"] = [];
	const seen = new Set<string>();
	for (const card of cards) {
		const tokens = words(card.text), joined = tokens.join("");
		if (!joined || seen.has(joined)) continue;
		seen.add(joined);
		const score = Math.max(0, ...scorers.map(score => score(tokens, joined)));
		if (score) results.push({ ...card, source: "ocr", score });
	}
	results.sort((a,b) => b.score - a.score || a.pts - b.pts);
	return query.includes("|") ? pickDistinct(results, limit, (a,b) => a.pts === b.pts) : results.slice(0, limit);
}

async function recognize(bin: string, swift: boolean, frames: { jpeg: string }[], signal?: AbortSignal) {
	if (!frames.length) return [];
	const dir = swift ? undefined : mkdtempSync(join(directory(), "ocr-"));
	try {
		async function batch(first: number, end: number, stop?: AbortSignal) {
			const chunk = frames.slice(first, end);
			const input = chunk.map(({ jpeg }, i) => {
				if (!dir) return jpeg;
				const path = join(dir, `${first+i}.jpg`);
				writeFileSync(path, jpeg, "base64");
				return path;
			}).join("\n") + "\n";
			const out = await run(bin, swift ? [] : ["stdin", "stdout", "--psm", "11"], "OCR", stop, 90_000, { input });
			// Form feeds separate pages, including blank first/last pages. Never trim them.
			const texts: string[] = swift ? (out.trim() ? out.trim().split("\n").map(line => JSON.parse(line).join(" ")) : []) : out.split("\f");
			if (texts.length !== chunk.length) throw new VideoError("Incomplete OCR index");
			return texts;
		}
		// Cold Vision model initialization contends across processes. Start one before sharding.
		const warm = swift ? await batch(0, 1, signal) : [];
		const n = Math.min(swift ? 4 : 5, frames.length - warm.length);
		const edge = (i: number) => warm.length + Math.floor(i * (frames.length - warm.length) / n);
		const chunks = await videoPool(n, 5, signal, (i, stop) => batch(edge(i), edge(i+1), stop), 90_000);
		return warm.concat(...chunks);
	} finally { if (dir) rmSync(dir, { recursive: true, force: true }); }
}

export async function searchVideoText(opts: Search & { maxCandidates?: number; meta?: VideoMeta }): Promise<TextResult> {
	validate(opts);
	const { signal, maxCandidates = 64, limit = 8 } = opts;
	if (!Number.isSafeInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 256) throw new VideoError("Invalid OCR candidate budget");
	const swift = process.platform === "darwin" ? await vision(signal) : undefined;
	const bin = swift || executable("tesseract");
	const backend = swift ? "vision" : "tesseract";
	if (!bin) return { hits: [], indexedFrames: 0, cached: false, backend: "unavailable",
		unavailable: "Install macOS Command Line Tools for Vision OCR or install tesseract." };
	const path = cachePath(opts, ["ocr-v4", "first-playable-video", maxCandidates, backend, swift ? visionHash : statSync(bin).mtimeMs]);
	const existing = cached<Card>(path, c => Number.isFinite(c.pts) && typeof c.text === "string");
	let cards = existing;
	if (!cards) {
		const frames = await extract(opts, maxCandidates);
		const texts = await recognize(bin, !!swift, frames, signal);
		cards = frames.map((f, i) => ({ pts: f.timestamp, text: texts[i].replace(/\s+/g, " ").trim().slice(0, 2048) }));
		signal?.throwIfAborted();
		save(path, cards);
	}
	return { hits: textHits(cards, opts.query, limit), indexedFrames: cards.length, backend, cached: !!existing };
}
