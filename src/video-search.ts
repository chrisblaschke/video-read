// Discovery leads only. The caller authorizes a local file. Never pass its path to
// an inference engine: the only inputs to OCR/ASR are decoded JPEGs or PCM.
import { aborted, throwIfAborted, VideoError } from "./errors.ts";
import { execFile, spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import {
	accessSync, closeSync, constants, existsSync, fstatSync, globSync, lstatSync, mkdirSync, mkdtempSync, openSync,
	readFileSync, readSync, readdirSync, renameSync, rmSync, statSync, utimesSync, writeFileSync,
} from "node:fs";
import { availableParallelism, homedir, release, tmpdir } from "node:os";
import { delimiter, dirname, join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { ffmpegTime } from "./media-audio.ts";
import { gate, probeVideo, readKeyframes, readSparseJpegs, videoPool, videoWorkers, type VideoMeta } from "./video-frames.ts";
import { packetScan, pickDistinct } from "./video-events.ts";

interface Search {
	file: string; query: string; start?: number; end?: number; limit?: number; signal?: AbortSignal;
}
interface Status { cached: boolean; backend: string; unavailable?: string }
// Word start times, when the backend has them. Joined words spell the text.
type Word = [start: number, text: string];
interface Segment { start: number; end: number; text: string; words?: Word[] }
interface Card { pts: number; text: string }
interface SpeechResult extends Status {
	hits: { start: number; end: number; at?: number; score: number; snippet: string; label: "machine_asr_lead" }[];
	totalSegments: number; segments?: Segment[]; digest?: string; note?: string;
}
interface TextResult extends Status {
	hits: (Card & { score: number; source: "ocr"; snippet: string })[];
	indexedFrames: number;
}

function validate({ start = 0, end, limit = 8, signal, query }: Search) {
	throwIfAborted(signal);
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
	{ input, threads = 1, diagnostics = false, env }: { input?: string | Buffer | (() => Promise<string>); threads?: number; diagnostics?: boolean; env?: NodeJS.ProcessEnv } = {}) {
	throwIfAborted(signal);
	return new Promise<string>((ok, fail) => {
		const proc = execFile(bin, args, { signal, timeout, killSignal: "SIGKILL", maxBuffer: 48 * 1024 ** 2,
			env: { ...process.env, ...env, HF_HUB_OFFLINE: "1", OMP_THREAD_LIMIT: String(threads) } }, (err, stdout, stderr) => {
			// Never surface argv, decoder diagnostics, or media bytes to tool history.
			if (signal?.aborted) return fail(aborted(signal));
			if (err) {
				if (err.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") return fail(new VideoError(`${task} exceeded output limit`));
				if (err.killed || err.code === "ETIMEDOUT") return fail(new VideoError(`${task} timed out`));
				if (task === "faster-whisper") {
					if (err.code === "ENOENT" || err.code === "EACCES") return fail(new VideoError("Python not found; check VIDEO_READ_FASTER_WHISPER_PYTHON"));
					if (/No module named ['"]faster_whisper['"]/.test(stderr))
						return fail(new VideoError("Python module faster_whisper not found; set VIDEO_READ_FASTER_WHISPER_PYTHON to the interpreter with faster-whisper installed"));
					const cpu = /CPU limit: (.*)$/m.exec(stderr);
					if (cpu) return fail(new VideoError(`${/^(?:no CUDA device|cuDNN 9 not found|CUDA failed)$/.exec(cpu[1])?.[0] ?? "CUDA unavailable"}, and CPU speech search takes at most ${cpuSeconds} s. Set start and end`));
					// The exception class is safe to show. Its message may not be.
					const kind = [...stderr.matchAll(/\b(\w+(?:Error|Exception)):/g)].at(-1)?.[1];
					return fail(new VideoError(`faster-whisper failed${kind ? ` (${kind})` : ""}. Retrying will not help: check its installation`));
				}
				return fail(new VideoError(`${task} failed`));
			}
			ok(diagnostics ? stdout + "\n" + stderr : stdout);
		});
		proc.stdin?.on("error", () => {});
		if (typeof input !== "function") proc.stdin?.end(input);
		// A child that asks for its input, by printing a line, can load a model meanwhile.
		else proc.stdout?.once("data", () => input().then(text => proc.stdin?.end(text), err => { proc.kill("SIGKILL"); fail(err); }));
	});
}

// Ignore accents, which queries and OCR often drop, on Latin, Greek and Cyrillic letters.
const plain = (s: string) => s.normalize("NFKC").toLowerCase().normalize("NFD").replace(/[\u0300-\u036f]/g, "").normalize("NFC");
const words = (s: string): string[] => plain(s).match(/[\p{L}\p{N}]+/gu) ?? [];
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

// "twenty-five" and "25" should match whichever form ASR or the query uses.
const units = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(" ");
const tens = "twenty thirty forty fifty sixty seventy eighty ninety".split(" ");
function numbers(tokens: string[]) {
	const out: { word: string; first: number; last: number }[] = [];
	let n: number | undefined;
	for (const [i, word] of tokens.entries()) {
		const unit = units.indexOf(word), ten = tens.indexOf(word);
		if (n && word === "hundred" && n < 10) n *= 100;
		else if (n && word === "thousand" && n < 1000) n *= 1000;
		else if (n && unit > 0 && (n % 100 === 0 || (unit < 10 && n % 100 >= 20 && n % 10 === 0))) n += unit;
		else if (n && ten >= 0 && n % 100 === 0) n += 20 + 10 * ten;
		else {
			n = unit >= 0 ? unit : ten >= 0 ? 20 + 10 * ten : undefined;
			out.push({ word: n === undefined ? word : String(n), first: i, last: i });
			continue;
		}
		out[out.length - 1] = { word: String(n), first: out.at(-1)!.first, last: i };
	}
	return out;
}
const spoken = (text: string) => numbers(words(text)).map(t => t.word);

// Center a bounded excerpt on the match: a dense screen can hold thousands of characters.
function excerpt(text: string, queries: string[], width = 240) {
	const raw = [...text.matchAll(/[\p{L}\p{N}\p{M}]+/gu)].map(m => ({ index: m.index, end: m.index + m[0].length, word: words(m[0]).join("") }));
	const tokens = numbers(raw.map(t => t.word)).map(({ word, first, last }) => ({ word, index: raw[first].index, end: raw[last].end }));
	let from: number | undefined, to = 0, best = 0;
	for (const query of queries) {
		const terms = [...new Set(spoken(query))];
		const matched = tokens.flatMap(t => {
			let term = terms.indexOf(t.word), weight = 1;
			if (term < 0) { term = terms.findIndex(q => similar(fold(q), fold(t.word)) || inflected(q, t.word)); weight = 0.9; }
			return term < 0 ? [] : [{ ...t, term, weight }];
		});
		// Prefer the span covering most query words.
		for (const [i, first] of matched.entries()) {
			const near = matched.slice(i, i + 64).filter(t => t.end - first.index <= width);
			const weights = new Map<number, number>();
			for (const t of near) weights.set(t.term, Math.max(t.weight, weights.get(t.term) ?? 0));
			const score = [...weights.values()].reduce((a, b) => a + b, 0) / terms.length;
			if (score > best) { best = score; from = first.index; to = near.at(-1)!.end; }
		}
	}
	// OCR splits and joins words: "W-392 DB" matches w392db.
	if (best < 0.9) {
		let joined = "";
		const offsets = tokens.map(t => { const at = joined.length; joined += fold(words(text.slice(t.index, t.end)).join("")); return at; });
		for (const query of queries) {
			const needle = fold(words(query).join("")), at = needle ? joined.indexOf(needle) : -1;
			if (at < 0) continue;
			from = tokens[offsets.findLastIndex(n => n <= at)].index;
			to = tokens[offsets.findLastIndex(n => n < at + needle.length)].end;
			break;
		}
	}
	const start = from === undefined ? 0 : Math.max(0, Math.min(from, from - Math.floor((width - (to - from)) / 2), text.length - width));
	return { from, snippet: text.slice(start, start + width) };
}

function speechHits(segments: Segment[], query: string, limit: number) {
	const queries = alternatives(query), phrases = queries.map(spoken);
	const hit = (i: number, last: number, score: number) => ({ i, last, start: segments[i].start, end: segments[last].end, score });
	// Outline/browse requests need evenly spaced examples, not a ranked index.
	const browse = () => {
		const n = Math.min(limit, segments.length);
		return Array.from({ length: n }, (_, i) => Math.floor(i * segments.length / n)).map(i => show(hit(i,i,1)));
	};
	function show({ i, last, ...bounds }: ReturnType<typeof hit>) {
		const rows = segments.slice(i, last + 1), timed = rows.every(s => s.words) ? rows.flatMap(s => s.words!) : [];
		const joined = timed.map(w => w[1]).join("");
		const { from, snippet } = excerpt(joined.trim() || rows.map(s => s.text).join(" "), queries);
		let left = (from ?? NaN) + joined.length - joined.trimStart().length;
		const at = timed.find(w => (left -= w[1].length) < 0)?.[0];
		return { ...bounds, ...(at === undefined ? {} : { at }), snippet, label: "machine_asr_lead" as const };
	}
	if (!phrases.length) return [];
	if (phrases.length === 1 && !phrases[0].length) return browse();
	// Share tokenization and word locations across alternatives. A word counts
	// once per segment for document frequency, even when spoken repeatedly.
	const locations = new Map<string, number[]>();
	const tokens = segments.map((s, i) => {
		const row = spoken(s.text);
		for (const word of new Set(row)) {
			const indices = locations.get(word);
			if (indices) indices.push(i);
			else locations.set(word, [i]);
		}
		return row;
	});
	const avg = tokens.reduce((n, row) => n + row.length, 0) / segments.length || 1;
	// Singles (even i+last) and adjacent pairs (odd) have unique keys.
	const best = new Map<number, ReturnType<typeof hit>>();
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
		(a,b) => a.start < b.end && a.end > b.start).map(show);
}

// Plurals, tenses and similar endings: "jump" finds "jumping".
function inflected(a: string, b: string) {
	let n = 0;
	while (n < a.length && a[n] === b[n]) n++;
	return n >= 4 && n >= Math.max(a.length, b.length) - 3 && n >= Math.min(a.length, b.length) - 1;
}

function speechCandidates(parts: string[], locations: Map<string, number[]>, total: number) {
	const candidates = new Set<number>(), weights = new Map<string, number>();
	for (const term of new Set(parts)) {
		const exact = locations.has(term);
		if (exact) weights.set(term, 1);
		if (term.length >= 4) for (const word of locations.keys()) {
			if (!weights.has(word) && (inflected(term, word) || (!exact && similar(term, word)))) weights.set(word, 0.55);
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

// Load the PCM here: PyAV releases have broken faster-whisper's own decoder.
// Without timestamp tokens the model decodes faster and drops fewer utterances;
// word alignment supplies the times. Low GPU memory and CPU are fallbacks.
// The model loads while FFmpeg writes the audio and while speech is located in it:
// "ready" asks for the audio once the imports have worked, and its path arrives on stdin.
const cpuSeconds = 900;
const fasterWhisper = `
import ctypes, json, os, sys, wave
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from ctranslate2 import get_cuda_device_count
from faster_whisper import WhisperModel, BatchedInferencePipeline, vad
reason = None
try:
    ctypes.CDLL('libcudnn.so.9')
    if not get_cuda_device_count(): reason = 'no CUDA device'
except OSError: reason = 'cuDNN 9 not found'
pool = ThreadPoolExecutor(8)
def load(device, kind):
    return WhisperModel(sys.argv[1], device=device, compute_type=kind, cpu_threads=8, local_files_only=True)
tries = [('cuda', 'float16', 16), ('cuda', 'int8_float16', 2), ('cpu', 'int8', 1)][2 if reason else 0:]
early = pool.submit(load, *tries[0][:2])
print('ready', flush=True)
path = sys.stdin.readline().rstrip('\\n')
if not path: os._exit(1)
with wave.open(path) as f:
    audio = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768

# Silero reads 32 ms at a time in order. Long audio is split between threads, each
# starting 64 s early to settle. Keep the speech probabilities for the word times below.
silero, step, probs = vad.get_vad_model(), 512, None
def locate(x, *rest):
    global probs
    if rest or x.ndim != 1: return silero(x, *rest)  # Older faster-whisper.
    if probs is None:
        n = len(x) // step
        parts = max(1, min(8, os.cpu_count() or 1, n // 4000))
        edges = [n * i // parts for i in range(parts + 1)]
        def part(i):
            first = max(0, edges[i] - 2000)
            return silero(x[first * step:edges[i + 1] * step].copy())[edges[i] - first:]
        with ThreadPoolExecutor(parts) as threads: probs = np.concatenate(list(threads.map(part, range(parts))))
    return probs
vad.get_vad_model = lambda: locate
if len(audio) <= ${cpuSeconds} * 16000 or not reason:
    try: vad.get_speech_timestamps(audio)
    except Exception: probs = None  # Transcription will repeat it and report the error.

for device, kind, batch in tries:
    if device == 'cpu' and len(audio) > ${cpuSeconds} * 16000:
        print('CPU limit: ' + reason, file=sys.stderr, flush=True)
        os._exit(1)
    try:
        model = early.result() if early else load(device, kind)
        pipeline = BatchedInferencePipeline(model=model)
        def transcribe(**options):
            segments, _ = pipeline.transcribe(audio, beam_size=1, batch_size=batch,
                without_timestamps=True, word_timestamps=True, **options)
            return [(s, [[float(w.start), float(w.end), w.word] for w in s.words or []]) for s in segments]
        rows = [w for _, words in transcribe(vad_filter=True) for w in words]
        break
    except (RuntimeError, ValueError): # ValueError: this GPU can't do float16.
        early = model = pipeline = None
        if device == 'cpu': raise
        if kind != 'float16': reason = 'CUDA failed'

# Speech from before and after long pauses shares a 30 s chunk and one language, so a French message
# in an English podcast can cost the English around it. Where speech went without words, try again
# with a chunk and a language for each stretch between pauses.
def recover():
    global rows
    packs, spoken = [], np.array([w[0] for w in rows])
    count = lambda a, b: int(((spoken >= a) & (spoken < b)).sum())
    for s in vad.get_speech_timestamps(audio, vad.VadOptions(max_speech_duration_s=30, min_silence_duration_ms=160)):
        a, b = s['start'] / 16000, s['end'] / 16000
        if not packs or packs[-1][0] + b - a > 30: packs.append([0, []])
        pack = packs[-1]
        pack[0] += b - a
        if pack[1] and a - pack[1][-1][1] < 2 and b - pack[1][-1][0] < 30: pack[1][-1][1] = b
        else: pack[1].append([a, b])
    retry = [clips for _, clips in packs if len(clips) > 1 and any(b - a > 2 and count(a, b) < (b - a) / 2 for a, b in clips)]
    if not retry: return
    found = transcribe(vad_filter=False, multilingual=True,
        clip_timestamps=[dict(start=a, end=b) for clips in retry for a, b in clips])
    for clips in retry:
        a, b = clips[0][0] - 0.1, clips[-1][1]
        words = [w for s, ws in found if s.avg_logprob > -0.6 for w in ws if a <= w[0] < b]
        if len(words) > 1.2 * count(a, b): rows = sorted([w for w in rows if not a <= w[0] < b] + words)
if probs is not None:
    try: recover()
    except (RuntimeError, TypeError, ValueError): pass  # An older faster-whisper, or no GPU memory left.

# Whisper stretches the word after a pause back over it, and ends the word before one early.
# Start each word where speech starts within it, and end it with the speech or the next word.
if probs is not None:
    p, tick = np.ravel(probs), step / 16000
    for i, row in enumerate(rows):
        start, end, _ = row
        after = rows[i + 1][0] if i + 1 < len(rows) else len(audio) / 16000
        first = int(start / tick)
        heard = np.flatnonzero(p[first:max(first + 1, int(np.ceil(end / tick)))] >= 0.2)
        if not len(heard): continue
        if heard[0]: row[0] = max(start, (first + heard[0]) * tick)
        last = first + heard[-1] + 1
        if end <= (last + 1) * tick:
            while last < len(p) and p[last] >= 0.35: last += 1
        row[1] = min(max(row[0] + 0.02, last * tick), max(end, after), end + 1)
print(json.dumps([[round(float(a), 2), round(float(b), 2), w] for a, b, w in rows]), flush=True)
os._exit(0)  # Skip slow teardown.
`;

// Sentences of roughly 3-10 seconds. Alignment can stretch a word over a pause.
export function sentences(rows: [number, number, string][]) {
	const out: Segment[] = [];
	let current: Segment | undefined;
	for (const [i, [start, stop, text]] of rows.entries()) {
		const end = Math.max(start + 0.02, Math.min(stop, start + 2));
		if (!current) out.push(current = { start, end, text: "", words: [] });
		current.words!.push([start, text]);
		current.end = Math.max(current.end, end);
		const next = rows[i + 1], length = current.end - current.start;
		if (!next || next[0] - end > 1 || length >= 10 || (length >= 3 && /[.?!\u2026\u3002\uff1f\uff01]["'\u201d\u2019)]*$/.test(text))) current = undefined;
	}
	for (const s of out) s.text = s.words!.map(w => w[1]).join("").trim();
	return out;
}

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

async function whisper(cli: string, fallback: string, turbo: string | undefined, wav: string, signal?: AbortSignal, detect = detectLanguage) {
	// The decoder always writes mono 16 kHz s16. Use size only to choose
	// whole-second seams; the last worker reads through EOF.
	const seconds = Math.floor(statSync(wav).size / 32_000);
	const language = turbo ? await detect(cli, turbo, wav, seconds, signal) : autoLanguage(fallback) ? "auto" : "en";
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

// Apple's recognizer runs on the Neural Engine, so it doesn't slow a language check on the GPU. On an
// M4 Max, two processes of up to four slices each were fastest.
async function appleSpeech(bin: string, wav: string, signal?: AbortSignal) {
	const seconds = statSync(wav).size / 32_000, slices = Math.max(1, Math.min(8, Math.round(seconds / 60)));
	const workers = Math.min(2, slices), edge = (i: number) => i === slices ? seconds + 1 : Math.floor(i * seconds / slices);
	const rows = await videoPool(workers, workers, signal, async (i, stop) => {
		const mine = Array.from({ length: slices }, (_, n) => n).slice(Math.ceil(i * slices / workers), Math.ceil((i + 1) * slices / workers));
		return JSON.parse(await run(bin, [wav, ...mine.flatMap(n => [String(edge(n)), String(edge(n + 1))])], "Apple speech", stop, 600_000));
	}, 630_000);
	return sentences(rows.flat());
}

interface Engine {
	backend: string;
	build?: string;
	note?: string;
	models: string[];
	// Call decode to write the WAV, once this backend looks usable.
	transcribe: (wav: string, decode: () => Promise<void>, signal?: AbortSignal) => Promise<Segment[]>;
}
const filesIn = (cwd: string, pattern: string) => existsSync(cwd) ? globSync(pattern, { cwd }).map(file => join(cwd, file)).filter(existsSync) : [];

// Environments that contain the module, then the default interpreter.
function pythons(module: string, pin?: string) {
	if (pin) return [pin];
	const share = process.env.XDG_DATA_HOME || join(homedir(), ".local/share"), home = homedir();
	const roots = [join(home, ".venvs"), process.env.UV_TOOL_DIR || join(share, "uv/tools"), join(share, "pipx/venvs"), join(home, ".local/pipx/venvs")];
	const envs = roots.flatMap(root => filesIn(root, "*")).concat([process.env.VIRTUAL_ENV, process.env.CONDA_PREFIX].filter(dir => dir !== undefined));
	const found = envs.filter(dir => filesIn(dir, `lib/python*/site-packages/${module}/__init__.py`).length).map(dir => join(dir, "bin/python"));
	return [...new Set([...found, executable("python3")])].filter(path => path !== undefined);
}

// CUDA wheels need their own directories on the loader path. One BLAS thread
// is faster than a spinning pool here, and far faster on a busy machine.
function pythonEnv(python: string) {
	const libs = filesIn(join(dirname(python), "../lib"), "python*/site-packages/nvidia/*/lib");
	return { OPENBLAS_NUM_THREADS: "1", ...(libs.length ? { LD_LIBRARY_PATH: [...libs, process.env.LD_LIBRARY_PATH].filter(Boolean).join(delimiter) } : {}) };
}

function engines() {
	const choices: Engine[] = [], missing: string[] = [];
	const home = homedir();
	if (process.platform === "linux") {
		const candidates = pythons("faster_whisper", process.env.VIDEO_READ_FASTER_WHISPER_PYTHON);
		const modelCaches = [...new Set([
			process.env.HF_HUB_CACHE,
			join(process.env.HF_HOME || join(home, ".cache/huggingface"), "hub"),
			join(home, ".cache/faster-whisper"),
		].filter((dir): dir is string => Boolean(dir)))];
		const models = ["mobiuslabsgmbh--faster-whisper-large-v3-turbo", "Systran--faster-whisper-large-v3", "Systran--faster-whisper-base.en"];
		const model = process.env.VIDEO_READ_FASTER_WHISPER_MODEL || [...models, "*faster*whisper*"].flatMap(name =>
			modelCaches.flatMap(cache => filesIn(cache, `models--${name}/snapshots/*/model.bin`))).map(dirname)[0];
		if (candidates.length && model && existsSync(join(model, "model.bin"))) {
			choices.push({ backend: "faster-whisper", models: [join(model, "model.bin")], async transcribe(wav, decode, signal) {
				let first: unknown, ready = false;
				for (const python of candidates) {
					try {
						const out = await run(python, ["-I", "-c", fasterWhisper, model], "faster-whisper", signal, 600_000,
							{ env: pythonEnv(python), threads: 8,
								input: async () => { ready = true; await decode(); return wav + "\n"; } });
						return sentences(JSON.parse(out.slice(out.indexOf("\n") + 1)));
					} catch (err) {
						throwIfAborted(signal);
						first ??= err;
						if (ready) break; // Only an environment that can't start is worth replacing.
					}
				}
				throw first;
			} });
		} else if (candidates.length) missing.push("Local faster-whisper model not found. Set VIDEO_READ_FASTER_WHISPER_MODEL to a directory containing model.bin.");
		else if (model) missing.push("Python not found. Set VIDEO_READ_FASTER_WHISPER_PYTHON.");
	}
	const cli = process.env.WHISPER_CLI || executable("whisper-cli");
	let spoken: ReturnType<typeof detectLanguage> | undefined;
	const detect: typeof detectLanguage = (...args) => spoken ??= detectLanguage(...args);
	// An explicit model pin takes precedence over local model discovery.
	const pinned = process.env.VIDEO_READ_WHISPER_MODEL || process.env.WHISPER_MODEL;
	let turbo: string | undefined;
	if (process.platform === "darwin" && !pinned && Number(release().split(".")[0]) >= 25) { // macOS 26
		choices.push({ backend: "apple-speech", build: sourceHash(speechSource) + release(), models: [],
			async transcribe(wav, decode, signal) {
				const bin = await swiftTool("video-read-speech", speechSource, signal);
				if (!bin) throw new VideoError("Apple speech needs Command Line Tools: xcode-select --install");
				await decode();
				// Most speech searches are English, so transcribe while Whisper checks the language.
				const stop = new AbortController();
				const words = appleSpeech(bin, wav, AbortSignal.any([stop.signal, ...(signal ? [signal] : [])]));
				words.catch(() => {});
				try {
					const language = cli && turbo ? await detect(cli, turbo, wav, Math.floor(statSync(wav).size / 32_000), signal) : "en";
					if (language === null) return [];
					if (language !== "en") throw new VideoError("Apple speech is used for English only");
					return await words;
				} finally { stop.abort(); }
			} });
	}
	if (cli) {
		const dirs = [".cache/whisper", ".local/share/whisper.cpp/models", ".local/share/whisper"].map(dir => join(home, dir));
		if (process.platform === "darwin") dirs.push("/opt/homebrew/share/whisper-cpp", "/usr/local/share/whisper-cpp");
		const find = (...names: string[]) => names.flatMap(name => dirs.map(dir => join(dir, `ggml-${name}.bin`))).find(existsSync);
		if (process.platform === "darwin") {
			if (pinned) turbo = /ggml-large-v3-turbo.*\.bin$/.test(pinned) ? pinned : undefined;
			else turbo = find("large-v3-turbo-q5_0", "large-v3-turbo") ??
				dirs.flatMap(cwd => filesIn(cwd, "ggml-large-v3-turbo*.bin"))[0];
		}
		const fallback = pinned || find("base.en") || turbo || find("large-v3-turbo-q5_0", "large-v3-turbo", "base", "small.en");
		if (fallback && existsSync(fallback)) choices.push({ backend: "whisper-cli",
			note: process.platform === "linux" && englishOnly.test(fallback) ? "English-only backend" : undefined,
			models: turbo && turbo !== fallback ? [fallback, turbo] : [fallback],
			transcribe: async (wav, decode, signal) => { await decode(); return whisper(cli, fallback, turbo, wav, signal, detect); } });
		else missing.push("Local whisper-cli model not found. Set VIDEO_READ_WHISPER_MODEL to a local GGML model.");
	}
	const apple = choices.find(c => c.backend === "apple-speech");
	if (apple && !(cli && turbo)) apple.note = "Assumed English: no local large-v3-turbo model to check the language";
	return { choices, missing };
}

// Keep utterances that also contain a sound cue, but not standalone cues.
function intelligible(text: string) {
	const withoutCues = text.replace(/[\[(]\s*(?:blank[_ ]audio|(?:instrumental )?music(?: playing)?|applause|silence)\s*[\])]/gi, "");
	return /[\p{L}\p{N}]/u.test(withoutCues);
}

// With word times, trim a cached segment instead of transcribing the slice again.
export function clipSpeech(s: Segment, start: number, stop: number): Segment {
	if (!s.words || (s.start >= start && s.end <= stop)) return s;
	const inside = s.words.filter(([t]) => t >= start && t < stop);
	const next = s.words.find(([t]) => t >= stop);
	return { start: inside[0]?.[0] ?? start, end: Math.min(stop, next?.[0] ?? s.end), text: inside.map(w => w[1]).join("").trim(), words: inside };
}

// Several reads can run at once. One model of each kind at a time saves GPU memory, and lets
// the next read of the same recording find the index that this one is making.
function inTurn<A extends { signal?: AbortSignal }, R>(work: (opts: A) => Promise<R>) {
	const turn = gate(1);
	return (opts: A) => turn(1, () => work(opts), opts.signal);
}

const validSegment = (s: Segment) => Number.isFinite(s.start) && Number.isFinite(s.end) && s.end > s.start && typeof s.text === "string";
export const searchVideoSpeech = inTurn(async (opts: Search & { stream?: number }): Promise<SpeechResult> => {
	validate(opts);
	const { start = 0, end, signal, stream = 0, limit = 8 } = opts;
	if (!Number.isSafeInteger(stream) || stream < 0 || stream > 0x7fffffff) throw new VideoError("Invalid audio stream");
	const slice = start > 0 || end !== undefined;
	const { choices, missing } = engines();
	const indexes = choices.map(engine => {
		// Key both candidate models so warm reads need no language probe.
		const version = ["speech-v6-words", stream, engine.backend, ...(engine.build ? [engine.build] : []), ...engine.models.map(path => {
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
		const selected = rows.filter(s => s.start < stop && s.end > start).map(s => clipSpeech(s, start, stop)).filter(s => s.text);
		const whole = (s: Segment) => s.start >= start && s.end <= stop;
		if (selected.every(whole)) return result(engine, selected, true);
		// No word offsets: transcribe the slice. If that fails, keep the true
		// bounds of overlapping context only when we also have whole segments.
		if (!fallback && selected.some(whole)) fallback = { engine, segments: selected };
	}
	const failures: string[] = [];
	function failed(err: unknown) {
		throwIfAborted(signal);
		failures.push(err instanceof VideoError ? err.message : "Local ASR failed");
	}
	if (indexes.length) {
		const dir = mkdtempSync(join(directory(), "asr-"));
		const wav = join(dir, "audio.wav");
		const done = new AbortController(), stop = signal ? AbortSignal.any([signal, done.signal]) : done.signal;
		try {
			// Align to the same file-relative clock as video, including delayed
			// audio tracks and discontinuities. Do not copy tags or chapters.
			const extract = (strict: string[]) => run(process.env.FFMPEG || "ffmpeg", ["-nostdin", "-y", "-v", "error", ...strict, "-filter_threads", "1", "-threads", "1", "-protocol_whitelist", "file", "-format_whitelist",
				"mov,matroska,avi,wav,mp3,ogg,flac,aac,aiff,caf,asf,mpeg,mpegts,flv", "-ss", ffmpegTime(start), "-i", resolve(opts.file),
				"-map", `0:a:${stream}`, "-vn", "-sn", "-dn", "-map_metadata", "-1", "-map_chapters", "-1",
				"-af", "aresample=16000:async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
				...(end === undefined ? [] : ["-t", ffmpegTime(end - start)]), "-fs", "1073741824", wav], "Audio stream decode", stop, 120_000);
			// MPEG-PS seeks can start mid-frame, and broadcast captures drop packets. A gap is silence.
			async function write() {
				await extract(["-xerror"]).catch(err => {
					throwIfAborted(signal);
					if (!/failed$/.test(err.message)) throw err;
					return extract([]);
				});
				if (statSync(wav).size >= 1073741824) throw new VideoError("Audio too long. Search a shorter interval.");
			}
			let written: Promise<void> | undefined, unreadable: unknown;
			const decode = () => written ??= write().catch(err => { unreadable = err; throw err; });
			for (const engine of indexes) {
				let segments: Segment[];
				try {
					segments = (await engine.transcribe(wav, decode, signal)).map(s => ({ start: start + Math.max(0, s.start),
						end: Math.min(end ?? Infinity, start + s.end), text: s.text.trim(),
						...(s.words && { words: s.words.map(([t, word]): Word => [Number((start + t).toFixed(2)), word]) }),
					})).filter(s => validSegment(s) && intelligible(s.text));
				} catch (err) {
					if (unreadable) throw unreadable; // No backend can help.
					failed(err);
					continue;
				}
				throwIfAborted(signal);
				save(engine.path, segments);
				return result(engine, segments, false);
			}
		} finally {
			done.abort(); // A backend can fail during the decode.
			rmSync(dir, { recursive: true, force: true });
		}
	}
	if (fallback) {
		const { engine, segments } = fallback;
		const note = [engine.note, ...failures, "Full transcript segments may include words outside the requested window."].filter(Boolean).join("; ");
		return result({ ...engine, note }, segments, true);
	}
	return { hits: [], totalSegments: 0, backend: "unavailable", cached: false,
		unavailable: failures.join("; ") || missing.join(" ") ||
			"Install whisper-cli and set VIDEO_READ_WHISPER_MODEL to a local GGML model, or install faster-whisper." };
});

// Prints [[start, end, word], ...] for each START END slice (seconds) of a mono 16 kHz WAV, using only an
// English model that macOS already has. It never downloads one.
const speechSource = `
import AVFoundation
import Foundation
import Speech
struct Word { let start, end: Double; let text: String }
#if compiler(>=6.2)
@available(macOS 26.0, *)
func transcribe(_ path: String, _ start: Double, _ end: Double, _ locale: Locale) async throws -> [Word] {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path), commonFormat: .pcmFormatInt16, interleaved: true)
    let format = file.processingFormat, rate = format.sampleRate
    // Hear 2 s around the slice, and keep the words that start inside it.
    let first = max(0, start - 2), last = min(file.length, AVAudioFramePosition((end + 2) * rate))
    file.framePosition = AVAudioFramePosition(first * rate)
    let transcriber = SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: [], attributeOptions: [.audioTimeRange])
    guard await SpeechAnalyzer.bestAvailableAudioFormat(compatibleWith: [transcriber], considering: format) == format else { exit(3) }
    let analyzer = SpeechAnalyzer(modules: [transcriber])
    let words = Task {
        var words: [Word] = []
        for try await result in transcriber.results {
            for run in result.text.runs {
                guard let range = run.audioTimeRange else { continue }
                let from = first + range.start.seconds
                if from >= start && from < end { words.append(Word(start: from, end: first + range.end.seconds, text: String(result.text[run.range].characters))) }
            }
        }
        return words
    }
    let (audio, feed) = AsyncStream.makeStream(of: AnalyzerInput.self)
    while file.framePosition < last {
        guard let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 160_000) else { exit(1) }
        try file.read(into: buffer, frameCount: AVAudioFrameCount(min(160_000, last - file.framePosition)))
        if buffer.frameLength == 0 { break }
        feed.yield(AnalyzerInput(buffer: buffer))
    }
    feed.finish()
    if let heard = try await analyzer.analyzeSequence(audio) { try await analyzer.finalizeAndFinish(through: heard) }
    else { await analyzer.cancelAndFinishNow() }
    return try await words.value
}
func main() async throws {
    let path = CommandLine.arguments[1], times = CommandLine.arguments.dropFirst(2).compactMap(Double.init)
    guard #available(macOS 26.0, *), SpeechTranscriber.isAvailable,
        let locale = await SpeechTranscriber.installedLocales.first(where: { $0.identifier(.bcp47) == "en-US" }) else { exit(3) }
    let words = try await withThrowingTaskGroup(of: (Int, [Word]).self) { group in
        for i in stride(from: 0, to: times.count, by: 2) { group.addTask { (i, try await transcribe(path, times[i], times[i + 1], locale)) } }
        var slices: [Int: [Word]] = [:]
        for try await (i, words) in group { slices[i] = words }
        return slices.sorted { $0.key < $1.key }.flatMap { $0.value }
    }
    let rows = try words.map { "[" + String($0.start) + "," + String($0.end) + "," + String(decoding: try JSONEncoder().encode($0.text), as: UTF8.self) + "]" }
    print("[" + rows.joined(separator: ",") + "]")
}
try await main()
#else
exit(3)
#endif
`;

const visionSource = `
import Foundation
import Vision
let detect = CommandLine.arguments.count > 1
func show(_ lines: [String]) throws { print(String(decoding: try JSONEncoder().encode(lines), as: UTF8.self)) }
#if compiler(>=6.0)
// Same text as the older request below, which reads one frame at a time per process.
if #available(macOS 15.0, *) {
    var setup = RecognizeTextRequest()
    setup.recognitionLevel = .accurate
    setup.recognitionLanguages = [Locale.Language(identifier: "en-US")]
    setup.automaticallyDetectsLanguage = detect
    setup.usesLanguageCorrection = false
    let request = setup
    var frames: [Data] = []
    while let line = readLine() {
        guard let data = Data(base64Encoded: line) else { exit(1) }
        frames.append(data)
    }
    var texts = [[String]](repeating: [], count: frames.count)
    try await withThrowingTaskGroup(of: (Int, [String]).self) { group in
        for (i, frame) in frames.enumerated() {
            if i >= 12, let (done, lines) = try await group.next() { texts[done] = lines }
            group.addTask { (i, try await request.perform(on: frame).compactMap { $0.topCandidates(1).first?.string }) }
        }
        for try await (done, lines) in group { texts[done] = lines }
    }
    for lines in texts { try show(lines) }
    exit(0)
}
#endif
while let line = readLine() {
    try autoreleasepool {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.recognitionLanguages = ["en-US"]
        if #available(macOS 13.0, *) { request.automaticallyDetectsLanguage = detect }
        request.usesLanguageCorrection = false
        guard let data = Data(base64Encoded: line) else { exit(1) }
        try VNImageRequestHandler(data: data, options: [:]).perform([request])
        try show((request.results ?? []).compactMap { $0.topCandidates(1).first?.string })
    }
}
`;
const sourceHash = (source: string) => createHash("sha256").update(source).digest("hex").slice(0, 16);
const uncompiled = new Set<string>();
async function swiftTool(name: string, source: string, signal?: AbortSignal) {
	// macOS keeps the models it compiles for the Neural Engine, which can take a minute, under the program's
	// signing identifier. For a local build that is the file name given to the linker, so never vary it.
	const path = join(directory("bin", sourceHash(source)), name);
	if (existsSync(path)) return path;
	if (uncompiled.has(name) || !executable("swiftc")) return;
	const temp = mkdtempSync(join(directory("bin"), "build-"));
	try {
		// /usr/bin/swiftc is a GUI installer stub when Command Line Tools are missing.
		await run("xcode-select", ["-p"], "Developer tools check", signal, 2000);
		await run("swiftc", ["-", "-o", join(temp, name)], "Swift compiler", signal, 90_000, { input: source });
		renameSync(join(temp, name), path);
		return path;
	} catch {
		throwIfAborted(signal);
		uncompiled.add(name);
	} finally { rmSync(temp, { recursive: true, force: true }); }
}

// Rolling six-second sums suppress I-frame spikes. Low-motion runs tend to
// contain slates; sustained high bitrate catches cuts and detailed objects.
// Move a target to a keyframe only where that can't leave the scene it was chosen for.
function candidates(start: number, end: number, count: number, seconds: number[], keys: number[]) {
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
	const remaining = count - times.length, step = (end - start) / remaining;
	const snapped = times.map(t => nearest(keys, t, 0.5));
	for (let i = 0; i < remaining; i++) snapped.push(nearest(keys, start + (i + 0.5) * step, Math.min(3, step / 2)));
	return [...new Set(snapped)].sort((a, b) => a - b);
}

function nearest(keys: number[], t: number, within: number) {
	const i = keys.findIndex(k => k >= t);
	const key = [keys[i - 1], keys[i < 0 ? keys.length - 1 : i]].reduce((a, b) => Math.abs(a - t) <= Math.abs(b - t) ? a : b, Infinity);
	return Math.abs(key - t) < within ? key : t;
}

type Frame = Awaited<ReturnType<typeof readSparseJpegs>>[number];
const frameEdge = ({ width, height }: VideoMeta) => Math.max(1, Math.min(1280, Math.floor(720 * Math.max(width, height) / height)));
function readTargets(path: string, meta: VideoMeta, times: number[], keys: number[], end: number, signal?: AbortSignal): Promise<Frame[]>[] {
	const known = new Set(keys), size = { maxEdge: frameEdge(meta) };
	return [
		readKeyframes(path, meta, times.filter(t => known.has(t)), keys.length, end, size, signal),
		readSparseJpegs(path, meta, times.filter(t => !known.has(t)), end, { ...size, horizon: 2 }, signal),
	];
}

async function extract(opts: Search & { meta: VideoMeta; end: number }, count: number) {
	const { signal, start = 0, end, meta } = opts, file = resolve(opts.file);
	if (!Number.isFinite(end) || end - start > 86400) throw new VideoError("Set an OCR search interval of at most 24 hours");
	if (end <= start) return [];
	const { timeline, keys } = end - start >= 24 && count >= 3 ? await packetScan(file, meta, { start, end }, signal).catch(() => {
		throwIfAborted(signal);
		return { timeline: [], keys: [] }; // Uniform coverage without packet stats.
	}) : { timeline: [], keys: [] };
	const times = candidates(start, end, count, timeline.slice(0, Math.floor(end - start)).map(b => b.bytes), keys);
	return readTargets(file, meta, times, keys, end, signal);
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

// every: also list text that comes back later.
function textHits(cards: Card[], query: string, limit: number, every = false) {
	const queries = alternatives(query), scorers = queries.map(textScorer);
	const results: (Card & { score: number })[] = [];
	const seen = new Set<string>();
	let previous = "";
	for (const card of cards) {
		const tokens = words(card.text), joined = tokens.join(""), same = every ? joined === previous : seen.has(joined);
		previous = joined;
		if (!joined || same) continue;
		seen.add(joined);
		const score = Math.max(0, ...scorers.map(score => score(tokens, joined)));
		if (score) results.push({ ...card, score });
	}
	results.sort((a,b) => b.score - a.score || a.pts - b.pts);
	const top = query.includes("|") ? pickDistinct(results, limit, (a,b) => a.pts === b.pts) : results.slice(0, limit);
	return top.map(hit => ({ ...hit, source: "ocr" as const, snippet: excerpt(hit.text, queries).snippet }));
}

// Line backends read one base64 JPEG and print one JSON array of strings per line.
interface Ocr { backend: string; version: unknown; bin: string; args: string[]; shards: number; lines: boolean; warm?: boolean; env?: NodeJS.ProcessEnv }
async function recognize({ bin, args, shards, lines, warm: prime }: Ocr, frames: Frame[], signal?: AbortSignal) {
	if (!frames.length) return [];
	const dir = lines ? undefined : mkdtempSync(join(directory(), "ocr-"));
	try {
		async function batch(first: number, end: number, stop?: AbortSignal) {
			const chunk = frames.slice(first, end);
			const input = chunk.map(({ jpeg }, i) => {
				if (!dir) return jpeg;
				const path = join(dir, `${first+i}.jpg`);
				writeFileSync(path, jpeg, "base64");
				return path;
			}).join("\n") + "\n";
			const out = await run(bin, args, "OCR", stop, 90_000, { input });
			// Form feeds separate pages, including blank first/last pages. Never trim them.
			const texts: string[] = lines ? (out.trim() ? out.trim().split("\n").map(line => JSON.parse(line).join(" ")) : []) : out.split("\f");
			if (texts.length !== chunk.length) throw new VideoError("Incomplete OCR index");
			return texts;
		}
		// Cold Vision model initialization contends across processes. Start one before sharding.
		const warm = prime ? await batch(0, 1, signal) : [];
		const n = Math.min(shards, frames.length - warm.length);
		const edge = (i: number) => warm.length + Math.floor(i * (frames.length - warm.length) / n);
		const chunks = await videoPool(n, videoWorkers, signal, (i, stop) => batch(edge(i), edge(i+1), stop), 90_000);
		return warm.concat(...chunks);
	} finally { if (dir) rmSync(dir, { recursive: true, force: true }); }
}

// One process for a whole search, fed while it loads: that takes longer than reading 64 frames.
// It first prints its device. The signal must end it.
function openRapid({ bin, args, env }: Ocr, meta: VideoMeta, signal: AbortSignal) {
	const scale = Math.min(1, frameEdge(meta) / Math.max(meta.width, meta.height));
	const proc = spawn(bin, [...args, ...[meta.width, meta.height].map(n => String(Math.round(n * scale)))],
		{ signal, timeout: 90_000, killSignal: "SIGKILL", stdio: ["pipe", "pipe", "ignore"], env: { ...process.env, ...env } });
	proc.on("error", () => {});
	proc.stdin.on("error", () => {}); // Reading reports the failure.
	// A killed CUDA process takes seconds to go. Closing the reader ends a cancelled search at once.
	const lines = createInterface({ input: proc.stdout, signal })[Symbol.asyncIterator]();
	async function next() {
		const { value, done } = await lines.next();
		if (done) throw new VideoError("OCR failed");
		return value;
	}
	const device = next();
	device.catch(() => {});
	return { device, close: () => proc.kill("SIGKILL"), read(frames: Frame[]) {
		for (const { jpeg } of frames) proc.stdin.write(jpeg + "\n");
		return Promise.all(frames.map(async () => (JSON.parse(await next()) as string[]).join(" ")));
	} };
}

// Optional PP-OCR through RapidOCR. It reads text over video that Tesseract
// misses, plus accented Latin, Chinese and Japanese, but dense screens need a GPU.
const rapidSource = `
import base64, ctypes, importlib.util, json, math, os, queue, sys, threading
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, onnxruntime as ort

cuda = 'CUDAExecutionProvider' in ort.get_available_providers()
try:
    ctypes.CDLL('libcudnn.so.9')
    driver, count = ctypes.CDLL('libcuda.so.1'), ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or not count.value: cuda = False
except OSError: cuda = False
print('cuda' if cuda else 'cpu', flush=True)
cv2.setNumThreads(1)
models = importlib.util.find_spec('rapidocr').submodule_search_locations[0] + '/models/PP-OCRv6_'
if not os.path.exists(models + 'det_small.onnx'): # Another release of RapidOCR: use its own pipeline, one frame at a time.
    from rapidocr import RapidOCR
    engine = RapidOCR(params={'Global.use_cls': False, 'Global.log_level': 'critical', 'Rec.rec_batch_num': 16,
        'Det.limit_type': 'max', 'Det.limit_side_len': 1280 if cuda else 960,
        'EngineConfig.onnxruntime.use_cuda': cuda, 'EngineConfig.onnxruntime.intra_op_num_threads': 1 if cuda else 4})
    for line in sys.stdin:
        result = engine(cv2.imdecode(np.frombuffer(base64.b64decode(line), np.uint8), cv2.IMREAD_COLOR))
        print(json.dumps(list(result.txts or [])), flush=True)
    sys.exit()
sides = [1280, 800] if cuda else [960]

def load(path, extra=b''):
    options = ort.SessionOptions()
    options.log_severity_level, options.intra_op_num_threads = 4, 1 if cuda else 4
    # An exhaustive kernel search per input shape costs more than it saves here.
    providers = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'})] if cuda else []
    with open(path, 'rb') as f: return ort.InferenceSession(f.read() + extra, options, providers=providers + ['CPUExecutionProvider'])

# Each character has 18,710 scores. Pick the best one on the GPU instead of copying them all: protobuf
# messages merge when concatenated, so these bytes add ArgMax and ReduceMax nodes to the model.
def field(key, value):
    def varint(n): return bytes([n]) if n < 128 else bytes([n & 127 | 128]) + varint(n >> 7)
    return varint(key << 3 | 2) + varint(len(value)) + value if isinstance(value, bytes) else varint(key << 3) + varint(value)
def reduce(op, name, axis, kind):
    keep = field(5, field(1, b'keepdims') + field(3, 0) + field(20, 2))
    return field(1, field(1, b'fetch_name_0') + field(2, name) + field(4, op) + field(5, axis) + keep) + field(12, field(1, name) + field(2, field(1, field(1, kind))))
best = field(7, reduce(b'ArgMax', b'best', field(1, b'axis') + field(3, 2) + field(20, 2), 7) + reduce(b'ReduceMax', b'prob', field(1, b'axes') + field(8, 2) + field(20, 7), 1))

def tensor(images, width, height):
    out = np.zeros((len(images), 3, height, width), np.float32)
    for planes, image in zip(out, images):
        for c in range(3): np.subtract(cv2.extractChannel(image, c) * np.float32(1 / 127.5), 1, out=planes[c, :, :image.shape[1]])
    return out

def fit(width, height, side): # The model takes multiples of 32.
    return [max(32, round(int(n * min(1, side / max(width, height))) / 32) * 32) for n in (width, height)]

# PP-OCR's own steps with its settings: threshold, box, score, grow. Returns corners, clockwise from the top left.
def detect(image, side):
    h, w = image.shape[:2]
    W, H = fit(w, h, side)
    heat = detector.run(None, {'x': tensor([cv2.resize(image, (W, H))], W, H)})[0][0, 0]
    mask = cv2.dilate((heat > 0.3).astype(np.uint8), np.ones((2, 2), np.uint8))
    boxes = []
    for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0][:1000]:
        rect = cv2.minAreaRect(contour)
        a, b = rect[1]
        if min(a, b) < 3: continue
        q = cv2.boxPoints(rect)
        x0, y0 = np.maximum(np.floor(q.min(0)), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(q.max(0)), (W - 1, H - 1)).astype(int) + 1
        inside = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(inside, [(q - (x0, y0)).astype(np.int32)], 1)
        if cv2.mean(heat[y0:y1, x0:x1], inside)[0] < 0.5: continue
        # Grow by rolling a circle around whole-pixel corners. A plain larger rectangle is a pixel off, which reads worse.
        turn = np.radians(rect[2]) + np.arange(32) * np.pi / 16
        ring = 0.8 * a * b / (a + b) * np.stack([np.cos(turn), np.sin(turn)], 1)
        grown = np.round(np.trunc(q)[:, None] + ring).reshape(-1, 2).astype(np.float32)
        q = np.round(cv2.boxPoints(cv2.minAreaRect(grown)) * (w / W, h / H)).clip(0, (w - 1, h - 1)).astype(np.float32)
        across, down = q.sum(1), q[:, 1] - q[:, 0]
        boxes.append(q[[across.argmin(), down.argmin(), across.argmax(), down.argmax()]])
    return boxes

# A small label alone on a big plain area shows up only at a coarser scale. Add what the finer one missed.
def both(image):
    fine, bounds = detect(image, sides[0]), lambda q: (*q.min(0), *q.max(0))
    known = [bounds(q) for q in fine]
    for q in detect(image, sides[1]) if len(sides) > 1 else []:
        l, t, r, b = bounds(q)
        covered = sum(max(0, min(r, R) - max(l, L)) * max(0, min(b, B) - max(t, T)) for L, T, R, B in known if B - T < 2 * (b - t))
        if covered < 0.3 * (r - l) * (b - t): fine.append(q)
    return fine

def find(line): # (corners, crop) of each piece of text, in reading order
    image, boxes = cv2.imdecode(np.frombuffer(base64.b64decode(line), np.uint8), cv2.IMREAD_COLOR), []
    for q in both(image):
        w, h = (int(max(np.linalg.norm(q[0] - q[i]), np.linalg.norm(q[2] - q[j]))) for i, j in ((1, 3), (3, 1)))
        if w <= 3 or h <= 3: continue
        (l, t), (r, b) = q[0].astype(int), q[2].astype(int)
        if (q == ((l, t), (r, t), (r, b), (l, b))).all(): crop = image[t:b, l:r]
        else: crop = cv2.warpPerspective(image, cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]])), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        boxes.append((q, np.rot90(crop) if h >= 1.5 * w else crop))
    boxes.sort(key=lambda box: box[0][0, 1])
    row, rows = 0, []
    for i, (q, _) in enumerate(boxes):
        row += i > 0 and q[0, 1] - boxes[i - 1][0][0, 1] >= 10
        rows.append((row, q[0, 0]))
    return image, [boxes[i] for i in sorted(range(len(boxes)), key=rows.__getitem__)]

def read(crops):
    texts, ratios = [''] * len(crops), [c.shape[1] / c.shape[0] for c in crops]
    order = np.argsort(ratios, kind='stable')
    for k in range(0, len(order), 32):
        part = order[k:k + 32]
        width = max(160, math.ceil(48 * ratios[part[-1]] / 32) * 32)
        x = tensor([cv2.resize(crops[i], (math.ceil(48 * ratios[i]), 48)) for i in part], width, 48)
        best, prob = reader.run(['best', 'prob'], {'x': x})
        keep = best != 0
        keep[:, 1:] &= best[:, 1:] != best[:, :-1]
        for i, b, p, kept in zip(part, best, prob, keep):
            if kept.any() and p[kept].mean() >= 0.5: texts[i] = ''.join(characters[c] for c in b[kept])
    return texts

pool, found = ThreadPoolExecutor(4), queue.Queue()
warm = pool.submit(lambda: (s := load(models + 'rec_small.onnx', best), s.run(['best'], {'x': np.zeros((16, 3, 48, 320), np.float32)}))[0])
detector = load(models + 'det_small.onnx')
W, H = fit(int(sys.argv[1]), int(sys.argv[2]), sides[0])
detector.run(None, {'x': np.zeros((1, 3, H, W), np.float32)}) # The first run of each shape is slow.
def feed():
    for line in sys.stdin: found.put(pool.submit(find, line))
    found.put(None)
threading.Thread(target=feed, daemon=True).start()
reader = warm.result()
characters = ['', *reader.get_modelmeta().custom_metadata_map['character'].splitlines(), ' ']

# Text that sits still doesn't need reading again.
def still(a, b): return cv2.blur(cv2.absdiff(a, b), (4, 4)).max() < 10
previous, last = None, False
while not last:
    batch, lines = [found.get()], 0
    if batch[0] is None: break
    batch[0] = batch[0].result(); lines = len(batch[0][1])
    while lines < 32 and not found.empty():
        if found.queue[0] is None: break
        if not found.queue[0].done(): break
        batch.append(found.get().result()); lines += len(batch[-1][1])
    todo, frames = [], []
    for image, boxes in batch:
        cells = []
        for q, crop in boxes:
            cell = None
            if previous and previous[0].shape == image.shape:
                (l, t), (r, m) = q.min(0).astype(int), q.max(0).astype(int)
                cell = next((c for p, c in previous[1] if abs(p - q).max() <= 2), None)
                if cell and not still(image[t:m, l:r], previous[0][t:m, l:r]): cell = None
            if cell is None: todo.append((cell := [''], crop))
            cells.append((q, cell))
        previous = image, cells
        frames.append(cells)
    for (cell, _), text in zip(todo, read([crop for _, crop in todo])): cell[0] = text
    for cells in frames: print(json.dumps([c[0] for _, c in cells if c[0].strip()]), flush=True)
`;
const rapidHash = createHash("sha256").update(rapidSource).digest("hex").slice(0, 16);

async function ocrBackends(query: string, signal?: AbortSignal) {
	if (process.platform === "darwin") {
		const bin = await swiftTool("video-read-ocr", visionSource, signal);
		// "en-US" reads Latin and Cyrillic. Detecting the language adds other scripts but takes
		// several times longer, so do that only when the query is in one of them.
		const args = /[^\p{Script=Latin}\p{Script=Cyrillic}\p{Script=Common}\p{Script=Inherited}]/u.test(query) ? ["detect-language"] : [];
		const parallel = Number(release().split(".")[0]) >= 24; // macOS 15 reads frames side by side in one process.
		if (bin) return [{ backend: "vision", version: [sourceHash(visionSource), ...args], bin, args, shards: parallel ? 1 : 4, lines: true, warm: !parallel }];
	}
	const out: Ocr[] = [], bin = executable("tesseract"), pin = process.env.VIDEO_READ_OCR_PYTHON;
	const python = process.platform === "linux" || pin ? pythons("rapidocr", pin).find(path => pin || path !== executable("python3")) : undefined;
	if (python) out.push({ backend: "rapidocr", version: rapidHash, bin: python, args: ["-I", "-c", rapidSource], shards: 1, lines: true,
		// Weights ship in the wheel. Never let a missing file become a download.
		env: { ...pythonEnv(python), HTTP_PROXY: "http://127.0.0.1:9", HTTPS_PROXY: "http://127.0.0.1:9", http_proxy: "http://127.0.0.1:9", https_proxy: "http://127.0.0.1:9", NO_PROXY: "", no_proxy: "" } });
	if (bin) out.push({ backend: "tesseract", version: [statSync(bin).mtimeMs, process.env.VIDEO_READ_TESSERACT_LANG],
		bin, args: ["stdin", "stdout", "--psm", "11", ...(process.env.VIDEO_READ_TESSERACT_LANG ? ["-l", process.env.VIDEO_READ_TESSERACT_LANG] : [])], shards: videoWorkers, lines: false });
	return out;
}

// On a miss, or when every occurrence matters (dense), spend a bounded time looking at more of the video. Keyframes cost
// about 1 ms each to decode, against tens of ms to seek anywhere else.
const deepFrames = 384, deepSeeks = 96, deepMs = 8000, denseMs = 20_000;
async function deepen(read: (frames: Promise<Frame[]>[]) => Promise<Card[]>, opts: Search & { meta: VideoMeta; end: number; dense?: boolean }, cards: Card[], certain: (cards: Card[]) => boolean, size: number) {
	const deadline = performance.now() + (opts.dense ? denseMs : deepMs);
	const { signal, start = 0, end, meta } = opts, file = resolve(opts.file);
	const { keys } = await packetScan(file, meta, { start, end }, signal).catch(() => { throwIfAborted(signal); return { keys: [] as number[] }; });
	const count = Math.min(deepFrames, Math.floor(end - start));
	const near = (t: number) => cards.some(c => Math.abs(c.pts - t) < 0.5), picked: number[] = [], gaps: number[] = [];
	for (let i = 0, k = 0; i < count; i++) {
		const middle = start + (i + 0.5) * (end - start) / count, stop = start + (i + 1) * (end - start) / count;
		let key: number | undefined;
		for (; keys[k] < stop; k++) if (key === undefined || Math.abs(keys[k] - middle) < Math.abs(key - middle)) key = keys[k];
		if (!near(key ?? middle)) (key === undefined ? gaps : picked).push(key ?? middle);
	}
	const n = Math.min(gaps.length, opts.dense ? deepFrames : deepSeeks);
	const sought = Array.from({ length: n }, (_, i) => gaps[Math.floor((i + 0.5) * gaps.length / n)]);
	// Every batch spans the whole range, so stopping early leaves no part of it unread.
	// Vision starts four processes for each, so it gets larger ones.
	const batches = [{ times: picked, size }, { times: sought, size: size / 2 }].flatMap(({ times, size }) => {
		const parts = Math.ceil(times.length / size);
		return Array.from({ length: parts }, (_, i) => times.filter((_, j) => j % parts === i));
	});
	const decode = (times?: number[]) => {
		const frames = times ? readTargets(file, meta, times, keys, end, signal) : [];
		for (const group of frames) group.catch(() => {}); // Never read if an earlier batch ends the search.
		return frames;
	};
	const found: Card[] = [];
	let slowest = 0, next = decode(batches[0]);
	for (let i = 0; i < batches.length; i++) {
		const begun = performance.now(), frames = next;
		if (begun + slowest > deadline) return { found, complete: !opts.dense }; // Another dense search can go on from here.
		next = decode(batches[i + 1]);
		try { found.push(...await read(frames)); }
		catch { throwIfAborted(signal); return { found, complete: false }; }
		if (!opts.dense && certain(found)) return { found, complete: false };
		slowest = Math.max(slowest, performance.now() - begun);
	}
	return { found, complete: true };
}

export const searchVideoText = inTurn(async (opts: Search & { maxCandidates?: number; meta?: VideoMeta; dense?: boolean }): Promise<TextResult> => {
	validate(opts);
	const { maxCandidates = 64, limit = 8 } = opts;
	if (!Number.isSafeInteger(maxCandidates) || maxCandidates < 1 || maxCandidates > 256) throw new VideoError("Invalid OCR candidate budget");
	const backends = await ocrBackends(opts.query, opts.signal);
	if (!backends.length) return { hits: [], indexedFrames: 0, cached: false, backend: "unavailable",
		unavailable: "Install macOS Command Line Tools for Vision OCR or install tesseract." };
	const indexes = backends.map(ocr => {
		const path = (...depth: string[]) => cachePath(opts, ["ocr-v6", "first-playable-video", maxCandidates, ocr.backend, ocr.version, ...depth]);
		return { ocr, path: path(), deep: path(opts.dense ? "dense-2" : "deep-2") };
	});
	const valid = (c: Card) => Number.isFinite(c.pts) && typeof c.text === "string";
	const show = (backend: string, cards: Card[], cached: boolean) => ({ hits: textHits(cards, opts.query, limit, opts.dense), indexedFrames: cards.length, backend, cached });
	const searchable = alternatives(opts.query).some(q => words(q).length);
	const found = (cards: Card[], score = 0.8) => !searchable || textHits(cards, opts.query, 1).some(h => h.score >= score);
	for (const { ocr, deep } of indexes) {
		const cards = cached(deep, valid);
		if (cards) return show(ocr.backend, cards, true);
	}
	const warm = indexes.find(({ path }) => existsSync(path));
	// Ends the OCR process and any decoding that the answer no longer needs.
	const work = new AbortController(), signal = AbortSignal.any([work.signal, ...(opts.signal ? [opts.signal] : [])]);
	let frames: ReturnType<typeof extract> | undefined, failure: unknown;
	try {
		for (const { ocr, path, deep } of warm ? [warm, ...indexes.filter(i => i !== warm)] : indexes) {
			let cards = cached(path, valid);
			const existing = !!cards;
			if (cards && (opts.maxCandidates !== undefined || (!opts.dense && found(cards)))) return show(ocr.backend, cards, true);
			const meta = opts.meta ?? await probeVideo(resolve(opts.file), signal);
			const range = { ...opts, signal, meta, end: Math.min(opts.end ?? Infinity, meta.duration ?? Infinity) };
			const rapid = ocr.backend === "rapidocr" ? openRapid(ocr, meta, signal) : undefined;
			// Several short-lived processes share the frames of the others, so those wait for all of them.
			const read = async (groups: Promise<Frame[]>[]) => (await Promise.all((rapid ? groups : [Promise.all(groups).then(g => g.flat())]).map(async group => {
				const images = (await group).sort((a, b) => a.timestamp - b.timestamp);
				const texts = await (rapid ? rapid.read(images) : recognize(ocr, images, signal));
				if (ocr.warm) ocr.warm = false; // Only the first Vision process loads a cold model.
				return images.map((f, i) => ({ pts: f.timestamp, text: texts[i].replace(/\s+/g, " ").trim().slice(0, 16384) }));
			}))).flat().sort((a, b) => a.pts - b.pts);
			try {
				if (!cards) {
					frames ??= extract(range, maxCandidates);
					frames.then(groups => groups.forEach(group => group.catch(() => {})), () => {});
					// Without a GPU, Tesseract is faster.
					if (rapid && !process.env.VIDEO_READ_OCR_PYTHON && backends.length > 1 && await rapid.device !== "cuda") {
						rapid.close();
						continue;
					}
					cards = await read(await frames);
					throwIfAborted(opts.signal);
					save(path, cards);
				}
			} catch (err) { throwIfAborted(opts.signal); rapid?.close(); failure = err; continue; }
			if (opts.maxCandidates !== undefined || (!opts.dense && found(cards))) return show(ocr.backend, cards, existing);
			const more = await deepen(read, range, cards, cards => found(cards, 0.95), ocr.warm === undefined ? 48 : 96);
			cards = cards.concat(more.found).sort((a, b) => a.pts - b.pts);
			save(more.complete ? deep : path, cards);
			return show(ocr.backend, cards, existing && !more.found.length);
		}
		throw failure;
	} finally { work.abort(); }
});
