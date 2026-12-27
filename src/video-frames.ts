// Trusted, already-authorized local files only. The allowlists exclude playlists,
// image sequences and network protocols; they do not sandbox a native decoder.
import { cancelled, VideoError } from "./errors.ts";
import { cpus } from "node:os";
import { stat } from "node:fs/promises";
import { execFile } from "node:child_process";
import { ffmpegTime } from "./media-audio.ts";

export interface VideoMeta {
	duration: number | null; fps: number | null; width: number; height: number; codec?: string; pixels?: string;
	audioStreams: number; streamIndex: number; rotation: number; normalizePixels: boolean;
	origin: number; timeBase: string;
	matrix?: "bt709" | "bt2020nc"; // Assumed for untagged YUV, which FFmpeg would read as BT.601.
	hdr?: "hlg" | "pq";
	interlaced: boolean;
	constantRate: boolean;
	load: number; // Roughly how many CPU seconds it takes to decode one second. For choosing what's fastest, never what's right.
	landings: Landing[];
	exact?: Landing; // Single-frame candidate, not a trusted landing for other targets.
	preroll: number; // Seconds to seek ahead of a target. Nonzero without a keyframe index; grows with the GOP.
}

// Seeking to `seek` starts decoding at the keyframe with this PTS, which is shown no later than `seek`.
interface Landing { seek: number; key: number }

export interface FrameOptions {
	start: number; end: number; fps: number; maxEdge: number; workers?: number;
	crop?: { x: number; y: number; width: number; height: number };
}

export const videoWorkers = Math.min(10, Math.max(6, cpus().length - 2));
// A 4K decoder holds about 200 MB, or 400 MB at 10 bits. Bound them together, however many reads run at once.
const large = (meta: VideoMeta) => meta.width * meta.height > 6e6 ? /10|12/.test(meta.pixels ?? "") ? 2 : 1 : 0;
const decoders = gate(8);
export const decoding = <T>(meta: VideoMeta, work: () => Promise<T>, signal?: AbortSignal) => large(meta) ? decoders(large(meta), work, signal) : work();
// Runs work in order, while there is room for its size. Cancelled work leaves the queue at once.
export function gate(room: number) {
	const waiting: { size: number; go: () => void }[] = [];
	function admit() {
		while (waiting.length && room >= waiting[0].size) {
			const next = waiting.shift()!;
			room -= next.size;
			next.go();
		}
	}
	return async <T>(size: number, work: () => Promise<T>, signal?: AbortSignal) => {
		if (signal?.aborted) throw cancelled();
		if (!waiting.length && room >= size) room -= size;
		else await new Promise<void>((resolve, reject) => {
			const entry = { size, go() { signal?.removeEventListener("abort", leave); resolve(); } };
			function leave() {
				waiting.splice(waiting.indexOf(entry), 1);
				admit();
				reject(cancelled());
			}
			signal?.addEventListener("abort", leave, { once: true });
			waiting.push(entry);
		});
		try { return await work(); } finally { room += size; admit(); }
	};
}
export const jpegEncoder = ["-c:v", "mjpeg", "-pix_fmt", "yuvj444p", "-q:v", "6"];
const maxPixels = 8192 * 4320;
export const videoInput = [
	"-protocol_whitelist", "file", "-format_whitelist", "mov,matroska,avi,mpegts,mpeg,flv,asf,ogg,gif",
	"-max_alloc", "268435456", "-max_pixels", String(maxPixels), "-max_streams", "64",
	"-probesize", "8388608", "-analyzeduration", "5000000", "-threads", "2",
];

// Apple's HEVC decoder returns the same pixels as FFmpeg's, but gives up on damage that FFmpeg can read past,
// so callers retry in software. Only 4K repays its slow start. H.264, VP9 and most AV1 reads are faster in software.
export const hardware = (meta: VideoMeta) => process.platform === "darwin" && meta.codec === "hevc" &&
	/^yuv420p(10le)?$/.test(meta.pixels ?? "") && meta.width * meta.height > 6e6 ? ["-hwaccel", "videotoolbox"] : [];

const decodeFailure = "Cannot decode video frames (requires FFmpeg 6+)";
export { cancelled };

export function runVideoTool(tool: "ffprobe" | "ffmpeg", args: string[], signal?: AbortSignal,
	options: { stdin?: Buffer | Promise<Buffer>; maxBuffer?: number; failure?: string; timeout?: number; partial?: boolean; enough?: (chunk: string) => boolean } = {}) {
	return new Promise<{ stdout: Buffer; stderr: Buffer }>((resolve, reject) => {
		if (signal?.aborted) return reject(cancelled());
		const probe = tool === "ffprobe";
		let stopped = false;
		const child = execFile(process.env[tool.toUpperCase()] || tool, ["-v", "quiet", ...args], {
			encoding: "buffer", signal, timeout: options.timeout ?? (probe ? 10_000 : 30_000), killSignal: "SIGKILL",
			maxBuffer: options.maxBuffer ?? (probe ? 256 * 1024 : 6 * 1024 * 1024 * 3 / 4),
		}, (err, stdout, stderr) => {
			// Node's original error includes argv and may include private filenames.
			if (signal?.aborted) return reject(cancelled());
			if (!err || stopped) return resolve({ stdout, stderr });
			if (err.code === "ENOENT") return reject(new VideoError(`Install ${tool} to read video`));
			if (err.code === "ERR_CHILD_PROCESS_STDIO_MAXBUFFER") {
				return reject(new VideoError(probe ? "Video metadata too large" : "Video frames too large; reduce the interval, fps or maxEdge"));
			}
			if (err.killed && options.partial && stdout.length) return resolve({ stdout, stderr });
			if (err.killed) return reject(new VideoError("Video read timed out; try a shorter interval"));
			reject(new VideoError(options.failure ?? (probe ? "Cannot probe video; expected MP4/MOV, Matroska/WebM, AVI, MPEG-TS/PS, FLV, WMV/ASF, Ogg or GIF" : decodeFailure)));
		});
		if (options.enough) child.stdout?.on("data", chunk => {
			if (stopped || !options.enough!(chunk.toString())) return;
			stopped = true;
			child.kill("SIGKILL");
		});
		// Early exit can close the pipe first. Report the redacted process error.
		child.stdin?.on("error", () => {});
		Promise.resolve(options.stdin).then(data => child.stdin?.end(data), () => child.kill("SIGKILL"));
	});
}

interface Stream {
	index: number; codec_type: string; codec_name: string; pix_fmt?: string; width: number; height: number;
	avg_frame_rate: string; r_frame_rate: string; field_order?: string; sample_aspect_ratio?: string; time_base: string;
	start_pts?: number; start_time?: string; color_space?: string; color_transfer?: string;
	disposition?: { attached_pic?: number; timed_thumbnails?: number; still_image?: number };
	side_data_list?: { rotation?: number }[];
}

function ratio(value: string) {
	const [num, den] = value.split("/").map(Number);
	return num / den;
}

// One packet per seek: far cheaper than decoding the same stretch twice.
async function findLandings(path: string, stream: string, origin: number, seeks: number[], signal?: AbortSignal) {
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-select_streams", stream,
		"-read_intervals", seeks.map(t => `${ffmpegTime(origin + t)}%+#1`).join(","),
		"-show_entries", "packet=stream_index,pts,flags", "-of", "csv=p=0", "-i", path], signal);
	const lines = stdout.toString().trim().split("\n");
	if (lines.length !== seeks.length) return []; // Can't tell which seek failed.
	return lines.flatMap((line, i) => {
		const [, index, key] = /^(\d+),(-?\d+),K/.exec(line) ?? [];
		return key === undefined ? [] : [{ index: Number(index), seek: seeks[i], key: Number(key) }];
	});
}

// `seeks` says where the caller will read, in seconds. Looking up their keyframes meanwhile costs no extra time.
export async function probeVideo(path: string, signal?: AbortSignal, seeks: number[] = []): Promise<VideoMeta> {
	const info = await stat(path).catch(() => undefined);
	const identity = info && [path, info.dev, info.ino, info.size, info.mtimeMs, info.ctimeMs].join(":");
	const seen = probed.get(identity!);
	if (seen && !signal?.aborted) return seen;
	const meta = await probe(path, signal, seeks);
	if (identity) {
		if (probed.size >= 64) probed.clear();
		probed.set(identity, meta);
	}
	return meta;
}
const probed = new Map<string, VideoMeta>(); // A later request often reads the same file.

async function probe(path: string, signal: AbortSignal | undefined, seeks: number[]) {
	// For a single frame, probe the requested time alongside the usual 2 ms hedge.
	const exact = seeks.length === 1 && seeks[0] > 0 ? seeks[0] + 0.002 : undefined;
	const early = seeks.length ? findLandings(path, "v:0", 0, exact ? [...seeks, exact] : seeks, signal).catch(() => []) : [];
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-show_entries", [
		"format=format_name,start_time,duration,bit_rate", "stream=index,codec_type,codec_name,pix_fmt,width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,field_order,time_base,start_time,start_pts,color_space,color_transfer",
		"stream_disposition=attached_pic,timed_thumbnails,still_image", "stream_side_data=rotation",
	].join(":"), "-of", "json", "-i", path], signal);
	let info: { streams: Stream[]; format: { format_name: string; start_time?: string; duration?: string; bit_rate?: string } };
	try { info = JSON.parse(stdout.toString()); }
	catch { throw new VideoError("Invalid video metadata"); }
	const { streams, format } = info;
	const video = streams.find(s => s.codec_type === "video" && !s.disposition?.attached_pic &&
		!s.disposition?.timed_thumbnails && !s.disposition?.still_image);
	if (!video) throw new VideoError("No playable video stream");
	const { width, height, time_base: timeBase } = video;
	if (!(width > 0 && height > 0 && width * height <= maxPixels && ratio(timeBase) > 0 && Number.isFinite(ratio(timeBase)))) {
		throw new VideoError("Unsupported video dimensions or clock");
	}
	const rotation = video.side_data_list?.find(d => d.rotation !== undefined)?.rotation ?? 0;
	if (rotation % 90) throw new VideoError("Unsupported video rotation");
	const swap = rotation % 180 !== 0;
	const sar = ratio((video.sample_aspect_ratio ?? "1:1").replace(":", "/"));
	const displayWidth = sar > 0 ? Math.round(width * sar) : width;
	if (displayWidth < 1 || displayWidth > 16384 || displayWidth * height > maxPixels) throw new VideoError("Unsupported video aspect ratio");
	const fps = ratio(video.avg_frame_rate);
	const hdr = ({ "arib-std-b67": "hlg", smpte2084: "pq" } as const)[video.color_transfer ?? ""];
	const tagged = video.color_space && video.color_space !== "unknown";
	// ffprobe prints format times to microseconds. Recover the exact tick when
	// this stream starts at the container origin, but retain a real video delay.
	const origin = format.start_time === video.start_time && video.start_pts !== undefined
		? video.start_pts * ratio(timeBase) : Number(format.start_time ?? 0);
	// The Matroska duration field written by FFmpeg includes the initial offset.
	const duration = Number(format.duration) - (format.format_name.startsWith("matroska") ? origin : 0);
	const meta: VideoMeta = {
		duration: Number.isFinite(duration) && duration > 0 ? duration : null,
		width: swap ? height : displayWidth, height: swap ? displayWidth : height, normalizePixels: displayWidth !== width,
		fps: Number.isFinite(fps) && fps > 0 ? fps : null,
		audioStreams: streams.filter(s => s.codec_type === "audio").length,
		codec: video.codec_name, pixels: video.pix_fmt, streamIndex: video.index, rotation, origin, timeBase, hdr,
		matrix: tagged ? undefined : hdr ? "bt2020nc" : width >= 1280 || height > 576 ? "bt709" : undefined,
		interlaced: /^(tt|bb|tb|bt)$/.test(video.field_order ?? ""),
		constantRate: Math.abs(ratio(video.r_frame_rate) / fps - 1) < 0.01,
		preroll: /^mpeg(ts)?$/.test(format.format_name) ? 2.5 : 0,
		landings: [],
		load: (video.codec_name === "hevc" ? 1.6 : 1) * 1.4e-9 * width * height * (fps > 0 && fps < 1000 ? fps : 30) + 7e-9 * (Number(format.bit_rate) || 0),
	};
	// The guess was that the clock starts at zero and the first video stream is the right one.
	if (origin === 0) {
		const found = (await early).filter(l => l.index === video.index);
		if (exact && found.at(-1)?.seek === exact) {
			// Keep this hint separate: on Matroska, ffmpeg and ffprobe can disagree about the landing.
			const candidate = found.pop();
			if (format.format_name.startsWith("mov")) meta.exact = candidate;
		}
		addLandings(meta, found);
	}
	return meta;
}

function addLandings(meta: VideoMeta, found: Landing[]) {
	const { boundary } = videoClock(meta);
	meta.landings.push(...found.filter(l => l.key <= boundary(l.seek)));
	meta.landings.sort((a, b) => a.seek - b.seek);
}

// Bounded CPU seeks. A failure (including a budget overrun) cancels siblings;
// keep input order even when individual GOPs take very different times.
export async function videoPool<T>(count: number, workers: number, signal: AbortSignal | undefined,
	job: (index: number, stop: AbortSignal) => Promise<T>, timeout = 30_000): Promise<T[]> {
	if (signal?.aborted) throw cancelled();
	if (!Number.isInteger(workers) || workers < 1 || workers > videoWorkers) throw new VideoError(`Choose 1–${videoWorkers} video workers`);
	const fail = new AbortController();
	const deadline = AbortSignal.timeout(timeout);
	const stop = AbortSignal.any([fail.signal, deadline, ...(signal ? [signal] : [])]);
	const output = new Array<T>(count);
	let next = 0;
	try {
		await Promise.all(Array.from({ length: Math.min(count, workers) }, async () => {
			while (next < count) {
				if (stop.aborted) throw cancelled();
				const index = next++;
				output[index] = await job(index, stop);
			}
		}));
		return output;
	} catch (err) {
		if (deadline.aborted && stop.reason === deadline.reason) throw new VideoError("Video decode timed out; try a shorter interval");
		throw err;
	} finally {
		fail.abort();
	}
}

export function validateCrop(crop: FrameOptions["crop"], meta: VideoMeta) {
	if (crop === undefined) return;
	const { x, y, width, height } = crop;
	if (![x,y,width,height].every(Number.isSafeInteger) || x < 0 || y < 0 || width < 1 || height < 1 ||
		x + width > meta.width || y + height > meta.height) throw new VideoError(`Choose a crop inside the ${meta.width}x${meta.height} display.`);
}

export async function readFrames(path: string, meta: VideoMeta, opts: FrameOptions, signal?: AbortSignal) {
	if (signal?.aborted) throw cancelled();
	const { start, end, fps, maxEdge } = opts;
	if (![start, end, fps].every(Number.isFinite) || start < 0 || end <= start || end - start > 3600 || fps <= 0 ||
		(end - start) * fps > 96 + 1e-8 || !Number.isSafeInteger(maxEdge) || maxEdge < 1 || maxEdge > 1920)
		throw new VideoError("Invalid video interval, frame budget or size");
	validateCrop(opts.crop, meta);
	const span = end - start;
	const targets = Array.from({ length: Math.ceil(span * fps - 1e-8) || 1 }, (_, i) => start + i / fps);
	// Sources round frame times to ticks: frame 2 of 24 fps is 83 ms on a 1 ms clock, not 83.333.
	// Allow interior targets half a tick, keeping the original start and end strict. When targets
	// are about a tick apart (25 fps on 1/25) that would match one frame to two of them.
	const clock = videoClock(meta), first = clock.boundary(start);
	const rounding = Math.min(0.5, Math.max(0, clock.ticks / fps - 1));
	if (span <= 60) for (let i = 1; i < targets.length; i++) targets[i] = clock.seconds(Math.max(first, clock.boundary(targets[i], rounding)));
	if (span <= 12 || (span <= 60 && fps >= 1)) {
		// At the source's own rate take every frame. A target grid that starts between
		// frames, or a rounded clock, can cross one frame twice and miss another.
		const every = meta.constantRate && meta.fps && fps >= meta.fps * (1 - 1e-4) ? clock.ticks / fps : undefined;
		return (await readTargets(path, meta, targets, end, { ...opts, maxBytes: 6 * 1024 * 1024 }, signal, { strict: true, every })).map(jpeg);
	}
	return readSparseJpegs(path, meta, targets, end, { ...opts, maxBytes: 6 * 1024 * 1024 }, signal);
}

const jpeg = ({ timestamp, data }: Picture) => ({ timestamp, jpeg: data.toString("base64") });
type Display = Pick<FrameOptions, "maxEdge" | "crop" | "workers">;

// Long overviews and OCR seek directly to each target. OCR indexes never enter the media budget.
export async function readSparseJpegs(path: string, meta: VideoMeta, targets: number[], end: number,
	opts: Display & { maxBytes?: number; horizon?: number }, signal?: AbortSignal) {
	return (await readTargets(path, meta, targets, end, opts, signal)).map(jpeg);
}

type Picture = { timestamp: number; data: Buffer };
type Size = { width: number; height: number };

// Lossless RGB for sheets.
export async function readThumbnails(path: string, meta: VideoMeta, targets: number[], end: number,
	size: Size, signal?: AbortSignal) {
	if (targets.length > 128 || !Number.isFinite(end) ||
		targets.some((t, i) => !Number.isFinite(t) || t < 0 || t >= end || (i > 0 && t <= targets[i-1])) ||
		![size.width, size.height].every(n => Number.isInteger(n) && n > 0 && n <= 320)) throw new VideoError("Invalid thumbnails");
	return readTargets(path, meta, targets, end, { maxEdge: 320 }, signal, { rgb: size });
}

// Stay just before the target, or rounding can pass its keyframe. Deinterlacing also needs the frames before it.
const seekTime = (meta: VideoMeta, target: number) => Number(ffmpegTime(Math.max(0, target - (meta.interlaced ? 0.25 : 0.002))));

// Where the exact moments don't matter and decoding up to them would take seconds, use keyframes within `slack`.
export async function nearKeyframes(path: string, meta: VideoMeta, targets: number[], slack: number, signal?: AbortSignal) {
	const landings = await landingsFor(path, meta, targets, signal), { seconds } = videoClock(meta);
	let work = 0;
	for (const [i, t] of targets.entries()) {
		const key = landings[i]?.key;
		// Nothing comes before a video track that starts late.
		if (key !== undefined) work += meta.load * (t - (landings[i-1]?.key === key ? targets[i-1] : seconds(key)));
	}
	if (work < 15) return targets;
	const after = (await findLandings(path, String(meta.streamIndex), meta.origin, targets.map(t => Number(ffmpegTime(t + slack))), signal).catch(() => []));
	addLandings(meta, after);
	const keys = [...new Set([...landings, ...after].filter(l => l !== undefined).map(l => seconds(l.key)))].filter(k => k >= targets[0]);
	const near = targets.map(t => keys.reduce((best, k) => Math.abs(k - t) < Math.abs(best - t) ? k : best, Infinity));
	return [...new Set(targets.map((t, i) => Math.abs(near[i] - t) <= slack ? near[i] : t))].sort((a, b) => a - b);
}

// Whether each target needs its own group of pictures, so that reading more of them later costs nothing extra.
export async function decodesApart(path: string, meta: VideoMeta, targets: number[], signal?: AbortSignal) {
	const keys = (await landingsFor(path, meta, targets, signal)).map(l => l?.key);
	return !meta.preroll && keys.every((key, i) => !i || (key !== undefined && key !== keys[i-1]));
}

async function landingsFor(path: string, meta: VideoMeta, targets: number[], signal?: AbortSignal) {
	const { boundary } = videoClock(meta);
	// The latest keyframe known before the target, if a seek close enough to it, or past it, has been looked up.
	const find = (t: number) => {
		const landing = meta.landings.findLast(l => l.key <= boundary(meta.interlaced ? Math.max(0, t - 0.25) : t));
		// Of several seeks there, the first may need no seek at all.
		return landing && landing.seek > t - 2.5 ? meta.landings.find(l => l.key === landing.key) : undefined;
	};
	// Without an index a seek can land anywhere. For little decoding, starting the process costs more than it saves.
	const seconds = Math.min(targets.at(-1)! - targets[0], 5 * targets.length);
	const missing = meta.preroll || seconds * meta.load < 0.4 ? [] : targets.filter(t => !find(t));
	if (missing.length) await findLandings(path, String(meta.streamIndex), meta.origin, missing.map(t => seekTime(meta, t)), signal).then(found => addLandings(meta, found), error => {
		if (signal?.aborted) throw error;
	});
	return targets.map(find);
}

async function readTargets(path: string, meta: VideoMeta, targets: number[], end: number,
	opts: Display & { maxBytes?: number; horizon?: number }, signal?: AbortSignal, { rgb, strict, every }: { rgb?: Size; strict?: boolean; every?: number } = {}) {
	const { horizon = 60 } = opts;
	const workers = large(meta) ? Math.min(opts.workers ?? videoWorkers, 8 / large(meta)) : opts.workers ?? videoWorkers;
	let maxBytes = opts.maxBytes ?? Infinity;
	if (!targets.length) return [];
	const landings = await landingsFor(path, meta, targets, signal), { boundary, seconds } = videoClock(meta);
	// Decode each group of pictures once, up to its last target.
	const runs: { targets: number[]; landing?: Landing; cost: number }[] = [];
	for (const [i, t] of targets.entries()) {
		const run = runs.at(-1), landing = landings[i], gap = run ? t - run.targets.at(-1)! : Infinity;
		const known = landing ? landing.key === run?.landing?.key : strict && !run?.landing;
		// Starting a process costs about 0.05 CPU seconds. Read on past a keyframe where that is cheaper.
		if (run && (every || known || (run.cost + gap) * meta.load < 0.25 && gap <= horizon && (run.landing || strict || gap <= 1.5 && run.targets.length < 12))) {
			run.targets.push(t);
			run.cost += gap;
		} else runs.push({ targets: [t], landing, cost: landing ? t - seconds(landing.key) : 5 });
	}
	const share = cpus().length * (opts.workers ?? videoWorkers) / videoWorkers / Math.min(workers, runs.length);
	// Longest first, so that no worker is left alone with it at the end.
	const order = [...runs.keys()].sort((a, b) => runs[b].cost - runs[a].cost);
	const results: Picture[][] = [];
	let failure: unknown;
	await videoPool(runs.length, workers, signal, async (n, stop) => {
		const i = order[n], run = runs[i].targets, landing = runs[i].landing, until = Math.min(runs[i+1]?.targets[0] ?? end, run.at(-1)! + horizon);
		const work = runs[i].cost * meta.load, threads = Math.round(Math.min(large(meta) === 2 ? 3 : 16, Math.max(2, share), Math.max(runs.length > 1 ? 2 : 8, work / 0.05)));
		const decode = async (part: number[], end: number) => {
			// Seeking just before a keyframe can cost an entire GOP. Require its decoded PTS,
			// not just a packet flag; on a bad index fall back to the original seek.
			const exact = meta.exact;
			if (strict && targets.length === 1 && !meta.preroll && !meta.interlaced && work >= 0.4 &&
				exact && exact.key === boundary(part[0])) {
				const frames = await decodeWindow(path, meta, part, end, opts, stop, { landing: exact, threads }).catch(error => {
					if (stop.aborted) throw error;
					return [];
				});
				if (frames[0]?.timestamp === seconds(exact.key)) return frames;
			}
			return decodeWindow(path, meta, part, end, opts, stop, { horizon, rgb, every, threads, landing: part === run ? landing : undefined, lead: strict ? 2 : 0.25 });
		};
		// Around damage, seek to each target so that only the damaged ones are lost. Callers report the times they did get.
		const damaged = (error: Error): Picture[] => {
			if (strict || stop.aborted || error.message !== decodeFailure) throw error;
			failure = error;
			return [];
		};
		const frames = results[i] = await decode(run, until).catch(async error => {
			const saved = damaged(error);
			for (const [j, t] of run.length > 1 ? run.entries() : []) saved.push(...await decode([t], run[j+1] ?? until).catch(damaged));
			return saved;
		});
		for (const frame of frames) maxBytes -= 4 * Math.ceil(frame.data.length / 3);
		if (maxBytes < 0) throw new VideoError("Video frames too large. Reduce fps or maxEdge.");
	});
	const pictures = results.flat();
	if (failure && !pictures.length) throw failure;
	return pictures;
}

// Targets must be keyframe times. Decoding only keyframes in a few passes is far
// cheaper than seeking, unless most keyframes in the range (total) are unwanted.
export async function readKeyframes(path: string, meta: VideoMeta, targets: number[], total: number, end: number, opts: Display, signal?: AbortSignal) {
	const runs = total > 12 * targets.length ? targets.length : Math.min(8, targets.length), edge = (i: number) => Math.floor(i * targets.length / runs);
	const results = await videoPool(runs, videoWorkers, signal, (i, stop) => {
		const run = targets.slice(edge(i), edge(i + 1)), until = Math.min(end, run.at(-1)! + 1);
		// Around damage, seek to each keyframe so that only the damaged ones are lost.
		const damaged = (work: Promise<Picture[]>, next: () => Picture[] | Promise<Picture[]>) => work.catch(error => {
			if (stop.aborted || error.message !== decodeFailure) throw error;
			return next();
		});
		return damaged(decodeWindow(path, meta, run, until, opts, stop, { keys: true }),
			() => damaged(readTargets(path, meta, run, until, { ...opts, workers: 1 }, stop), () => []));
	});
	return results.flat().map(jpeg);
}

export function videoClock(meta: VideoMeta) {
	const [num, den] = meta.timeBase.split("/").map(Number);
	const origin = meta.origin * den / num;
	const epsilon = (n: number) => 4 * Number.EPSILON * Math.abs(n);
	const originTicks = Math.abs(origin - Math.round(origin)) <= epsilon(origin) ? Math.round(origin) : origin;
	// Compare integer PTS, not rounded pts_time strings. Suppress only floating
	// point noise at exact tick boundaries (e.g. 0.1 + 0.2 at 10 Hz).
	function boundary(seconds: number, tolerance = 0) {
		const offset = seconds * den / num;
		const result = Math.ceil(originTicks + offset - tolerance - epsilon(originTicks) - epsilon(offset));
		if (!Number.isSafeInteger(result)) throw new VideoError("Video interval outside timestamp range");
		return result;
	}
	return { boundary, ticks: den / num, seconds: (pts: number) => (pts - originTicks) * num / den };
}

// Tone-map in 16-bit RGB after scaling, with filters every FFmpeg build has. Decode to
// linear light (1/5 = 203 nits, SDR white), convert BT.2020 to BT.709, then keep ordinary
// colors as they are and squeeze only the highlights, up to 1000 nits, into the top fifth.
function toneMap(hdr: "hlg" | "pq") {
	const all = (e: string) => `lutrgb=${["r", "g", "b"].map(c => `${c}='${e}'`).join(":")}`;
	const nits = hdr === "pq"
		? "10000*pow(max(pow(val/65535,1/78.84375)-0.8359375,0)/(18.8515625-18.6875*pow(val/65535,1/78.84375)),1/0.1593017578125)"
		: "1000*pow(if(lte(val/65535,0.5),pow(val/65535,2)/3,(exp((val/65535-0.55991073)/0.17883277)+0.28466892)/12),1.2)";
	return ["format=gbrp16le", all(`65535*min(1,${nits}/1015)`),
		"colorchannelmixer=1.6605:-0.5876:-0.0728:0:-0.1246:1.1329:-0.0083:0:-0.0182:-0.1006:1.1187",
		all("st(0,val/13107);st(1,(ld(0)-0.8)/0.2);65535*pow(if(lt(ld(0),0.8),ld(0),0.8+0.2*ld(1)*(1+ld(1)/441)/(1+ld(1))),1/2.2)"),
		"scale=out_color_matrix=bt601"];
}

// Print times that can be reused as a start. Rounding up would skip the frame.
// The epsilon keeps exact ticks such as 1.001, which is 1000.999… ms in binary.
export function printTime(seconds: number, digits = 3) {
	const n = seconds * 10 ** digits;
	return Math.floor(n + 4 * Number.EPSILON * Math.abs(n)) / 10 ** digits;
}

// Slides and screen recordings can hold one picture for minutes. When a window starts
// inside such a hold, say when that picture appeared instead of looking empty.
export async function heldSince(path: string, meta: VideoMeta, start: number, signal?: AbortSignal) {
	const { boundary, seconds } = videoClock(meta), zero = boundary(0), first = boundary(start);
	const parse = (text: string) => [...text.matchAll(/^(-?\d+)\D*\n/gm)].map(([, pts]) => Number(pts));
	// Packets come in decode order, so a later reference frame precedes the B-frames shown before it.
	// 64 packets past the start is beyond any codec's reordering. An open-ended interval can print nothing.
	let later = 0;
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-select_streams", String(meta.streamIndex),
		"-read_intervals", `${ffmpegTime(start + meta.origin)}%${ffmpegTime(start + meta.origin + 1e6)}`, "-show_entries", "packet=pts", "-of", "csv=p=0", "-i", path], signal,
		{ maxBuffer: 16 * 1024 * 1024, enough: chunk => (later += parse(chunk).filter(pts => pts >= first).length) >= 64 });
	const earlier = parse(stdout.toString()).filter(pts => pts >= zero && pts < first);
	return earlier.length ? seconds(earlier.reduce((a,b) => Math.max(a,b))) : undefined;
}

// With logs disabled, fd 2 is a packet index. Use sizes, not JPEG marker scans.
export const packetIndex = ["-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{pts} {tb} {size}"];
export function splitPackets(stdout: Buffer, stderr: Buffer, rawSize?: number) {
	let offset = 0;
	const packets = stderr.toString().split("\n").filter(Boolean).map(line => {
		const [stamp, base, bytes] = line.split(" "), pts = Number(stamp), size = Number(bytes), from = offset;
		offset += size;
		if (!Number.isSafeInteger(pts) || !Number.isSafeInteger(size) || size < 3 || offset > stdout.length) throw new VideoError("Invalid video packet index");
		const data = stdout.subarray(from, offset);
		if (rawSize ? size !== rawSize : size < 4 || data.readUInt16BE(0) !== 0xffd8 || data.readUInt16BE(size - 2) !== 0xffd9) throw new VideoError("Invalid video frame");
		return { pts, base, data };
	});
	if (offset !== stdout.length) throw new VideoError("Incomplete video packet index");
	return packets;
}

async function decodeWindow(path: string, meta: VideoMeta, targets: number[], end: number,
	{ maxEdge, crop, maxBytes }: Display & { maxBytes?: number }, signal: AbortSignal | undefined, { rgb, every, horizon = Infinity, landing, lead = 0.25, threads = 2, keys = false }: { rgb?: Size; every?: number; horizon?: number; landing?: Landing; lead?: number; threads?: number; keys?: boolean }): Promise<Picture[]> {
	const start = targets[0];
	const { x, y, width, height } = crop ?? { x: 0, y: 0, width: meta.width, height: meta.height };
	const { boundary, seconds } = videoClock(meta);
	const first = boundary(start), stop = boundary(end);
	// A frame satisfies every target it crosses, even if a VFR gap spans
	// several. Select it just once. Never synthesize or retime frames with fps.
	const crossings: string[] = [];
	for (const [i, t] of targets.entries()) {
		const target = boundary(t);
		if (target >= stop) break;
		crossings.push(`${targets[i+1] - t > horizon ? `lt(pts,${boundary(t + horizon)})*` : ""}gte(pts,${target})*if(isnan(prev_selected_pts),1,lt(prev_selected_pts,${target}))`);
	}
	if (!crossings.length) return [];
	const pick = every === undefined ? crossings.join("+")
		: `gte(pts,${first})*(isnan(prev_selected_pts)+gte(pts-prev_selected_pts,${every / 2}))`;
	const scale = Math.min(1, maxEdge / Math.max(width, height));
	const scaled = (n: number) => Math.max(1, Math.round(n * scale));
	const filtersFor = (witness: boolean) => [
		// JPEG and our RGB conversion are BT.601/full range by default; tag what FFmpeg would misread.
		...(meta.matrix ? [`setparams=colorspace=${meta.matrix}`] : []),
		// Needs neighbouring frames, so it runs before select. It doubles the clock.
		...(meta.interlaced && !keys ? ["bwdif=mode=send_frame:deint=interlaced", "settb=intb*2"] : []),
		`select='lt(pts,${stop})*(${witness ? "isnan(prev_selected_pts)+" : ""}${pick})'`,
		// FFmpeg autorotates before user filters. Normalize anamorphic sources
		// to the same square-pixel coordinates as the model's display crop.
		// A stream may also change size midway.
		`scale=${meta.width}:${meta.height}`,
		// Hardware frames interleave the two color planes, and cropping those shifts the color. Convert here:
		// before the scale, FFmpeg would convert every frame it decodes.
		...(hardware(meta).length ? [`format=${meta.pixels}`] : []), "setsar=1",
		`crop=${width}:${height}:${x}:${y}:exact=1`,
		`scale=${rgb?.width ?? scaled(width)}:${rgb?.height ?? scaled(height)}` + (meta.hdr ? "" : ":out_color_matrix=bt601"),
		...(meta.hdr ? toneMap(meta.hdr) : []), "setsar=1",
	];
	// Input-side seek and duration bound the decode even when select emits
	// nothing. Keep preroll and a reorder margin outside the strict PTS gate.
	for (let preroll = Math.max(lead, meta.preroll);; preroll *= 4) {
		const seek = landing?.seek ?? Math.max(0, start - preroll);
		// Without an index a seek can land inside a GOP, and the decoder then drops
		// everything up to the next keyframe. Also select the first decoded frame: only
		// one at or before the target proves that nothing is missing.
		const witness = meta.preroll > 0 && seek > 0;
		const frames = await decodeRun(witness ? -Infinity : first - 1, seek, filtersFor(witness), crossings.length + (witness ? 1 : 0));
		if (!witness) return frames;
		if (!frames.length || frames[0].pts > first) continue;
		meta.preroll = Math.max(meta.preroll, preroll);
		return frames[0].pts < first ? frames.slice(1) : frames.slice(0, crossings.length);
	}

	async function decodeRun(last: number, seek: number, filters: string[], count: number) {
		const decode = (extra: string[]) => {
			const run = () => runVideoTool("ffmpeg", [
				"-nostdin", "-xerror", ...extra, "-copyts", "-reinit_filter", "0", "-filter_threads", threads > 2 ? "2" : "1", ...videoInput,
				// 8K frames are 100 MB each.
				...(meta.width * meta.height > 9e6 ? [] : ["-threads", String(threads)]),
				// Not -discard: dropping packets before the decoder shifts keyframe times when there are B-frames.
				...(keys ? ["-skip_frame", "nokey"] : []), ...(seek ? ["-ss", ffmpegTime(seek)] : []),
				// A known landing can lie before the seek time. Keep the frames in between.
				...(landing ? ["-noaccurate_seek"] : []), "-t", ffmpegTime(end - (landing ? Math.min(seek, seconds(landing.key)) : seek) + 1), "-i", path,
				"-map", `0:${meta.streamIndex}`, "-vf", filters.join(","), "-frames:v", String(count),
				"-fps_mode", "passthrough", "-enc_time_base", meta.timeBase, "-threads", "1",
				...(rgb ? ["-c:v", "rawvideo", "-pix_fmt", "rgb24"] : jpegEncoder),
				...packetIndex, "-f", rgb ? "rawvideo" : "image2pipe", "pipe:1",
			], signal, keys || rgb || !maxBytes ? { maxBuffer: 64 * 1024 * 1024 } : {}); // One run can hold every picture of a text search.
			return decoding(meta, run, signal);
		};
		// A cut-off recording ends in a partial packet. Drop it and retry, still failing on
		// decoder errors: concealed damage and encrypted video look like real pictures.
		const retry = (extra: string[]) => (error: Error) => {
			if (signal?.aborted || error.message !== decodeFailure) throw error;
			return decode(extra);
		};
		const accelerated = hardware(meta);
		const { stdout, stderr } = await (accelerated.length ? decode(accelerated).catch(retry([])) : decode([]))
			.catch(retry(["-fflags", "+discardcorrupt"]));
		return splitPackets(stdout, stderr, rgb && rgb.width * rgb.height * 3).map(({ pts, base, data }) => {
			if (base !== meta.timeBase || pts <= last || pts >= stop) throw new VideoError("Invalid video packet index");
			last = pts;
			return { pts, timestamp: seconds(pts), data };
		});
	}
}
