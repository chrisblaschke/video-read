// Trusted, already-authorized local files only. The allowlists exclude playlists,
// image sequences and network protocols; they do not sandbox a native decoder.
import { cancelled, VideoError } from "./errors.ts";
import { cpus } from "node:os";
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
	preroll: number; // Seconds to seek ahead of a target. Nonzero without a keyframe index; grows with the GOP.
}

export interface FrameOptions {
	start: number; end: number; fps: number; maxEdge: number; workers?: number;
	crop?: { x: number; y: number; width: number; height: number };
}

export const videoWorkers = Math.min(10, Math.max(6, cpus().length - 2));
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
	options: { stdin?: Buffer; maxBuffer?: number; failure?: string; timeout?: number; partial?: boolean; enough?: (chunk: string) => boolean } = {}) {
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
		child.stdin?.on("error", () => {}).end(options.stdin);
	});
}

interface Stream {
	index: number; codec_type: string; codec_name?: string; pix_fmt?: string; width: number; height: number;
	avg_frame_rate: string; r_frame_rate: string; field_order?: string; sample_aspect_ratio?: string; time_base: string;
	start_pts?: number; start_time?: string; color_space?: string; color_transfer?: string;
	disposition?: { attached_pic?: number; timed_thumbnails?: number; still_image?: number };
	side_data_list?: { rotation?: number }[];
}

function ratio(value: string) {
	const [num, den] = value.split("/").map(Number);
	return num / den;
}

export async function probeVideo(path: string, signal?: AbortSignal): Promise<VideoMeta> {
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-show_entries", [
		"format=format_name,start_time,duration", "stream=index,codec_type,codec_name,pix_fmt,width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,field_order,time_base,start_time,start_pts,color_space,color_transfer",
		"stream_disposition=attached_pic,timed_thumbnails,still_image", "stream_side_data=rotation",
	].join(":"), "-of", "json", "-i", path], signal);
	let info: { streams: Stream[]; format: { format_name: string; start_time?: string; duration?: string } };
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
	return {
		duration: Number.isFinite(duration) && duration > 0 ? duration : null,
		width: swap ? height : displayWidth, height: swap ? displayWidth : height, normalizePixels: displayWidth !== width,
		fps: Number.isFinite(fps) && fps > 0 ? fps : null,
		audioStreams: streams.filter(s => s.codec_type === "audio").length,
		codec: video.codec_name, pixels: video.pix_fmt, streamIndex: video.index, rotation, origin, timeBase, hdr,
		matrix: tagged ? undefined : hdr ? "bt2020nc" : width >= 1280 || height > 576 ? "bt709" : undefined,
		interlaced: /^(tt|bb|tb|bt)$/.test(video.field_order ?? ""),
		constantRate: Math.abs(ratio(video.r_frame_rate) / fps - 1) < 0.01,
		preroll: /^mpeg(ts)?$/.test(format.format_name) ? 2.5 : 0,
	};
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
		(end - start) * fps > 32 + 1e-8 || !Number.isSafeInteger(maxEdge) || maxEdge < 1 || maxEdge > 1920)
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
		return (await decodeWindow(path, meta, targets, end, opts, signal, targets.length === 1, undefined, every)).map(jpeg);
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

// Lossless RGB for sheets. Bound each dense pass to 12 RGB frames (<4 MiB even at 320²).
export async function readThumbnails(path: string, meta: VideoMeta, targets: number[], end: number,
	size: Size, signal?: AbortSignal) {
	if (targets.length > 128 || !Number.isFinite(end) ||
		targets.some((t, i) => !Number.isFinite(t) || t < 0 || t >= end || (i > 0 && t <= targets[i-1])) ||
		![size.width, size.height].every(n => Number.isInteger(n) && n > 0 && n <= 320)) throw new VideoError("Invalid thumbnails");
	return readTargets(path, meta, targets, end, { maxEdge: 320 }, signal, size);
}

async function readTargets(path: string, meta: VideoMeta, targets: number[], end: number,
	opts: Display & { maxBytes?: number; horizon?: number }, signal?: AbortSignal, rgb?: Size) {
	const { workers = videoWorkers, horizon = 60 } = opts;
	let maxBytes = opts.maxBytes ?? Infinity;
	const runs: number[][] = [];
	for (const t of targets) {
		const run = runs.at(-1);
		if (run && run.length < (rgb ? 12 : 3) && t - run.at(-1)! <= Math.min(1.5, horizon)) run.push(t);
		else runs.push([t]);
	}
	const parallel = runs.length === targets.length || workers > videoWorkers ? workers : Math.min(workers, 6);
	let failure: unknown;
	const results = await videoPool(runs.length, parallel, signal, async (i, stop) => {
		const run = runs[i], until = Math.min(runs[i+1]?.[0] ?? end, run.at(-1)! + horizon);
		const frames = await decodeWindow(path, meta, run, until, opts, stop, true, rgb).catch(error => {
			// Leave out a damaged stretch. Callers report the times they did get.
			if (stop.aborted || error.message !== decodeFailure) throw error;
			failure = error;
			return [];
		});
		for (const frame of frames) maxBytes -= 4 * Math.ceil(frame.data.length / 3);
		if (maxBytes < 0) throw new VideoError("Video frames too large. Reduce fps or maxEdge.");
		return frames;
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
		return damaged(decodeWindow(path, meta, run, until, opts, stop, true, undefined, undefined, true),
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

async function decodeWindow(path: string, meta: VideoMeta, targets: number[], end: number,
	{ maxEdge, crop }: Display, signal: AbortSignal | undefined, exact: boolean, rgb?: Size, every?: number, keys = false): Promise<Picture[]> {
	const start = targets[0];
	const { x, y, width, height } = crop ?? { x: 0, y: 0, width: meta.width, height: meta.height };
	const { boundary, seconds } = videoClock(meta);
	const first = boundary(start), stop = boundary(end);
	// A frame satisfies every target it crosses, even if a VFR gap spans
	// several. Select it just once. Never synthesize or retime frames with fps.
	const crossings: string[] = [];
	for (const t of targets) {
		const target = boundary(t);
		if (target >= stop) break;
		crossings.push(`gte(pts,${target})*if(isnan(prev_selected_pts),1,lt(prev_selected_pts,${target}))`);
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
	for (let preroll = Math.max(exact ? 0.25 : 2, meta.preroll);; preroll *= 4) {
		const seek = Math.max(0, start - preroll);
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
		const decode = (extra: string[]) => runVideoTool("ffmpeg", [
			"-nostdin", "-xerror", ...extra, "-copyts", "-reinit_filter", "0", "-filter_threads", exact ? "1" : "2", ...videoInput,
			// One dense window decodes alone; sparse runs already share the CPU. 8K frames are 100 MB each.
			...(exact || meta.width * meta.height > 9e6 ? [] : ["-threads", "8"]),
			// Not -discard: dropping packets before the decoder shifts keyframe times when there are B-frames.
			...(keys ? ["-skip_frame", "nokey"] : []), ...(seek ? ["-ss", ffmpegTime(seek)] : []), "-t", ffmpegTime(end - seek + 1), "-i", path,
			"-map", `0:${meta.streamIndex}`, "-vf", filters.join(","), "-frames:v", String(count),
			"-fps_mode", "passthrough", "-enc_time_base", meta.timeBase, "-threads", "1",
			...(rgb ? ["-c:v", "rawvideo", "-pix_fmt", "rgb24"] : jpegEncoder),
			// With logs disabled, fd 2 is a packet index. Use sizes, not JPEG marker scans.
			"-stats_mux_pre", "pipe:2", "-stats_mux_pre_fmt", "{pts} {tb} {size}", "-f", rgb ? "rawvideo" : "image2pipe", "pipe:1",
		], signal, keys ? { maxBuffer: 64 * 1024 * 1024 } : {});
		// A cut-off recording ends in a partial packet. Drop it and retry, still failing on
		// decoder errors: concealed damage and encrypted video look like real pictures.
		const retry = (extra: string[]) => (error: Error) => {
			if (signal?.aborted || error.message !== decodeFailure) throw error;
			return decode(extra);
		};
		const accelerated = hardware(meta);
		const { stdout, stderr } = await (accelerated.length ? decode(accelerated).catch(retry([])) : decode([]))
			.catch(retry(["-fflags", "+discardcorrupt"]));
		const frames: (Picture & { pts: number })[] = [];
		let offset = 0;
		for (const line of stderr.toString().split("\n")) {
			if (!line) continue;
			const [stamp, base, bytes] = line.split(" ");
			const pts = Number(stamp), size = Number(bytes);
			if (base !== meta.timeBase || !Number.isSafeInteger(pts) || pts <= last || pts >= stop ||
				!Number.isSafeInteger(size) || size < (rgb ? 3 : 4) || offset + size > stdout.length) throw new VideoError("Invalid video packet index");
			if (rgb ? size !== rgb.width * rgb.height * 3 : stdout.readUInt16BE(offset) !== 0xffd8 || stdout.readUInt16BE(offset + size - 2) !== 0xffd9) {
				throw new VideoError("Invalid video frame");
			}
			frames.push({ pts, timestamp: seconds(pts), data: stdout.subarray(offset, offset + size) });
			last = pts;
			offset += size;
		}
		if (offset !== stdout.length) throw new VideoError("Incomplete video packet index");
		return frames;
	}
}
