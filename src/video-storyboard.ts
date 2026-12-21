// Contact sheets for trusted local video. Decode each moment once, compose in
// RGB and encode only the final sheet. No platform fonts or drawtext required.
import { VideoError } from "./errors.ts";
import { ffmpegTime } from "./media-audio.ts";
import { analyzePacketStats, pickDistinct } from "./video-events.ts";
import { cancelled, jpegEncoder, readThumbnails, runVideoTool, videoClock, videoInput, videoPool, type VideoMeta } from "./video-frames.ts";

const side = 4, capacity = side ** 2, byteLimit = 6 * 1024 * 1024;
type StoryboardOptions = { start: number; end: number; samples: number; scene?: boolean; maxSheets?: number; maxBytes?: number };
type Tile = { id: number; pts: number; timecode: string };

// Five bits per row, MSB left. A narrow colon/space keeps even #128 and
// hour-scale timestamps inside the 128 px portrait economy strip.
const glyphs: Record<string, number[]> = {
	"0": [14,17,19,21,25,17,14], "1": [4,12,4,4,4,4,14], "2": [14,17,1,2,4,8,31],
	"3": [30,1,1,14,1,1,30], "4": [2,6,10,18,31,2,2], "5": [31,16,16,30,1,1,30],
	"6": [14,16,16,30,17,17,14], "7": [31,1,2,4,8,8,8], "8": [14,17,17,14,17,17,14],
	"9": [14,17,17,15,1,1,14], "#": [10,10,31,10,31,10,10], ":": [0,1,1,0,1,1,0],
};
const two = (n: number) => String(n).padStart(2, "0");
function timecode(pts: number) {
	const hours = Math.floor(pts / 3600);
	return (hours ? `${hours}:` : "") + two(Math.floor(pts / 60) % 60) + ":" + two(Math.floor(pts) % 60);
}

function label(dst: Buffer, stride: number, left: number, top: number, width: number, strip: number, tile: Tile) {
	const text = `#${two(tile.id)} ${tile.timecode}`;
	const advance = (c: string) => c === " " ? 6 : c === ":" ? 4 : 12;
	const length = [...text].reduce((n, c) => n + advance(c), 0) - 2;
	const scale = Math.min(1, (width - 4) / length);
	const x = left + Math.floor((width - length * scale) / 2), y = top + Math.floor((strip - 14) / 2);
	let pen = 0;
	for (const c of text) {
		const rows = glyphs[c], columns = c === ":" ? 1 : 5;
		for (let row = 0; rows && row < 7; row++) {
			for (let col = 0; col < columns; col++) {
				if (!(rows[row] & (1 << (columns - col - 1)))) continue;
				const a = x + Math.round((pen + col * 2) * scale);
				const b = x + Math.round((pen + col * 2 + 2) * scale);
				for (let dy = 0; dy < 2; dy++) {
					const offset = (y + row * 2 + dy) * stride;
					dst.fill(255, (offset + a) * 3, (offset + b) * 3);
				}
			}
		}
		pen += advance(c);
	}
}

async function packetCandidates(path: string, meta: VideoMeta, start: number, end: number, signal?: AbortSignal) {
	try {
		const { lowMotionWindows, highMotionWindows } = await analyzePacketStats(path, meta,
			{ start, end, limit: 12, minSpacing: Math.max(10, (end - start) / 64) }, signal);
		// Alternate ranked troughs and peaks so neither can exhaust the extra slots.
		return Array.from({ length: Math.max(lowMotionWindows.length, highMotionWindows.length) }, (_, i) =>
			[lowMotionWindows[i], highMotionWindows[i]]).flat().filter(Boolean).map(bin => (bin.start + bin.end) / 2);
	} catch {
		if (signal?.aborted) throw cancelled();
		return []; // Packet metadata is optional; decoding may still work.
	}
}

async function sceneCandidates(path: string, meta: VideoMeta, start: number, end: number, signal?: AbortSignal) {
	const deadline = AbortSignal.timeout(15_000);
	const stop = signal ? AbortSignal.any([signal, deadline]) : deadline;
	try {
		// Keep integer source PTS: input seeking resets pts_time without -copyts,
		// and its rounded text can push a thumbnail past the actual cut.
		const { stderr } = await runVideoTool("ffmpeg", ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats",
			"-copyts", "-filter_threads", "1", "-skip_frame", "nokey", ...videoInput,
			"-ss", ffmpegTime(start), "-t", ffmpegTime(end - start), "-i", path, "-map", `0:${meta.streamIndex}`, "-an",
			"-vf", "scale=128:72,select='gt(scene,0.15)',metadata=print:key=lavfi.scene_score,showinfo", "-f", "null", "-"],
			stop, { maxBuffer: 16 * 1024 * 1024 });
		const clock = videoClock(meta);
		const cuts: { time: number; score: number }[] = [];
		let previous = -Infinity;
		const frames = /lavfi\.scene_score=([\d.]+)\s+.*?\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:/g;
		for (const [, value, pts] of stderr.toString().matchAll(frames)) {
			const time = clock.seconds(Number(pts)), score = Number(value);
			if (!(time >= start && time < end) || !Number.isFinite(score)) continue;
			// One cut per burst, preferring the first unless a stronger cut follows.
			if (time - previous >= 3) { cuts.push({ time, score }); previous = time; }
			else if (score > cuts.at(-1)!.score) cuts[cuts.length - 1] = { time, score };
		}
		return cuts.sort((a,b) => b.score - a.score).map(c => c.time);
	} catch {
		if (signal?.aborted) throw cancelled();
		return []; // A failed or slow scan must not prevent a normal storyboard.
	}
}

export function storyboardTimes(start: number, end: number, samples: number, candidates: readonly number[] = [],
	{ minSpacingSec }: { minSpacingSec?: number } = {}) {
	const grid = (n: number) => Array.from({ length: n }, (_, i) => start + i * (end - start) / n);
	const count = Math.round(samples * 0.8), step = (end - start) / count;
	const spacing = minSpacingSec === undefined ? 0.35 * step : Math.min(minSpacingSec, 0.35 * step);
	const times = pickDistinct(candidates.filter(t => t >= start && t < end), samples,
		(a,b) => Math.abs(a-b) < spacing, grid(count));
	if (times.length === count) return { targets: grid(samples), sampling: "uniform" as const };
	const occupied = new Set(times.slice(count).map(t => Math.floor((t - start) / step)));
	// Spread any unfilled slots evenly over the remaining whole grid intervals.
	const free = times.slice(0, count).filter((_, i) => !occupied.has(i));
	const remaining = samples - times.length;
	for (let i = 0; i < remaining; i++) {
		times.push(free[Math.floor((i + 0.5) * free.length / remaining)] + step / 2);
	}
	return { targets: times.sort((a,b) => a - b), sampling: "hybrid" as const };
}

async function storyboardPlan(path: string, meta: VideoMeta, opts: StoryboardOptions, signal?: AbortSignal) {
	const { start, end, samples } = opts;
	if (opts.scene) {
		const cuts = await sceneCandidates(path, meta, start, end, signal);
		const plan = storyboardTimes(start, end, samples, cuts, { minSpacingSec: 0.5 });
		if (plan.sampling !== "uniform") return { targets: plan.targets, sampling: "scene" as const };
	}
	const candidates = end - start > 900 && samples >= 48 ? await packetCandidates(path, meta, start, end, signal) : [];
	return storyboardTimes(start, end, samples, candidates);
}

class StoryboardByteLimit extends VideoError {}
export async function generateStoryboard(path: string, meta: VideoMeta, opts: StoryboardOptions, signal?: AbortSignal) {
	if (signal?.aborted) throw cancelled();
	const { start, end, samples, maxSheets = 8, maxBytes = byteLimit } = opts;
	if (!Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start ||
		!Number.isInteger(maxSheets) || maxSheets < 1 || maxSheets > 8 || !Number.isInteger(samples) || samples < 1 ||
		samples > maxSheets * capacity || !Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > byteLimit)
		throw new VideoError("Invalid storyboard interval, samples, sheet or byte budget");
	const { targets, sampling } = await storyboardPlan(path, meta, opts, signal);
	const size = tileSize(meta, "balanced");
	const frames = await readThumbnails(path, meta, targets, end, size, signal);
	const board = await renderSheets(frames, size, maxBytes, signal).catch(async error => {
		if (!(error instanceof StoryboardByteLimit)) throw error;
		// Resize packed RGB once. Keep the original PTS and redraw labels at native size.
		const small = tileSize(meta, "economy"), bytes = small.width * small.height * 3;
		const { stdout } = await runVideoTool("ffmpeg", ["-threads", "1", "-filter_threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
			"-s", `${size.width}x${size.height}`, "-i", "pipe:0", "-s", `${small.width}x${small.height}`, "-f", "rawvideo", "pipe:1"],
			signal, { stdin: Buffer.concat(frames.map(f => f.data)), maxBuffer: bytes * frames.length, failure: "Cannot resize storyboard" });
		if (stdout.length !== bytes * frames.length) throw new VideoError("Incomplete storyboard resize");
		frames.forEach((f,i) => f.data = stdout.subarray(i * bytes, (i+1) * bytes));
		return renderSheets(frames, small, maxBytes, signal);
	});
	return { ...board, sampling };
}

function tileSize(meta: VideoMeta, layout: "balanced" | "economy") {
	const portrait = meta.height > meta.width;
	const [w, h, strip] = layout === "balanced" ? (portrait ? [160,256,22] : [256,160,22])
		: (portrait ? [128,224,20] : [192,128,20]);
	const scale = Math.min(w / meta.width, (h - strip) / meta.height);
	return { layout, w, h, strip, width: Math.max(1, Math.round(meta.width * scale)), height: Math.max(1, Math.round(meta.height * scale)) };
}

async function renderSheets(frames: Awaited<ReturnType<typeof readThumbnails>>, size: ReturnType<typeof tileSize>, maxBytes: number, signal?: AbortSignal) {
	const { layout, w, h, strip, width: tw, height: th } = size;
	const width = w * side, height = h * side;
	let totalBytes = 0;
	const sheets = await videoPool(Math.ceil(frames.length / capacity), 3, signal, async (index, stop) => {
		const canvas = Buffer.alloc(width * height * 3);
		const tiles: Tile[] = [];
		const first = index * capacity;
		for (const [i, frame] of frames.slice(first, first + capacity).entries()) {
			const left = (i % side) * w, top = Math.floor(i / side) * h;
			const x = left + Math.floor((w - tw) / 2), y = top + Math.floor((h - strip - th) / 2);
			for (let row = 0; row < th; row++) {
				frame.data.copy(canvas, ((y + row) * width + x) * 3, row * tw * 3, (row + 1) * tw * 3);
			}
			const tile = { id: first + i + 1, pts: frame.timestamp, timecode: timecode(frame.timestamp) };
			label(canvas, width, left, top + h - strip, w, strip, tile);
			tiles.push(tile);
		}
		const { stdout } = await runVideoTool("ffmpeg", ["-nostdin", "-filter_threads", "1", "-f", "rawvideo",
			"-pixel_format", "rgb24", "-video_size", `${width}x${height}`, "-threads", "1", "-i", "pipe:0",
			"-frames:v", "1", "-threads", "1", ...jpegEncoder, "-f", "image2pipe", "pipe:1"],
			stop, { stdin: canvas, failure: "Cannot encode storyboard" });
		const data = stdout.toString("base64"), bytes = data.length; // serialized media budget, like readFrames
		totalBytes += bytes;
		if (totalBytes > maxBytes) throw new StoryboardByteLimit("Storyboard byte budget exceeded; reduce samples");
		return { index, data, mimeType: "image/jpeg" as const, bytes, width, height, tiles };
	});
	return { sheets, layout, totalMoments: frames.length, totalBytes };
}
