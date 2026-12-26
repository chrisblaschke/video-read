// Packet size reflects the encoder as well as motion; these are leads, not labels.
import { open } from "node:fs/promises";
import { throwIfAborted, VideoError } from "./errors.ts";
import { ffmpegTime } from "./media-audio.ts";
import { cancelled, decoding, hardware, runVideoTool, videoClock, videoInput, videoPool, videoWorkers, type VideoMeta } from "./video-frames.ts";

type Span = { start: number; end: number };
type Range = Partial<Span>;
const hz = 16000, perMs = hz / 1000;
function interval(meta: VideoMeta, opts: Range, signal?: AbortSignal): Span {
	if (signal?.aborted) throw cancelled();
	const { start = 0, end = meta.duration } = opts;
	if (end === null || !Number.isFinite(start) || !Number.isFinite(end) || start < 0 || end <= start || end > Number.MAX_SAFE_INTEGER / hz || end - start > 86400)
		throw new VideoError("Choose a finite analysis window up to 24 hours");
	return { start, end };
}

export const packetBins = async (path: string, meta: VideoMeta, opts: Range, signal?: AbortSignal) =>
	(await packetScan(path, meta, opts, signal)).timeline;

export async function packetScan(path: string, meta: VideoMeta, opts: Range, signal?: AbortSignal) {
	const { start, end } = interval(meta, opts, signal);
	// No decode. Scan in demux order, but bucket with presentation ticks (B frames are out of order).
	const { pts: stamps, size: sizes, key: starts } = await packets(path, meta, signal);
	const clock = videoClock(meta);
	const timeline = Array.from({ length: Math.ceil(end - start) }, (_, i) =>
		({ start: start + i, end: Math.min(end, start + i + 1), bytes: 0, packets: 0, largest: 0 }));
	const keys: number[] = [];
	// Keyframes dwarf flashes on quiet screens. Keep each second's largest *other*
	// packet and its exact timestamp: even a single picture can fall between samples.
	const peaks = timeline.map(() => ({ size: 0, time: 0 }));
	const edges = [...timeline.map(s => clock.boundary(s.start)), clock.boundary(end)];
	for (let n = 0; n < stamps.length; n++) {
		const pts = stamps[n], size = sizes[n];
		if (pts < edges[0] || pts >= edges[timeline.length]) continue;
		// Estimate the bin, then settle boundary ties on integer ticks.
		let i = Math.max(0, Math.min(timeline.length - 1, Math.floor(clock.seconds(pts) - start)));
		if (pts < edges[i]) i--;
		else if (pts >= edges[i+1]) i++;
		const bin = timeline[i];
		bin.bytes += size;
		bin.largest = Math.max(bin.largest, size);
		if (starts[n]) keys.push(clock.seconds(pts));
		else if (size > peaks[i].size) {
			peaks[i].size = size;
			peaks[i].time = clock.seconds(pts);
		}
		bin.packets++;
	}
	return { timeline, peaks, keys: keys.sort((a,b) => a - b) };
}

type Packets = { pts: ArrayLike<number>; size: ArrayLike<number>; key: ArrayLike<number> };

// Discovery asks for the packets of one recording several times. The caller checks that the file hasn't changed.
const scans = new WeakMap<VideoMeta, Promise<Packets>>();
async function packets(path: string, meta: VideoMeta, signal?: AbortSignal): Promise<Packets> {
	const known = scans.get(meta), scan = known ?? mp4Packets(path, meta).catch(() => undefined).then(p => p ?? probePackets(path, meta, signal));
	scans.set(meta, scan);
	try {
		const found = await scan;
		throwIfAborted(signal);
		return found;
	} catch (error) {
		if (scans.get(meta) === scan) scans.delete(meta);
		// Another caller's cancellation isn't ours.
		if (known && !signal?.aborted) return packets(path, meta, signal);
		throw error;
	}
}

async function probePackets(path: string, meta: VideoMeta, signal?: AbortSignal): Promise<Packets> {
	// Limit probe output even for pathological files.
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-select_streams", String(meta.streamIndex),
		"-show_entries", "packet=pts,size,flags", "-of", "csv=p=0", "-i", path], signal,
		{ maxBuffer: 64 * 1024 * 1024, timeout: 30_000, failure: "Cannot inspect video packets" });
	const pts: number[] = [], size: number[] = [], key: number[] = []; // In demux order.
	// "pts,size,K__" per line, read as bytes: an hour has 100,000 or more. A packet without a time says N/A.
	for (let i = 0; i < stdout.length; i = stdout.indexOf(10, i) + 1 || stdout.length) {
		const negative = stdout[i] === 45, from = i += Number(negative);
		let a = 0, b = 0;
		for (; stdout[i] >= 48 && stdout[i] <= 57; i++) a = a * 10 + stdout[i] - 48;
		if (i === from || stdout[i++] !== 44) continue;
		for (; stdout[i] >= 48 && stdout[i] <= 57; i++) b = b * 10 + stdout[i] - 48;
		pts.push(negative ? -a : a);
		size.push(b);
		key.push(Number(stdout[i + 1] === 75));
	}
	return { pts, size, key };
}

// MP4 and MOV files list every packet's time and size in one small index, while ffprobe reads the
// whole file to say the same. Give up on anything unusual (fragments, several edits, cut-off files).
async function mp4Packets(path: string, meta: VideoMeta): Promise<Packets | undefined> {
	const file = await open(path);
	try {
		const { size: length } = await file.stat(), head = Buffer.alloc(16);
		let moov: Buffer | undefined;
		for (let at = 0, n = 0; at < length; n++) {
			if ((await file.read(head, 0, 16, at)).bytesRead < 8 || n > 64) return;
			const kind = head.toString("latin1", 4, 8), wide = head.readUInt32BE(0) === 1;
			const size = wide ? Number(head.readBigUInt64BE(8)) : head.readUInt32BE(0);
			if (size < (wide ? 16 : 8) || at + size > length || (n ? kind === "moof" : !/ftyp|moov|mdat|wide|free|skip/.test(kind))) return;
			if (kind === "moov") {
				if (moov || wide || size > 64 * 1024 * 1024) return;
				moov = Buffer.allocUnsafe(size - 8);
				if ((await file.read(moov, 0, moov.length, at + 8)).bytesRead < moov.length) return;
			}
			at += size;
		}
		if (!moov) return;
		const boxes = (box: Buffer, name: string) => {
			const found: Buffer[] = [];
			for (let at = 0; at + 8 <= box.length;) {
				const size = box.readUInt32BE(at);
				if (size < 8 || at + size > box.length) break;
				if (box.toString("latin1", at + 4, at + 8) === name) found.push(box.subarray(at + 8, at + size));
				at += size;
			}
			return found;
		};
		const box = (from: Buffer, path: string) => path.split(" ").reduce<Buffer | undefined>((b, name) => b && boxes(b, name)[0], from);
		// Times come before the time scale, 32 or 64 bits wide.
		const scale = (header: Buffer) => header.readUInt32BE(header[0] ? 20 : 12);
		const track = boxes(moov, "trak")[meta.streamIndex], table = track && box(track, "mdia minf stbl");
		if (!table || box(moov, "mvex") || box(track, "mdia hdlr")?.toString("latin1", 8, 12) !== "vide" ||
			meta.timeBase !== `1/${scale(box(track, "mdia mdhd")!)}` || boxes(table, "stps").length || boxes(table, "sbgp").length ||
			box(table, "stsd")!.readUInt32BE(4) !== 1) return;
		const sizes = box(table, "stsz")!, count = sizes.readUInt32BE(8), same = sizes.readUInt32BE(4);
		if (count > 2e7) return; // A day at 120 fps is half of that.
		const pts = new Float64Array(count), size = new Uint32Array(count), key = new Uint8Array(count);
		for (let i = 0; i < count; i++) if (!(size[i] = same || sizes.readUInt32BE(12 + i * 4))) return;
		const runs = (table: Buffer, each: (i: number, value: number) => void) => {
			let i = 0;
			for (let n = table.readUInt32BE(4), at = 8; n--; at += 8)
				for (let k = table.readUInt32BE(at), value = table.readInt32BE(at + 4); k-- && i < count;) each(i++, value);
			return i === count;
		};
		let time = 0, odd = false, shift = 0, stop = Infinity;
		if (!runs(box(table, "stts")!, (i, step) => { odd ||= step <= 0 && i < count - 1; pts[i] = time; time += step; }) || odd) return;
		const shifts = box(table, "ctts");
		if (shifts && !runs(shifts, (i, by) => { pts[i] += by; })) return;
		const syncs = box(table, "stss");
		if (!syncs) key.fill(1);
		else for (let i = 0, n = syncs.readUInt32BE(4); i < n; i++) key[syncs.readUInt32BE(8 + i * 4) - 1] = 1;
		const list = box(track, "edts elst");
		if (list) {
			// An optional wait before the video, then one edit that must hold every picture.
			const long = list[0] === 1, unit = scale(box(track, "mdia mdhd")!) / scale(box(moov, "mvhd")!), edits = list.readUInt32BE(4);
			const edit = (i: number) => {
				const at = 8 + i * (long ? 20 : 12);
				return { length: Math.round((long ? Number(list.readBigUInt64BE(at)) : list.readUInt32BE(at)) * unit),
					start: long ? Number(list.readBigInt64BE(at + 8)) : list.readInt32BE(at + 4) };
			};
			const wait = edits === 2 ? edit(0) : { length: 0, start: -1 }, { length, start } = edit(edits - 1);
			if (edits < 1 || edits > 2 || wait.start !== -1 || start < 0) return;
			// FFmpeg shifts the times when an edit starts between two pictures.
			if (!pts.includes(start)) return;
			[shift, stop] = [wait.length - start, start + length];
		}
		for (let i = 0; i < count; i++) {
			if (pts[i] >= stop) return;
			pts[i] += shift;
		}
		return { pts, size, key };
	} finally {
		await file.close();
	}
}

// Preserve rank order while suppressing nearby or overlapping leads.
export function pickDistinct<T>(ranked: T[], limit: number, overlaps: (a: T, b: T) => boolean, picked: T[] = []) {
	for (const item of ranked) {
		if (picked.length >= limit) break;
		if (!picked.some(other => overlaps(item, other))) picked.push(item);
	}
	return picked;
}

export async function analyzePacketStats(path: string, meta: VideoMeta,
	opts: Range & { limit?: number; minSpacing?: number } = {}, signal?: AbortSignal) {
	const { limit = 32, minSpacing = 15 } = opts;
	if (!Number.isInteger(limit) || limit < 1 || limit > 128 || !Number.isFinite(minSpacing) || minSpacing < 0)
		throw new VideoError("Invalid packet window count or spacing");
	const { timeline, peaks } = await packetScan(path, meta, opts, signal);
	// Only send unusual spikes, not routine movement or encoder cadence.
	const ranked = peaks.filter(p => p.size).sort((a,b) => b.size - a.size);
	const spikes = ranked.length < 10 ? [] : ranked.slice(0, 3)
		.filter(p => p.size > 3 * ranked[Math.floor(ranked.length / 10)].size).map(p => p.time);
	// Missing packets and the fractional last second are not bitrate troughs.
	const full = timeline.filter(s => s.packets && s.end - s.start >= 1 - 1e-9);
	type Bin = (typeof full)[number];
	const extremes = (size: (bin: Bin) => number, count = limit, picked?: Bin[]) => pickDistinct(full.sort((a,b) => size(a) - size(b) || a.start - b.start),
		count, (a,b) => Math.abs(a.start - b.start) < minSpacing, picked);
	const lowMotionWindows = extremes(s => s.bytes);
	// Periodic keyframes outrank a brief change in a still scene. Rank the last
	// two peaks without each second's largest packet.
	const highMotionWindows = extremes(s => s.largest - s.bytes, limit, extremes(s => -s.bytes, Math.max(1, limit - 2)));
	return { timeline, lowMotionWindows, highMotionWindows, spikes };
}

// Moments when part of the picture changes and then changes back: a pop-up, a warning
// light, a passer-by, a single odd shot. Packet sizes rarely show these. Compare small
// frames with those 1-8 s before and after, against how often each spot does that anyway.
export const maxChangeSpan = 3601; // An hour's recording is often a few pictures longer.
const grid = { width: 128, height: 72 }, cells = grid.width * grid.height * 3 / 2, blocks = cells / 128;
export async function briefChanges(path: string, meta: VideoMeta, opts: Range & { limit?: number }, signal?: AbortSignal) {
	const { start, end } = interval(meta, opts, signal), span = end - start;
	if (span > maxChangeSpan) throw new VideoError("Choose a picture change window up to one hour");
	// Spend the existing sample budget more densely on short clips (clicks, flashes).
	const rate = span <= 60 ? Math.min(30, Math.max(5, Math.ceil(meta.fps ?? 5))) : Math.min(5, 9000 / span);
	const total = Math.max(1, Math.ceil(span * rate - 1e-6));
	const { memory, input, output, learn, score } = compareFrames();
	const at = input();
	memory.grow(Math.max(0, Math.ceil((at + total * cells - memory.buffer.byteLength) / 65536)));
	const pictures = new Uint8Array(memory.buffer, at, total * cells);
	const { count, before } = await smallFrames(path, meta, start, rate, pictures, signal);
	let rested = performance.now();
	// Keep the host responsive: a long range takes about 0.2 s in steps of about 1 ms.
	async function rest() {
		if (performance.now() - rested < 10) return;
		await new Promise(resolve => setImmediate(resolve));
		throwIfAborted(signal);
		rested = performance.now();
	}
	for (const seconds of [1, 2, 4, 8]) {
		const lag = Math.max(1, Math.round(seconds * rate));
		if (count <= 2 * lag) break;
		for (let i = 0; i < blocks; i++) { learn(count, lag, i); await rest(); }
		for (let i = 0; i < count; i += 256) { score(count, lag, i, i + 256); await rest(); }
	}
	const scores = new Float32Array(memory.buffer, output(), count);
	const ranked = Array.from(scores, (score, i) => ({ time: start + i / rate, score })).filter(m => m.score > 1.2).sort((a,b) => b.score - a.score || a.time - b.time);
	// On a slow decode, report how far it got.
	const changes = pickDistinct(ranked, opts.limit ?? 10, (a,b) => Math.abs(a.time - b.time) < 3);
	// Name the picture that was compared, not the one on screen at that step's time.
	const clock = videoClock(meta), { pts } = changes.length ? await packets(path, meta, signal).catch(() => { throwIfAborted(signal); return { pts: [] as number[] }; }) : { pts: [] as number[] };
	const shown = changes.map(({ time }) => {
		const next = before(Math.round((time - start) * rate));
		let last = -Infinity;
		for (let i = 0; i < pts.length; i++) if (pts[i] < next && pts[i] > last) last = pts[i];
		return last > -Infinity ? Math.max(start, clock.seconds(last)) : time;
	});
	return { scannedTo: Math.min(end, start + count / rate), rate, changes, shown };
}

// Decode the range in parallel parts, each on the same clock as one long pass.
// Returns how many pictures were read without a gap before the time ran out, and the timestamp that ends each one's step.
async function smallFrames(path: string, meta: VideoMeta, start: number, rate: number, pictures: Uint8Array, signal?: AbortSignal) {
	const total = pictures.length / cells, span = total / rate, deadline = performance.now() + 20_000, clock = videoClock(meta);
	// As much CPU as a sparse read takes. Every decoder holds a dozen pictures, so 4K gets fewer of them.
	const pixels = meta.width * meta.height, workers = Math.max(2, Math.min(videoWorkers, Math.floor(5e7 / pixels)));
	// Begin each part just after a keyframe, or both sides of the cut would decode the same pictures.
	// A recording can have a single keyframe, and then there is just one part.
	const keys: { time: number; cost: number }[] = [];
	let cost = 0; // Seconds on one core: roughly 0.7 per billion pixels and 0.12 per megabyte.
	if (span > 20 || (meta.preroll && start)) {
		const { pts, size, key } = await packets(path, meta, signal).catch(() => { throwIfAborted(signal); return { pts: [], size: [], key: [] }; });
		const from = clock.boundary(start), to = clock.boundary(start + span);
		for (let i = 0; i < pts.length; i++) {
			if (key[i]) keys.push({ time: clock.seconds(pts[i]), cost });
			if (pts[i] >= from && pts[i] < to) cost += pixels * 0.7e-9 + size[i] * 0.12e-6;
		}
		keys.sort((a,b) => a.time - b.time);
	}
	// Enough parts to keep every worker busy, and none so long that a slow decode wastes much of it.
	const share = cost / Math.max(1, cost / 3, Math.min(2 * workers, cost * 4)), edges = [0];
	let spent = 0;
	for (const key of keys) {
		// FFmpeg aims up to 0.13 s early in formats that are indexed by decode time.
		const i = Math.ceil((key.time + 0.15 - start) * rate);
		if (key.cost - spent < share || cost - key.cost < share / 2 || i <= edges.at(-1)! || i >= total) continue;
		edges.push(i);
		spent = key.cost;
	}
	const parts = edges.length;
	edges.push(total);
	const threads = String(pixels > 9e6 ? 2 : Math.min(8, Math.floor(2 * videoWorkers / Math.min(parts, workers))));
	// When decoding everything would likely run out of time, drop pictures that no other refers to,
	// if several come between two samples. The slightly shifted samples can reorder close leads.
	const skip = cost > 120 && meta.fps && meta.fps >= 4 * rate ? ["-skip_frame", "noref"] : [];
	const accelerated = hardware(meta), failure = "Cannot compare video frames";
	let failed: unknown;
	const seeks: number[] = [];
	// FFmpeg rounds a seek to the stream's clock, and each step takes the last picture before its middle.
	function before(i: number) {
		const seek = seeks[edges.findLastIndex(edge => edge <= i)], origin = clock.boundary(0);
		return Math.ceil(origin + Math.round(seek * clock.ticks) + (start - seek + (i + 0.5) / rate) * clock.ticks - 1e-6);
	}
	const read = await videoPool(parts, workers, signal, async (part, stop) => {
		const first = edges[part], count = edges[part + 1] - first, from = start + first / rate;
		// Without an index, a seek can land after the keyframe: start early and drop the extra.
		const key = keys.findLast(k => k.time <= from)?.time ?? from - 30;
		const lead = meta.preroll ? Math.floor(Math.min(from, from - key + meta.preroll) * rate) / rate : 0;
		seeks[part] = from - lead;
		try {
			// Frames before the seek point show what is still on screen when the part starts.
			const decode = (extra: string[]) => decoding(meta, () => runVideoTool("ffmpeg", ["-nostdin", "-filter_threads", "1", ...videoInput, ...extra, "-threads", threads, ...skip, "-noaccurate_seek", "-ss", ffmpegTime(from - lead),
				"-i", path, "-map", `0:${meta.streamIndex}`, "-vf", `fps=${rate}:start_time=${lead},scale=${grid.width}:${grid.height}:flags=area,format=yuv420p`,
				"-frames:v", String(count), "-threads", "1", "-f", "rawvideo", "pipe:1"], stop,
				{ maxBuffer: (count + 1) * cells, timeout: Math.max(1, Math.ceil(deadline - performance.now())), partial: true, failure }), stop);
			// Strict only in hardware, which drops damaged frames that software can still show.
			const { stdout } = accelerated.length ? await decode(["-xerror", ...accelerated]).catch(error => {
				if (stop.aborted || error.message !== failure) throw error;
				return decode([]);
			}) : await decode([]);
			const got = Math.min(count, Math.floor(stdout.length / cells));
			pictures.set(stdout.subarray(0, got * cells), first * cells);
			return got;
		} catch (error) {
			if (stop.aborted) throw error;
			failed = error;
			return 0;
		}
	}, 30_000);
	const last = read.findLastIndex(n => n > 0);
	if (last < 0) { if (failed) throw failed; return { count: 0, before }; }
	const late = performance.now() > deadline - 10;
	for (let part = 0; part < last; part++) {
		const stop = edges[part] + read[part];
		if (stop === edges[part + 1]) continue;
		if (late || !stop) return { count: stop, before };
		// Damage: the last good picture stays on screen, as in one long pass.
		for (let i = stop; i < edges[part + 1]; i++) pictures.copyWithin(i * cells, (stop - 1) * cells, stop * cells);
	}
	return { count: edges[last] + read[last], before };
}

type Compare = { memory: WebAssembly.Memory; input(): number; output(): number;
	learn(count: number, lag: number, block: number): void; score(count: number, lag: number, from: number, to: number): void };
let compiled: WebAssembly.Module | undefined;
// 16 spots at a time, 20 times as fast as the same loops in JavaScript. The source is video-compare.c.
const compareFrames = () => new WebAssembly.Instance(compiled ??= new WebAssembly.Module(Buffer.from(
	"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", "base64"))).exports as unknown as Compare;

const atMs = (offset: number, ms: number) => (offset * 1000 + ms) / 1000;
type Onset = { time: number; score: number; flux: number };
// One millisecond bins. Prefix sums give O(1) window RMS at every possible
// onset, without keeping an FFT per hop. Complementary one-pole splits put
// transients into four broad bands (around 250 Hz, 1 kHz and 3 kHz).
function energies(pcm: Buffer) {
	const samples = new Int16Array(pcm.buffer, pcm.byteOffset, pcm.length >> 1); // FFmpeg and every supported host are little-endian.
	const ms = Math.floor(samples.length / perMs);
	const power = new Float64Array(ms + 1);
	const bands = Array.from({ length: 4 }, () => new Float64Array(ms + 1));
	let low = 0, mid = 0, high = 0, pos = 0;
	for (let i = 1; i <= ms; i++) {
		let p = 0, a = 0, b = 0, c = 0, d = 0;
		for (let j = 0; j < perMs; j++) {
			const x = samples[pos++] / 32768;
			low += 0.0935 * (x - low);
			mid += 0.3248 * (x - mid);
			high += 0.6921 * (x - high);
			p += x*x;
			a += low*low;
			b += (mid-low)**2;
			c += (high-mid)**2;
			d += (x-high)**2;
		}
		power[i] = power[i-1] + p / perMs;
		bands[0][i] = bands[0][i-1] + a / perMs;
		bands[1][i] = bands[1][i-1] + b / perMs;
		bands[2][i] = bands[2][i-1] + c / perMs;
		bands[3][i] = bands[3][i-1] + d / perMs;
	}
	return { power, bands, ms };
}

function rms(sum: Float64Array, a: number, b: number) {
	return Math.sqrt((sum[b] - sum[a]) / (b - a));
}

function onsets({ power, bands, ms }: ReturnType<typeof energies>, offset: number, dense: boolean) {
	// Match the locator's 5 ms attack minus 15 ms background. Refine each
	// local peak on the 1 ms clock, then check positive spectral flux and the
	// preceding 120 ms noise floor. A level step alone need not be an impulse.
	const rise = new Float64Array(ms);
	for (let i = 15; i + 5 <= ms; i++) rise[i] = rms(power, i, i+5) - rms(power, i-15, i);
	const peaks: Onset[] = [];
	for (let i = 15; i + 5 <= ms; i++) {
		if (rise[i] < 0.003 || rise[i-1] >= rise[i] || rise[i+1] > rise[i]) continue;
		// Reject weak echoes and modulation relative to the local program level.
		const floor = Math.max(rms(power, Math.max(0, i-120), i),
			rms(power, Math.max(0, i-500), Math.min(ms, i+500)));
		if (rise[i] < floor) continue;
		let flux = 0;
		for (const band of bands) flux += Math.max(0, rms(band, i, i+5) - rms(band, i-15, i));
		if (flux > 0.7 * floor) peaks.push({ time: atMs(offset, i), score: rise[i], flux });
	}
	// Non-maximum suppression in strength order, bounded by this chunk.
	const blocked = new Uint8Array(ms);
	const picked: Onset[] = [];
	for (const peak of peaks.sort((a,b) => b.score - a.score)) {
		const i = Math.round((peak.time - offset) * 1000);
		if (blocked[i]) continue;
		if (dense) blocked.fill(1, Math.max(0, i - 50), i + 51);
		else blocked.fill(1, Math.max(0, i - 200), i + 201);
		picked.push(peak);
	}
	return picked.sort((a,b) => a.time - b.time);
}

// Compare only with retained strikes, including those across a chunk boundary.
function rejectEchoes(events: Onset[]) {
	const kept: Onset[] = [];
	for (const peak of events) {
		let echo = false;
		for (let i = kept.length - 1; i >= 0; i--) {
			const prev = kept[i];
			if (Math.round((peak.time - prev.time) * 1000) > 200) break;
			if (peak.score < 0.35 * prev.score) { echo = true; break; }
		}
		if (!echo) kept.push(peak);
	}
	return kept;
}

export async function analyzeAudioEvents(path: string, meta: VideoMeta,
	opts: Range & { stream?: number; dense?: boolean; silenceDb?: number } = {}, signal?: AbortSignal) {
	if (signal?.aborted) throw cancelled();
	const { stream = 0, dense = false } = opts;
	const events: Onset[] = [], silence: Span[] = [];
	if (!meta.audioStreams) return { events, silence };
	const { start, end } = interval(meta, opts, signal);
	if (end - start > 7200 || !Number.isInteger(stream) || stream < 0 || stream >= meta.audioStreams)
		throw new VideoError("Choose a valid audio stream and window up to two hours");
	const threshold = 10 ** ((opts.silenceDb ?? -45) / 20), minSilence = 0.3, chunk = 120;
	let quiet: number | undefined;
	function finishSilence(until: number) {
		if (quiet !== undefined && until - quiet >= minSilence - 1e-9) silence.push({ start: quiet, end: until });
		quiet = undefined;
	}
	// Bound PCM and working memory independently of duration. Context on both
	// sides lets the same transient compete across a chunk boundary. Playback
	// gaps are silence for this locator, not evidence of recorded coverage.
	const chunks = await videoPool(Math.ceil((end - start) / chunk), videoWorkers, signal, async (i, stop) => {
		const base = start + i * chunk;
		const from = Math.min(500, Math.floor(base * 1000)), offset = base - from / 1000;
		const span = Math.min(chunk, end - base), duration = span + 0.5 + from / 1000;
		// Seeks in containers without an index can start mid-frame, which isn't an error.
		const { stdout } = await runVideoTool("ffmpeg", ["-nostdin", ...(meta.preroll ? [] : ["-xerror"]), "-filter_threads", "1", ...videoInput,
			"-ss", ffmpegTime(offset), "-t", ffmpegTime(duration), "-i", path, "-map", `0:a:${stream}`,
			"-af", `atrim=start=0:end=${duration.toFixed(6)},aresample=${hz}:async=1:first_pts=0`,
			"-ac", "1", "-ar", String(hz), "-threads", "1", "-f", "s16le", "pipe:1"], stop,
			{ maxBuffer: Math.ceil(duration * hz * 2) + 65536, failure: "Cannot analyze video audio" });
		const energy = energies(stdout);
		const to = Math.min(energy.ms, from + Math.round(span * 1000)), quiet: boolean[] = [];
		for (let i = from; i < to; i += 10) quiet.push(rms(energy.power, i, Math.min(to, i+10)) <= threshold);
		return { base, offset, from, to, quiet, full: to === from + Math.round(span * 1000),
			events: to <= from ? [] : onsets(energy, offset, dense).filter(e => e.time >= base && e.time < base + span) };
	}, 600_000);
	for (const [n, { base, offset, from, to, full, quiet: still, events: found }] of chunks.entries()) {
		if (to <= from) { finishSilence(base); continue; } // Delayed track.
		events.push(...found);
		for (const [i, silent] of still.entries()) {
			if (silent) quiet ??= atMs(offset, from + i * 10);
			else finishSilence(atMs(offset, from + i * 10));
		}
		if (!full || n === chunks.length - 1) finishSilence(atMs(offset, to));
	}
	return { events: dense ? rejectEchoes(events) : events, silence };
}
