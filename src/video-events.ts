// Packet size reflects the encoder as well as motion; these are leads, not labels.
import { throwIfAborted, VideoError } from "./errors.ts";
import { ffmpegTime } from "./media-audio.ts";
import { cancelled, hardware, runVideoTool, videoClock, videoInput, type VideoMeta } from "./video-frames.ts";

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
	// No decode. Scan in demux order, but bucket with presentation ticks (B
	// frames are out of order). Limit probe output even for pathological files.
	const { stdout } = await runVideoTool("ffprobe", [...videoInput, "-select_streams", String(meta.streamIndex),
		"-show_entries", "packet=pts,size,flags", "-of", "csv=p=0", "-i", path], signal,
		{ maxBuffer: 64 * 1024 * 1024, timeout: 30_000, failure: "Cannot inspect video packets" });
	const clock = videoClock(meta);
	const timeline = Array.from({ length: Math.ceil(end - start) }, (_, i) =>
		({ start: start + i, end: Math.min(end, start + i + 1), bytes: 0, packets: 0, largest: 0 }));
	const keys: number[] = [];
	const edges = [...timeline.map(s => clock.boundary(s.start)), clock.boundary(end)];
	for (const [, stamp, size, key] of stdout.toString().matchAll(/^(-?\d+),(\d+)(,K)?/gm)) {
		const pts = Number(stamp);
		if (pts < edges[0] || pts >= edges[timeline.length]) continue;
		// Estimate the bin, then settle boundary ties on integer ticks.
		let i = Math.max(0, Math.min(timeline.length - 1, Math.floor(clock.seconds(pts) - start)));
		if (pts < edges[i]) i--;
		else if (pts >= edges[i+1]) i++;
		const bin = timeline[i];
		bin.bytes += Number(size);
		bin.largest = Math.max(bin.largest, Number(size));
		if (key) keys.push(clock.seconds(pts));
		bin.packets++;
	}
	return { timeline, keys: keys.sort((a,b) => a - b) };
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
	const timeline = await packetBins(path, meta, opts, signal);
	// Missing packets and the fractional last second are not bitrate troughs.
	const full = timeline.filter(s => s.packets && s.end - s.start >= 1 - 1e-9);
	type Bin = (typeof full)[number];
	const extremes = (size: (bin: Bin) => number, count = limit, picked?: Bin[]) => pickDistinct(full.sort((a,b) => size(a) - size(b) || a.start - b.start),
		count, (a,b) => Math.abs(a.start - b.start) < minSpacing, picked);
	const lowMotionWindows = extremes(s => s.bytes);
	// Periodic keyframes outrank a brief change in a still scene. Rank the last
	// two peaks without each second's largest packet.
	const highMotionWindows = extremes(s => s.largest - s.bytes, limit, extremes(s => -s.bytes, Math.max(1, limit - 2)));
	return { timeline, lowMotionWindows, highMotionWindows };
}

// Moments when part of the picture changes and then changes back: a pop-up, a warning
// light, a passer-by, a single odd shot. Packet sizes rarely show these. Compare small
// frames with those 1-8 s before and after, against how often each spot does that anyway.
export const maxChangeSpan = 3600;
const grid = { width: 128, height: 72 };
export async function briefChanges(path: string, meta: VideoMeta, opts: Range & { limit?: number }, signal?: AbortSignal) {
	const { start, end } = interval(meta, opts, signal), span = end - start;
	if (span > maxChangeSpan) throw new VideoError("Choose a picture change window up to one hour");
	// Without an index, a seek can land between keyframes: start early and drop the extra.
	const lead = meta.preroll ? Math.min(start, 30) : 0;
	const rate = Math.min(5, 9000 / span), cells = grid.width * grid.height * 3 / 2;
	const failure = "Cannot compare video frames", decode = (extra: string[]) => runVideoTool("ffmpeg", ["-nostdin", ...videoInput, ...extra, ...(meta.width * meta.height > 9e6 ? [] : ["-threads", "8"]), "-ss", ffmpegTime(start - lead), "-t", ffmpegTime(span + lead),
		"-i", path, "-map", `0:${meta.streamIndex}`, "-vf", `fps=${rate}:start_time=0,scale=${grid.width}:${grid.height}:flags=area,format=yuv420p`,
		"-frames:v", String(Math.ceil((span + lead) * rate) + 1), "-f", "rawvideo", "pipe:1"], signal,
		{ maxBuffer: (Math.ceil((span + lead) * rate) + 2) * cells, timeout: 20_000, partial: true, failure });
	const accelerated = hardware(meta);
	// Strict only in hardware, which drops damaged frames that software can still show.
	const { stdout: decoded } = accelerated.length ? await decode(["-xerror", ...accelerated]).catch(error => {
		if (signal?.aborted || error.message !== failure) throw error;
		return decode([]);
	}) : await decode([]);
	const stdout = decoded.subarray(Math.round(lead * rate) * cells);
	const count = Math.floor(stdout.length / cells), scores = new Float32Array(count);
	let rested = performance.now();
	// Keep the host responsive: this is up to 125 million cells per pass.
	async function rest() {
		if (performance.now() - rested < 15) return;
		await new Promise(resolve => setImmediate(resolve));
		throwIfAborted(signal);
		rested = performance.now();
	}
	for (const seconds of [1, 2, 4, 8]) {
		const lag = Math.max(1, Math.round(seconds * rate)), first = lag, last = count - lag;
		if (last <= first) break;
		const row = new Uint8Array(cells), usual = new Float32Array(cells), counts = new Uint16Array(cells * 256);
		// The strongest change at each spot, when it began, and the strongest at any other time.
		// One steady change shows for at most the lag, so anything later is another one.
		const most = new Uint8Array(cells), began = new Int32Array(cells), other = new Uint8Array(cells);
		// How far the middle frame stands out from both neighbours, beyond their own difference.
		function compare(i: number) {
			const m = i * cells, b = m - lag * cells, e = m + lag * cells;
			for (let c = 0; c < cells; c++) {
				const before = stdout[b + c], now = stdout[m + c], after = stdout[e + c];
				const x = Math.min(Math.abs(now - before), Math.abs(now - after)) - Math.abs(before - after);
				row[c] = x > 0 ? x : 0;
			}
		}
		for (let i = first; i < last; i++) {
			compare(i);
			for (let c = 0; c < cells; c++) {
				const x = row[c];
				counts[c * 256 + x]++;
				if (x <= other[c]) continue;
				const later = i - began[c] > lag;
				if (x > most[c]) {
					if (later) other[c] = most[c];
					most[c] = x;
					began[c] = i;
				} else if (later) other[c] = x;
			}
			await rest();
		}
		const rare = Math.floor((last - first) * 0.003);
		for (let c = 0; c < cells; c++) {
			let x = 255;
			for (let above = counts[c * 256 + x]; x > 0 && above <= rare; above += counts[c * 256 + x]) x--;
			// A change that happens once, however long, does not set its own bar.
			usual[c] = 1 / (6 + Math.min(x, other[c]));
		}
		for (let i = first; i < last; i++) {
			compare(i);
			const top = [0, 0, 0, 0]; // Several cells must agree.
			for (let c = 0; c < cells; c++) {
				if (!row[c]) continue;
				const x = row[c] * usual[c];
				if (x <= top[0]) continue;
				let k = 0;
				for (; k < 3 && top[k + 1] < x; k++) top[k] = top[k + 1];
				top[k] = x;
			}
			scores[i] = Math.max(scores[i], (top[0] + top[1] + top[2] + top[3]) / 4);
			await rest();
		}
	}
	const ranked = Array.from(scores, (score, i) => ({ time: start + i / rate, score })).filter(m => m.score > 1.2).sort((a,b) => b.score - a.score || a.time - b.time);
	// On a slow decode, report how far it got.
	return { scannedTo: Math.min(end, start + count / rate), changes: pickDistinct(ranked, opts.limit ?? 10, (a,b) => Math.abs(a.time - b.time) < 3) };
}

const atMs = (offset: number, ms: number) => (offset * 1000 + ms) / 1000;
type Onset = { time: number; score: number; flux: number };
// One millisecond bins. Prefix sums give O(1) window RMS at every possible
// onset, without keeping an FFT per hop. Complementary one-pole splits put
// transients into four broad bands (around 250 Hz, 1 kHz and 3 kHz).
function energies(pcm: Buffer) {
	const ms = Math.floor(pcm.length / (2 * perMs));
	const power = new Float64Array(ms + 1);
	const bands = Array.from({ length: 4 }, () => new Float64Array(ms + 1));
	let low = 0, mid = 0, high = 0, pos = 0;
	for (let i = 1; i <= ms; i++) {
		let p = 0, a = 0, b = 0, c = 0, d = 0;
		for (let j = 0; j < perMs; j++, pos += 2) {
			const x = pcm.readInt16LE(pos) / 32768;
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
	opts: Range & { stream?: number; dense?: boolean } = {}, signal?: AbortSignal) {
	if (signal?.aborted) throw cancelled();
	const { stream = 0, dense = false } = opts;
	const events: Onset[] = [], silence: Span[] = [];
	if (!meta.audioStreams) return { events, silence };
	const { start, end } = interval(meta, opts, signal);
	if (end - start > 7200 || !Number.isInteger(stream) || stream < 0 || stream >= meta.audioStreams)
		throw new VideoError("Choose a valid audio stream and window up to two hours");
	const threshold = 10 ** (-45 / 20), minSilence = 0.3;
	let quiet: number | undefined;
	function finishSilence(until: number) {
		if (quiet !== undefined && until - quiet >= minSilence - 1e-9) silence.push({ start: quiet, end: until });
		quiet = undefined;
	}
	// Bound PCM and working memory independently of duration. Context on both
	// sides lets the same transient compete across a chunk boundary. Playback
	// gaps are silence for this locator, not evidence of recorded coverage.
	for (let elapsed = 0; elapsed < end - start; elapsed += 120) {
		const base = start + elapsed;
		const from = Math.min(500, Math.floor(base * 1000)), offset = base - from / 1000;
		const span = Math.min(120, end - base), duration = span + 0.5 + from / 1000;
		// Seeks in containers without an index can start mid-frame, which isn't an error.
		const { stdout } = await runVideoTool("ffmpeg", ["-nostdin", ...(meta.preroll ? [] : ["-xerror"]), "-filter_threads", "1", ...videoInput,
			"-ss", ffmpegTime(offset), "-t", ffmpegTime(duration), "-i", path, "-map", `0:a:${stream}`,
			"-af", `atrim=start=0:end=${duration.toFixed(6)},aresample=${hz}:async=1:first_pts=0`,
			"-ac", "1", "-ar", String(hz), "-threads", "1", "-f", "s16le", "pipe:1"], signal,
			{ maxBuffer: Math.ceil(duration * hz * 2) + 65536, failure: "Cannot analyze video audio" });
		const energy = energies(stdout);
		const to = Math.min(energy.ms, from + Math.round(span * 1000));
		if (to <= from) { finishSilence(base); continue; } // Delayed track.
		events.push(...onsets(energy, offset, dense).filter(e => e.time >= base && e.time < base + span));
		for (let i = from; i < to; i += 10) {
			if (rms(energy.power, i, Math.min(to, i+10)) <= threshold) quiet ??= atMs(offset, i);
			else finishSilence(atMs(offset, i));
		}
		if (to < from + Math.round(span * 1000) || elapsed + 120 >= end - start) finishSilence(atMs(offset, to));
	}
	return { events: dense ? rejectEchoes(events) : events, silence };
}
