// Local files only. The caller authorizes the path and owns replay/coverage state.
import { cancelled, throwIfAborted, VideoError } from "./errors.ts";
import { execFile } from "node:child_process";

// FFmpeg parses decimal seconds into signed 64-bit microseconds, not exponents.
export function ffmpegTime(seconds: number) {
	if (!Number.isFinite(seconds) || Math.abs(seconds) >= 2 ** 63 / 1e6) throw new VideoError("Timestamp outside FFmpeg range");
	return seconds.toFixed(6);
}

const rate = 16000;
// Matroska/WebM clocks can round frames to whole milliseconds. Use the same
// tolerance for coverage and FFmpeg so that rounding doesn't insert holes.
const jitter = 0.001, slip = 0.025;
const formats = "wav,mp3,mov,matroska,webm,ogg,flac,aac,aiff,caf,asf,avi,mpeg,mpegts,flv,amr,ac3";
type Clip = { path: string; stream: number; offset: number; seconds: number };
type Span = [number, number];

export class NoAudioError extends VideoError {
	name = "NoAudioError";
}

// Walk the page lacing tables rather than searching for OggS inside a packet.
function finalGranule(ogg: Buffer) {
	for (let p = 0; p + 27 <= ogg.length;) {
		if (ogg.toString("ascii", p, p + 4) !== "OggS") break;
		const header = p;
		const end = p + 27 + ogg[p + 26];
		p = end;
		for (let i = header + 27; i < end; i++) p += ogg[i];
		if (p === ogg.length && (ogg[header + 5] & 4)) return Number(ogg.readBigInt64LE(header + 6));
	}
	throw new VideoError("Incomplete Ogg audio output");
}

// Reuse the already aligned, tag-free mono FLAC; never seek or resample
// the source a second time. An optional slice is in exact 16 kHz samples.
export async function compressAudio(audio: { ogg: string; duration: number }, kbps: 48 | 96 | "flac", signal: AbortSignal, slice?: Span) {
	throwIfAborted(signal);
	const samples = slice ? slice[1] - slice[0] : Math.round(audio.duration * rate);
	const args = ["-nostdin", "-loglevel", "error", "-xerror", "-f", "ogg", "-i", "pipe:0",
		...(slice ? ["-af", `atrim=start_sample=${slice[0]}:end_sample=${slice[1]},asetpts=PTS-STARTPTS`] : []),
		...(kbps === "flac" ? ["-c:a", "flac", "-frame_size", "1024", "-compression_level", "3"] :
			["-c:a", "libopus", "-b:a", `${kbps}k`, "-vbr", "off"]), "-f", "ogg", "pipe:1"];
	const data = await new Promise<Buffer | undefined>((resolve, reject) => {
		const child = execFile(process.env.FFMPEG || "ffmpeg", args, { signal, timeout: 30_000, killSignal: "SIGKILL",
			encoding: "buffer", maxBuffer: audio.ogg.length }, (err, data) => {
			if (signal.aborted) return reject(cancelled());
			resolve(err ? undefined : data);
		});
		// An abort or unavailable encoder can close the pipe first. Let the exit callback settle it.
		child.stdin?.on("error", () => {}).end(audio.ogg, "base64");
	});
	if (!data) return;
	if (kbps === "flac") return finalGranule(data) === samples ? data.toString("base64") : undefined;
	// OpusHead is alone on page one. Its pre-skip and the EOS granule are
	// both in 48 kHz units, even for a 16 kHz encoder input.
	const head = 27 + data[26];
	if (data.length < head + 19 || data.toString("ascii", head, head + 8) !== "OpusHead" ||
		finalGranule(data) - data.readUInt16LE(head + 10) !== samples * 3)
		throw new VideoError("Cannot align compressed audio. Request a shorter interval.");
	return data.toString("base64");
}

// Measure decoded frames *before* resampling: filter delay would otherwise move
// samples across holes. Convert both endpoints to output sample indices;
// accumulating rounded frame lengths would drift on e.g. 44.1 kHz sources.
function coverage(stats: string, jitter: number): Span[] {
	const runs: Span[] = [];
	for (const [, pts, count, hz] of stats.matchAll(/^src (-?\d+) (\d+) 1\/(\d+)$/gm)) {
		const start = Math.round(Number(pts) * rate / Number(hz));
		const end = Math.round((Number(pts) + Number(count)) * rate / Number(hz));
		const prev = runs.at(-1);
		if (end <= start) continue;
		if (!prev || start > prev[1] + jitter * rate) runs.push([start, end]);
		else prev[1] = Math.max(prev[1], end);
	}
	return runs;
}

// Ogg Vorbis times slip by one block where block sizes change, usually at a sharp sound,
// and then slip straight back. Taken literally that cuts the sound and inserts silence.
function slips(stats: string) {
	let end: number | undefined, gap = 0;
	for (const [, pts, count, hz] of stats.matchAll(/^src (-?\d+) (\d+) 1\/(\d+)$/gm)) {
		const step = end === undefined ? 0 : Number(pts) - end;
		if (gap > jitter * Number(hz) && gap <= slip * Number(hz) && step === -gap) return true;
		gap = step;
		end = Number(pts) + Number(count);
	}
	return false;
}

type Command = (args: string[]) => { bin: string; args: string[]; timeout: number };
export async function decodeAudio({ path, stream, offset, seconds }: Clip, signal?: AbortSignal, command?: Command, tolerance = jitter):
	Promise<{ ogg: string; delay: number; duration: number; spans: Span[] }> {
	throwIfAborted(signal);
	if (!Number.isInteger(stream) || stream < 0 || stream > 0x7fffffff) throw new VideoError("Invalid audio stream index");
	if (!Number.isFinite(offset) || offset < 0 || !(seconds >= 0.001 && seconds <= 600)) throw new VideoError("Invalid audio window");
	const samples = Math.floor(seconds * rate);
	// Input seeking preserves file-relative delay. Trim before resampling so a
	// following sound cannot bleed into the window. Only compensate internal
	// discontinuities: setting first_pts=0 would invent a leading silence.
	// A one-millisecond clip is shorter than the default 32-tap resampler.
	const taps = Math.min(32, samples - 2);
	// FLAC seeks in the final block can return EOF, and WMA needs earlier
	// packets to decode the beginning of the requested window.
	const lead = /\.(?:flac|wm[av]|asf)$/i.test(path) ? Math.min(offset, 1) : 0;
	const shift = lead ? `asetpts=PTS-round(${ffmpegTime(lead)}/TB),` : "";
	const filter = `[0:a:${stream}]${shift}atrim=start=0:end=${samples / rate},asplit[clock][raw];` +
		`[raw]aresample=${rate}:filter_size=${taps}:async=1:min_comp=${tolerance}:min_hard_comp=${tolerance},` +
		`atrim=end_pts=${samples},asetpts=PTS-STARTPTS[a]`;
	const args = ["-nostdin", "-loglevel", "error", "-protocol_whitelist", "file", "-format_whitelist", formats,
		"-ss", ffmpegTime(offset - lead), "-t", ffmpegTime(seconds + lead), "-i", path, "-filter_complex", filter,
		"-map", "[clock]", "-stats_enc_pre", "pipe:2", "-stats_enc_pre_fmt", "src {pts} {samp} {tb}", "-c:a", "pcm_s16le", "-f", "null", "-",
		// A fractional seek can leave fewer than 16 samples in the first frame.
		"-map", "[a]", "-map_metadata", "-1", "-map_metadata:s:a", "-1", "-map_chapters", "-1", "-ac", "1", "-ar", String(rate), "-sample_fmt", "s16", "-c:a", "flac", "-frame_size", "1024",
		"-compression_level", "3", "-f", "ogg", "pipe:1"];
	const { data, stats } = await new Promise<{ data: Buffer; stats: string }>((resolve, reject) => {
		const run = command?.(args) ?? { bin: process.env.FFMPEG || "ffmpeg", args, timeout: 30_000 };
		execFile(run.bin, run.args, { signal, timeout: run.timeout, killSignal: "SIGKILL", encoding: "buffer",
			maxBuffer: Math.ceil(seconds * 36000) + 65536 }, (err, data, stderr) => {
			if (signal?.aborted) return reject(cancelled());
			const stats = stderr.toString();
			if (!err) return resolve({ data, stats });
			if (err.code === "ENOENT") return reject(new VideoError(command ? "Audio transport not found" : "Install ffmpeg to decode audio"));
			if (err.killed) return reject(new VideoError("Audio decode timed out. Request a shorter interval."));
			if (/matches no streams/.test(stats)) return reject(new NoAudioError(`Cannot decode audio stream ${stream}: no such track`));
			reject(new VideoError(`Cannot decode audio stream ${stream} (${err.code ?? err.signal ?? "unknown"})`));
		});
	});
	if (tolerance === jitter && slips(stats)) return decodeAudio({ path, stream, offset, seconds }, signal, command, slip);
	const runs = coverage(stats, tolerance);
	// With no frames FFmpeg writes only stream headers, without an EOS page.
	const count = runs.length ? finalGranule(data) : 0; // FLAC granules count decoded samples.
	if (!count) throw new NoAudioError(`No audio in this window on stream ${stream}`);
	const first = runs[0][0];
	const last = first + count;
	// Allow the same timestamp jitter plus one partial sample at the end.
	if (first < 0 || last > samples || Math.abs(last - runs.at(-1)![1]) > tolerance * rate + 1) {
		throw new VideoError("Cannot align decoded audio with the requested window");
	}
	runs.at(-1)![1] = last;
	const spans: Span[] = runs.map(([a, b]) => [offset + a / rate, offset + b / rate]);
	return { ogg: data.toString("base64"), delay: first / rate, duration: count / rate, spans };
}
