// Not agentic: the whole clip goes in with the question. 192 evenly spaced frames (as many as video_read may send in one request),
// the original sound of every track (up to 10 minutes) and a timed transcript.
import { execFile } from "node:child_process";
import { readFile, readdir } from "node:fs/promises";
import { promisify } from "node:util";

const run = promisify(execFile);
const big = { maxBuffer: 1 << 28 };

async function media(file: string) {
	const probe = JSON.parse((await run("ffprobe", ["-v", "error", "-show_entries", "format=duration:stream=codec_type,duration", "-of", "json", file])).stdout);
	const seconds = Number(probe.format.duration ?? probe.streams[0].duration), out: object[] = [];
	const text = (s: string) => out.push({ type: "input_text", text: s });
	const count = Number(process.env.BENCH_FRAMES ?? 192), tmp = process.env.TMPDIR!;
	const { stderr } = await run("ffmpeg", ["-v", "info", "-i", file, "-an", "-vf",
		`setpts=PTS-STARTPTS,select='isnan(prev_selected_t)+gte(floor(t*${count / seconds}),floor(prev_selected_t*${count / seconds})+1)',scale=768:768:force_original_aspect_ratio=decrease:force_divisible_by=2,showinfo`,
		"-fps_mode", "passthrough", "-frames:v", String(count), "-q:v", "4", `${tmp}/f%04d.jpg`], big);
	const times = [...stderr.matchAll(/pts_time:\s*([\d.]+)/g)].map(m => m[1]);
	text(`The clip is ${seconds.toFixed(2)} s long.`);
	const files = (await readdir(tmp)).filter(f => /^f\d+\.jpg$/.test(f)).sort();
	for (const [i, f] of files.entries()) {
		text(`Frame at ${Number(times[i]).toFixed(2)} s`);
		out.push({ type: "input_image", image_url: `data:image/jpeg;base64,${(await readFile(`${tmp}/${f}`)).toString("base64")}`, detail: "auto" });
	}
	const tracks = probe.streams.filter((s: { codec_type: string }) => s.codec_type === "audio").length;
	for (let k = 0; k < tracks; k++) {
		if (seconds <= 600) {
			await run("ffmpeg", ["-v", "error", "-y", "-i", file, "-map", `0:a:${k}`, "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-c:a", "libopus", "-b:a", "48k", `${tmp}/a${k}.ogg`]);
			text(`Audio track ${k + 1}, from 0 s:`);
			out.push({ type: "input_audio", audio_url: `data:audio/ogg;base64,${(await readFile(`${tmp}/a${k}.ogg`)).toString("base64")}` });
		}
		text(`Transcript of audio track ${k + 1}:\n` + ((await run(process.env.BENCH_WHISPER!, [file, "--track", String(k)], big)).stdout || "(no speech)"));
	}
	return out;
}

export default function (pi: any) {
	let parts: object[] = [];
	pi.on("before_agent_start", async (_event: unknown, ctx: { cwd: string }) => {
		try {
			parts = await media(`${ctx.cwd}/${process.env.BENCH_CLIP}`);
		} catch (e) { // without this Pi would carry on and ask about a clip nobody attached
			console.error(e);
			process.exit(3);
		}
	});
	pi.on("before_provider_request", ({ payload }: any) => {
		const input = [...payload.input], at = input.findLastIndex((i: any) => i.role === "user");
		input[at] = { ...input[at], content: [...parts, ...[input[at].content].flat()] };
		return { ...payload, input };
	});
}
