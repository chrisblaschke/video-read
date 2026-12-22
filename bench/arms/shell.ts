// A sandboxed shell and an image viewer. BENCH_SANDBOX holds the bwrap arguments, so commands see the clip but not this repo or the network.
import { spawn } from "node:child_process";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const sandbox: string[] = JSON.parse(process.env.BENCH_SANDBOX!);

function run(command: string[], seconds: number, signal?: AbortSignal) {
	return new Promise<{ code: number | null; out: Buffer }>((resolve, reject) => {
		const p = spawn("bwrap", [...sandbox, ...command], { stdio: ["ignore", "pipe", "pipe"], signal, killSignal: "SIGKILL" });
		const chunks: Buffer[] = [];
		const timer = setTimeout(() => { chunks.push(Buffer.from(`\n[stopped after ${seconds} s]`)); p.kill("SIGKILL"); }, seconds * 1000);
		p.stdout.on("data", d => chunks.push(d));
		p.stderr.on("data", d => chunks.push(d));
		p.on("error", reject);
		p.on("close", code => { clearTimeout(timer); resolve({ code, out: Buffer.concat(chunks) }); });
	});
}

const object = (properties: object, required: string[]) => ({ type: "object", properties, required, additionalProperties: false });

export default function (pi: any) {
	pi.registerTool({
		name: "shell", label: "shell", description: "Run a bash command in the working directory. Returns stdout and stderr, last 50 KB.",
		parameters: object({ command: { type: "string" }, timeout: { type: "number", description: "Seconds, default 120, at most 400." } }, ["command"]),
		async execute(_id: string, args: { command: string; timeout?: number }, signal?: AbortSignal) {
			const { code, out } = await run(["bash", "-c", args.command], Math.min(args.timeout ?? 120, 400), signal);
			const text = out.subarray(-50_000).toString();
			return { content: [{ type: "text", text: `${out.length > 50_000 ? "[start cut]\n" : ""}${text}\n[exit ${code}]` }], details: {} };
		},
	});
	pi.registerTool({
		name: "view_image", label: "view_image", description: "Look at up to 20 image files (JPEG or PNG). Images over 2000 px are scaled down.",
		parameters: object({ paths: { type: "array", items: { type: "string" }, minItems: 1, maxItems: 20 } }, ["paths"]),
		async execute(_id: string, args: { paths: string[] }, signal?: AbortSignal) {
			const content: object[] = [];
			for (const path of args.paths.slice(0, 20)) {
				const { code, out } = await run(["ffmpeg", "-v", "error", "-i", path, "-vf", "scale='min(2000,iw)':'min(2000,ih)':force_original_aspect_ratio=decrease",
					"-frames:v", "1", "-c:v", "mjpeg", "-q:v", "2", "-pix_fmt", "yuvj444p", "-f", "image2pipe", "-"], 30, signal);
				content.push({ type: "text", text: code ? `${path}: ${out.toString().slice(0, 300)}` : path });
				if (!code) content.push({ type: "image", data: out.toString("base64"), mimeType: "image/jpeg" });
			}
			return { content, details: {} };
		},
	});
}
