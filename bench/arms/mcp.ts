// Bridge one stdio MCP server (BENCH_MCP) into Pi. Images go through Pi. Audio, which Pi drops, is added to the request as Opus.
import { execFileSync, spawn } from "node:child_process";
import { createInterface } from "node:readline";

export default async function (pi: any) {
	const { command, args, env } = JSON.parse(process.env.BENCH_MCP!);
	const server = spawn(command, args, { stdio: ["pipe", "pipe", "inherit"], env: { ...process.env, ...env } });
	const waiting = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>(), sound = new Map<string, string[]>();
	let id = 0;
	createInterface({ input: server.stdout }).on("line", line => {
		const m = JSON.parse(line), w = waiting.get(m.id);
		if (!w || m.method) return;
		waiting.delete(m.id);
		m.error ? w.reject(new Error(m.error.message)) : w.resolve(m.result);
	});
	const send = (m: object) => server.stdin.write(JSON.stringify({ jsonrpc: "2.0", ...m }) + "\n");
	const request = (method: string, params: object) => new Promise<any>((resolve, reject) => { waiting.set(++id, { resolve, reject }); send({ id, method, params }); });
	await request("initialize", { protocolVersion: "2025-06-18", capabilities: {}, clientInfo: { name: "video-read-bench", version: "1" } });
	send({ method: "notifications/initialized" });
	for (const tool of (await request("tools/list", {})).tools) pi.registerTool({
		name: tool.name, label: tool.name, description: tool.description, parameters: tool.inputSchema,
		async execute(callId: string, args: object) {
			const { content, isError } = await request("tools/call", { name: tool.name, arguments: args });
			const ogg = content.filter((c: any) => c.type === "audio").map((c: any) =>
				execFileSync("ffmpeg", ["-v", "error", "-i", "-", "-c:a", "libopus", "-b:a", "48k", "-f", "ogg", "-"], { input: Buffer.from(c.data, "base64") }).toString("base64"));
			if (ogg.length) sound.set(callId.split("|")[0], ogg);
			if (isError) throw new Error(content.map((c: any) => c.text).join("\n"));
			return { content: content.filter((c: any) => c.type === "text" || c.type === "image"), details: {} };
		},
	});
	pi.on("before_provider_request", ({ payload }: any) => ({ ...payload, input: payload.input.map((item: any) => {
		const ogg = item.type === "function_call_output" && sound.get(item.call_id);
		if (!ogg) return item;
		const output = typeof item.output === "string" ? [{ type: "input_text", text: item.output }] : item.output;
		return { ...item, output: [...output, ...ogg.map(a => ({ type: "input_audio", audio_url: `data:audio/ogg;base64,${a}` }))] };
	}) }));
	pi.on("session_shutdown", () => server.kill());
}
