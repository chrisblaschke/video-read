// Gemini through the Antigravity CLI's own login. Its only tool here is read_file, which plays video natively
// (time range, 0-24 fps, sound, transcript). Prints one JSON line per event, then {"answer","usage"}.
import { spawn } from "node:child_process";
import { once } from "node:events";
import { rmSync } from "node:fs";
import { createInterface } from "node:readline";

const [model, prompt] = process.argv.slice(2);
const dir = process.env.BENCH_GEMINI_DIR;
const child = spawn("agy", ["acp", ...(dir ? ["--gemini-dir", dir, "--app-data-dir", "antigravity-acp"] : []), "--include-default-customizations=false"],
	{ stdio: ["pipe", "pipe", "inherit"] });
const waiting = new Map(), print = o => console.log(JSON.stringify(o));
let session, finished = false, id = 0, answer = "", denied = false;
const send = m => child.stdin.write(JSON.stringify({ jsonrpc: "2.0", ...m }) + "\n");
const request = (method, params) => new Promise((resolve, reject) => { waiting.set(++id, { resolve, reject }); send({ id, method, params }); });
createInterface({ input: child.stdout }).on("line", line => {
	const m = JSON.parse(line);
	if (m.id != null && !m.method) {
		const w = waiting.get(m.id);
		waiting.delete(m.id);
		return m.error ? w?.reject(new Error(JSON.stringify(m.error))) : w?.resolve(m.result);
	}
	if (m.method === "session/request_permission") {
		const call = m.params.toolCall, allow = call?.kind === "read";
		const option = m.params.options.find(o => o.kind === (allow ? "allow_once" : "reject_once"));
		denied ||= !allow;
		print({ permission: call?.name ?? call?.title, allow });
		return send({ id: m.id, result: { outcome: option ? { outcome: "selected", optionId: option.optionId } : { outcome: "cancelled" } } });
	}
	const u = m.params?.update;
	if (u?.sessionUpdate === "agent_message_chunk") answer += u.content?.text ?? "";
	else if (u?.sessionUpdate === "tool_call") { answer = ""; print({ tool: u.name ?? u.title, args: u.args }); }
	else if (u?.sessionUpdate === "tool_call_update" && u.status !== "in_progress") print({ result: u.status, text: JSON.stringify(u.rawOutput ?? "").slice(0, 600) });
	else if (m.id != null) send({ id: m.id, error: { code: -32601, message: "Not supported" } });
});
child.on("close", (code, signal) => { if (!finished) { print({ error: `agy stopped early (${signal ?? code})` }); process.exit(1); } });
try {
	await request("initialize", { protocolVersion: 1, clientCapabilities: { fs: { readTextFile: false, writeTextFile: false }, terminal: false }, clientInfo: { name: "video-read-bench", version: "1" } });
	const { sessionId, configOptions } = await request("session/new", { cwd: process.cwd(), mcpServers: [] });
	session = sessionId;
	const set = async (category, value) => {
		const option = configOptions.find(o => o.category === category);
		if (!option.options.some(o => o.value === value)) throw new Error(`${value} is not offered by this login`);
		await request("session/set_config_option", { sessionId, configId: option.id, value });
	};
	await set("model", model);
	await set("thought_level", "high");
	const usage = {};
	for (let next = prompt, turn = 0; next && turn < 9; turn++) {
		denied = false;
		const done = await request("session/prompt", { sessionId, prompt: [{ type: "text", text: next }] });
		for (const [k, v] of Object.entries(done.usage ?? {})) usage[k] = (usage[k] ?? 0) + v;
		next = denied && !answer && "Only read_file is allowed here. Continue with it, then answer the question."; // agy ends the turn when a tool is denied
	}
	if (/^\s*⚠.*\(code \d+\)/.test(answer)) throw new Error(answer.trim()); // agy reports a failed request as the answer
	print({ answer, usage });
} catch (e) {
	print({ error: String(e.message ?? e) });
	process.exitCode = 1;
}
finished = true;
if (child.exitCode === null && child.signalCode === null) {
	child.kill();
	await once(child, "exit");
}
if (dir && /^[0-9a-f-]{36}$/.test(session)) // drop our own transcript and media from the shared profile
	for (const f of [`conversations/${session}.db`, `conversations/${session}.db-wal`, `conversations/${session}.db-shm`, `brain/${session}`, `annotations/${session}.pbtxt`])
		rmSync(`${dir}/antigravity-acp/${f}`, { force: true, recursive: true });
