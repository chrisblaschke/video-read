import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import registerVideoRead, { videoSpec, type VideoArgs } from "../src/index.ts";

type Host = Parameters<typeof registerVideoRead>[0];
type Tool = Parameters<Host["registerTool"]>[0];
const model = {
	id: "gpt-6.3-astra", provider: "openai-codex", api: "openai-codex-responses", baseUrl: "https://chatgpt.com/backend-api",
};

function setup(t: TestContext) {
	const cwd = mkdtempSync(join(tmpdir(), "extension-test-"));
	t.after(() => rmSync(cwd, { recursive: true, force: true }));
	const ctx = { model, cwd };
	const tools: Tool[] = [];
	const hooks: Record<string, Function> = {};
	registerVideoRead({ registerTool: tool => tools.push(tool), on: (name: string, fn: Function) => { hooks[name] = fn; } });
	assert.equal(tools.length, 1);
	const [tool] = tools;
	const file = "source-sentinel ; $recording.mkv";
	const args: VideoArgs = { file, start: 0, end: 1 };
	function recording() {
		execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=2:duration=2",
			"-f", "lavfi", "-i", "sine=frequency=440:duration=2", "-metadata", "title=tag-sentinel",
			"-metadata:s:a", "title=track-sentinel", "-c:v", "ffv1", "-c:a", "pcm_s16le", join(cwd, file)]);
	}
	const read = (id: string, changes: Partial<VideoArgs> = {}, signal?: AbortSignal) =>
		tool.execute(id + "|provider", { ...args, ...changes }, signal, undefined, ctx);
	const request = (...ids: string[]) => {
		const input = ids.map(call_id => ({ type: "function_call_output", call_id, output: `receipt ${call_id}` }));
		return hooks.before_provider_request({ payload: { model: model.id, input } }, ctx)?.input;
	};
	const assistant = (stopReason: string) => hooks.message_end({ message: { role: "assistant", stopReason } });
	return { tool, hooks, read, request, assistant, recording, cwd, file, ctx };
}

test("registers one sequential, model-only video_read tool with the library schema", t => {
	const { tool } = setup(t);
	assert.equal(tool.name, "video_read");
	assert.equal(tool.executionMode, "sequential");
	assert.equal(tool.exposure, "model-only");
	assert.deepEqual(tool.parameters, videoSpec.parameters);
});

test("only the matching provider receives media; retries and later tool turns keep identical bytes", async t => {
	const { recording, read, assistant, request, hooks, ctx } = setup(t);
	recording();
	const receipt = await read("first");
	assert.doesNotMatch(JSON.stringify(receipt), /base64|sentinel/);
	hooks.turn_end({ outcome: "completed", message: { stopReason: "toolUse" }, toolResults: [receipt] });
	const payload = { model: model.id, input: [{ type: "function_call_output", call_id: "first", output: "receipt" }] };
	assert.equal(hooks.before_provider_request({ payload }, { ...ctx, model: { ...model, baseUrl: "https://example.invalid" } }), undefined);
	assert.equal(hooks.before_provider_request({ payload: { ...payload, model: "other" } }, ctx), undefined);
	const parts = request("first")[0].output;
	const bytes = JSON.stringify(parts);
	assert.match(bytes, /input_image/);
	assert.match(bytes, /input_audio/);
	for (const { image_url, audio_url } of parts) {
		const url = image_url ?? audio_url;
		if (url) assert.ok(!Buffer.from(url.split(",")[1], "base64").includes("sentinel"));
	}
	parts.pop();
	assistant("error");
	hooks.turn_end({ outcome: "error" });
	assert.equal(JSON.stringify(request("first")[0].output), bytes);
	assistant("toolUse");
	const second = await read("second", { start: 1, end: 2 });
	hooks.turn_end({ outcome: "completed", toolResults: [second] });
	const next = request("first", "second", "unrelated");
	assert.equal(JSON.stringify(next[0].output), bytes);
	assert.match(JSON.stringify(next[1].output), /Frame at 1\.5 s/);
	assert.equal(next[2].output, "receipt unrelated");
	assistant("stop");
	hooks.turn_end({ outcome: "completed", message: { stopReason: "stop" }, toolResults: [] });
	assert.equal(request("first", "second"), undefined);
});

test("request, session, model and abort boundaries discard pending and retained media", async t => {
	const { recording, read, assistant, request, hooks } = setup(t);
	recording();
	for (const name of ["turn_end", "session_start", "session_switch", "model_select", "session_shutdown", "agent_settled", "before_agent_start", "message_end"]) {
		await read("old");
		assert.ok(request("old"));
		assistant("toolUse");
		await read("pending");
		if (name === "message_end") assistant("aborted");
		else await hooks[name]();
		assert.equal(request("old", "pending"), undefined, name);
	}
});

test("invalid sources and failed probes reveal neither paths nor process arguments", async t => {
	const { cwd, file, read, request } = setup(t);
	const safe = (error: Error) => {
		assert.doesNotMatch(String(error), /sentinel|ffprobe|argv|command failed|protocol_whitelist|spawn/i);
		assert.ok(!String(error).includes(cwd));
		assert.ok(!("path" in error || "cmd" in error || "cause" in error));
		return true;
	};
	await assert.rejects(read("missing"), safe);
	writeFileSync(join(cwd, file), "not a recording");
	await assert.rejects(read("invalid"), safe);
	mkdirSync(join(cwd, ".ssh"));
	writeFileSync(join(cwd, ".ssh", "sentinel"), "fixture");
	symlinkSync(join(cwd, ".ssh", "sentinel"), join(cwd, "alias.mkv"));
	await assert.rejects(read("alias", { file: "alias.mkv" }), /Credential files/);
	await assert.rejects(read("bad-stream", { stream: 2 ** 32 }), /stream index/);
	assert.equal(request("invalid"), undefined);
});

test("caller aborts do not expose their reason, retain old media or revive cancelled reads", async t => {
	const { recording, read, assistant, request, file } = setup(t);
	recording();
	await read("old");
	assert.ok(request("old"));
	assistant("toolUse");
	const controller = new AbortController();
	const pending = read("new", {}, controller.signal);
	controller.abort(new Error(file));
	await Promise.all([
		assert.rejects(pending, { name: "AbortError", message: "Media read cancelled." }),
		assert.rejects(read("blocked"), /only one video_read/),
	]);
	await assert.rejects(read("pre", {}, controller.signal), { name: "AbortError", message: "Media read cancelled." });
	assert.equal(request("old", "new", "pre"), undefined);
	await read("fresh");
	assert.ok(request("fresh"));
});
