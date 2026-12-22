import assert from "node:assert/strict";
import { test, type TestContext } from "node:test";
import { ChildProcess, execFileSync } from "node:child_process";
import { randomBytes } from "node:crypto";
import { tmpdir, homedir } from "node:os";
import { mkdtempSync, rmSync, appendFileSync, writeFileSync, symlinkSync, existsSync } from "node:fs";
import { delimiter, join } from "node:path";
import register from "../src/index.ts";
import { VideoError, videoReader } from "../src/video-read.ts";

function fixture(t: TestContext, silent = false) {
  const cwd = mkdtempSync(join(tmpdir(), "astra-video-"));
  t.after(() => rmSync(cwd, { recursive: true, force: true }));
  const file = join(cwd, "upload.bin");
  execFileSync("ffmpeg", ["-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=size=160x120:rate=10:duration=4",
    ...(silent ? [] : ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000:duration=3", "-af", "asetnsamples=n=1600,asetpts='PTS+gte(N,16000)/TB'", "-c:a", "pcm_s16le"]),
    "-c:v", "ffv1", "-f", "matroska", file]);
  const hooks: Record<string, Function> = {}, tools: Record<string, any> = {};
  const pi = { on: (name: string, fn: Function) => hooks[name] = fn, registerTool: (tool: any) => tools[tool.name] = tool };
  register(pi);
  const model = { provider: "openai-codex", id: "gpt-6.3-astra", api: "openai-codex-responses", baseUrl: "https://chatgpt.com/backend-api" };
  const ctx = { model, cwd };
  const run = (args: object, name = "video_read", id = "a") => tools[name].execute(id + "|fc123", args, undefined, undefined, ctx);
  const inject = (...ids: string[]) => {
    const payload = { model: model.id, input: ids.map(call_id => ({ type: "function_call_output", call_id, output: "receipt" })) };
    return hooks.before_provider_request({ payload }, ctx)?.input;
  };
  const media = () => inject("a")?.[0].output;
  const done = (stopReason = "toolUse") => hooks.message_end({ message: { role: "assistant", stopReason } });
  return { file, hooks, tools, ctx, run, media, done, inject };
}

test("video_read: aligned frames and native audio, retry and request retention", async t => {
  const { file, hooks, run, media, done } = fixture(t);
  const meta = await run({ file });
  assert.equal(JSON.parse(meta.content[0].text).width, 160);
  assert.equal(media(), undefined);
  const first = run({ file, start: 0, end: 4, fps: 2 });
  await assert.rejects(run({ file }), /one video_read/);
  const receipt = await first;
  assert.doesNotMatch(JSON.stringify(receipt), /base64/);
  assert.match(receipt.content[0].text, /"missing":\[\[1,2\]\]/);
  assert.deepEqual(receipt.details.astraMedia, { frames: 8, audio: 1 });
  const parts = media();
  assert.equal(parts.filter((p: any) => p.type === "input_image").length, 8);
  assert.ok(parts.some((p: any) => p.text === "Frame at 2.5 s"));
  const sound = parts.find((p: any) => p.type === "input_audio");
  const pcm = execFileSync("ffmpeg", ["-v", "error", "-i", "pipe:0", "-f", "s16le", "pipe:1"], {
    input: Buffer.from(sound.audio_url.split(",")[1], "base64"),
  });
  assert.equal(pcm.length, 4 * 32000);
  assert.ok(pcm.subarray(32000, 64000).every(b => !b));
  assert.ok(pcm.subarray(64000).some(b => b !== 0));
  done("error"); assert.deepEqual(media(), parts);
  done(); assert.deepEqual(media(), parts);
  await run({ file, start: 2.2, end: 2.6, fps: 10, crop: { x: 10, y: 20, width: 90, height: 80 } });
  assert.equal(media().filter((p: any) => p.type === "input_audio").length, 1);
  const zoom = media();
  done(); await assert.rejects(run({}), /local video file/);
  assert.deepEqual(media(), zoom);
  await run({ file, start: 0, end: 1, mode: "frames" });
  await hooks.model_select(); assert.equal(media(), undefined);
});

test("video budget spans assistant turns but expires with the request", async t => {
  const { file, hooks, run, media, done } = fixture(t, true);
  const args = { file, start: 0, end: 4, mode: "frames", fps: 8 };
  await assert.rejects(run({ ...args, maxEdge: 1280 }), /12 frames/);
  for (let i = 0; i < 9; i++) {
    const result = await run(args);
    assert.equal(result.details.astraMedia.frames, 32);
    media();
    done();
  }
  await assert.rejects(run({ ...args, end: 0.1 }), /budget reached/);
  await hooks.agent_settled();
  assert.equal((await run(args)).details.astraMedia.frames, 32);
});

test("automatic windows share the remaining request frames without changing explicit rates", async t => {
  const { file, run, media, done } = fixture(t, true);
  const args = { file, mode: "frames", start: 0, end: 4 };
  for (const fps of [8, 8, 8, 8, 8, 8, 8, 8, 7]) {
    await run({ ...args, fps });
    media(); done();
  }
  await assert.rejects(run({ ...args, fps: 2 }), /8 frames required, 4 left.*fps <= 1 /);
  const last = await run({ file, mode: "frames", windows: [{ start: 0, end: 1, fps: 2 }, { start: 1, end: 4 }] });
  assert.match(last.content[0].text, /Window A .*"framePTS":\[0,0.5\]/);
  assert.match(last.content[0].text, /Window B .*"framePTS":\[1,2.5\]/);
  assert.match(last.content[0].text, /budget left: 0 frames/);
});

test("settling during a read prevents late decoding from reviving pending media", async t => {
  const { file, hooks, run, media } = fixture(t);
  const read = run({ file, start: 0, end: 2 });
  await hooks.agent_settled();
  await assert.rejects(read, /cancelled/);
  assert.equal(media(), undefined);
  // A cancelled read must not cache the old identity in the next request.
  appendFileSync(file, "changed");
  const result = await run({ file, start: 0, end: 2 });
  assert.equal(result.details.astraMedia.audio, 1);
});

test("silent recording: no invented sound, no stale media or remote sources", async t => {
  const { file, run, media, done, hooks, ctx } = fixture(t, true);
  const args = { file, start: 0, end: 2 };
  const result = await run(args);
  assert.match(result.content[0].text, /no audio track/);
  assert.ok(!media().some((p: any) => p.type === "input_audio"));
  done("aborted"); assert.equal(media(), undefined);
  for (const opts of [{ mode: "audio" }, { kind: "speech", query: "hello" }, { mode: "audio", stream: 0 }]) {
    await assert.rejects(run({ ...args, ...opts }), (error: Error) => {
      assert.match(error.message, /No audio track.*duration: 4s.*video: 160x120.*0 audio streams.*frames or storyboard/);
      assert.ok(!error.message.includes(file));
      return true;
    });
  }
  assert.equal(media(), undefined);
  await assert.rejects(run({ ...args, fps: 25 }), /32 frames/);
  await assert.rejects(run({ ...args, crop: { x: 150, y: 0, width: 20, height: 20 } }), /crop/);
  await assert.rejects(run({ ...args, file: "https://example.invalid/video.mp4" }), /local/);
  await assert.rejects(run({ file, end: 1 }), /both start and end/);
  const blocked = await hooks.tool_call({ toolName: "video_read", input: { file: join(homedir(), ".ssh", "id_ed25519") } }, ctx);
  assert.equal(blocked.block, true);
  appendFileSync(file, "changed");
  await assert.rejects(run(args), /changed/);
});

test("the provider prefix survives later turns byte-for-byte but never crosses a request boundary", async t => {
  const { file, hooks, ctx, run, inject, done } = fixture(t);
  const first = await run({ file, start: 0, end: 1 });
  const receipt = first.content[0].text;
  const input = [{ type: "function_call_output", call_id: "a", output: [{ type: "input_text", text: receipt }] }];
  const out = hooks.before_provider_request({ payload: { model: ctx.model.id, input } }, ctx).input[0].output;
  const bytes = JSON.stringify(out);
  assert.equal(input[0].output.length, 1);
  assert.doesNotMatch(JSON.stringify(first), /base64|input_image|input_audio/);
  out[0].text = "downstream mutation";
  out.pop();
  done();
  await run({ file, windows: [{ start: 2, end: 3 }, { start: 3, end: 4 }], mode: "frames" }, "video_read", "b");
  const next = inject("a", "b", "other");
  assert.equal(JSON.stringify(next[0].output), bytes);
  assert.equal(next[1].output.filter((p: any) => p.type === "input_image").length, 4);
  assert.equal(next[2].output, "receipt");
  done("error"); assert.deepEqual(inject("a", "b", "other"), next);
  done(); assert.deepEqual(inject("a", "b", "other"), next);
  hooks.message_start({ message: { role: "user" } }); // Steering, not a new request.
  assert.deepEqual(inject("a", "b", "other"), next);
  hooks.before_agent_start();
  assert.equal(inject("a", "b"), undefined);
  for (const name of ["model_select", "session_start", "session_shutdown", "before_agent_start", "agent_settled"]) {
    const fresh = await run({ file, start: 0, end: 1 });
    assert.match(fresh.content[0].text, /"audioStreams":1/);
    assert.ok(inject("a"));
    done(name === "agent_settled" ? "error" : "toolUse");
    await hooks[name]();
    assert.equal(inject("a"), undefined, name);
  }
});

test("serialized prefix keeps 24 MiB plus envelopes, then evicts oldest outputs first", async t => {
  const { file, run, hooks, ctx, inject, done } = fixture(t, true);
  // Simulate large provider-side receipt additions independently of the video byte budget.
  const padding = "x".repeat(12 * 1024 * 1024);
  for (const id of ["old", "new", "latest"]) {
    await run({ file, start: 0, end: 0.1 }, "video_read", id);
    const input = [{ type: "function_call_output", call_id: id, output: padding }];
    const out = hooks.before_provider_request({ payload: { model: ctx.model.id, input } }, ctx);
    assert.equal(out.input[0].output[0].text.length, padding.length);
    done();
    if (id === "new") assert.equal(inject("old", "new")[0].output[0].text.length, padding.length);
  }
  const items = inject("old", "new", "latest");
  assert.equal(items[0].output, "receipt");
  for (const item of items.slice(1)) assert.ok(item.output.some((p: any) => p.type === "input_image"));
});

function decodeWidth(parts: any[]) {
  const image = parts.find(p => p.type === "input_image");
  return Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "stream=width", "-of", "csv=p=0", "pipe:0"],
    { input: Buffer.from(image.image_url.split(",")[1], "base64") }).toString());
}

// Observe real concurrent children, not elapsed time or an assumed scheduling order.
function observeDecoders(t: TestContext) {
  const proto = ChildProcess.prototype as any;
  const spawn = proto.spawn;
  let active = 0, peak = 0;
  t.mock.method(proto, "spawn", function(this: ChildProcess, options: any) {
    if (options.file === "ffmpeg") {
      peak = Math.max(peak, ++active);
      this.once("exit", () => active--);
    }
    return spawn.call(this, options);
  });
  return () => peak;
}

test("first read decodes in parallel at 384, repeat crops default to 640 and explicit 1600 works", async t => {
  const { ctx, run, media, done } = fixture(t);
  const file = join(ctx.cwd, "wide.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=red:s=1920x320:r=4:d=1",
    "-f", "lavfi", "-i", "sine=d=1", "-c:v", "ffv1", "-c:a", "pcm_s16le", file]);
  const peak = observeDecoders(t);
  const args = { file, start: 0, end: 1 };
  const first = (await run(args)).content[0].text;
  assert.equal(peak(), 2);
  assert.match(first, /"width":1920.*"height":320.*"fps":4.*"audioStreams":1/);
  assert.match(first, /"framePTS":\[0,0.5\].*"maxEdge":384/);
  assert.match(first, /budget left: 286 frames, 24 sheets/);
  assert.equal(decodeWidth(media()), 384);
  done();
  const again = (await run({ ...args, crop: { x: 0, y: 0, width: 800, height: 320 } })).content[0].text;
  assert.doesNotMatch(again, /audioStreams|duration/);
  assert.match(again, /budget left: 284 frames/);
  assert.equal(decodeWidth(media()), 640);
  done();
  await run({ ...args, maxEdge: 1600 });
  assert.equal(decodeWidth(media()), 1600);
  done();
  const full = await run({ ...args, maxEdge: 1920 });
  assert.equal(decodeWidth(media()), 1920);
  assert.doesNotMatch(full.content[0].text, /Clamped/);
  done();
  const clamped = await run({ file, maxEdge: 3840, fps: 61, windows: [{ start: 0, end: 0.2 }] });
  assert.equal(decodeWidth(media()), 1920);
  assert.match(clamped.content[0].text, /"maxEdge":1920,"edgeClampedFrom":3840,"fpsClampedFrom":61,"fps":60/);
});

test("batches keep input order, two independent audio clips, and exact gaps", async t => {
  const { file, run, media, done } = fixture(t);
  const peak = observeDecoders(t);
  const result = await run({ file, windows: [
    { start: 2.5, end: 3, fps: 2 }, { start: 0.5, end: 1.5, fps: 1 }, { start: 3, end: 4, mode: "frames", fps: 1 },
  ] });
  assert.equal(peak(), 5);
  assert.deepEqual(result.details.astraMedia, { frames: 3, audio: 2 });
  assert.match(result.content[0].text, /Window B \[0.5,1.5\):.*"present":\[\[0.5,1\]\],"missing":\[\[1,1.5\]\]/);
  assert.doesNotMatch(JSON.stringify(result), /base64/);
  const parts = media();
  assert.deepEqual(parts.flatMap((p: any) => p.type !== "input_text" ? [p.type] : /^Window /.test(p.text) ? [p.text] : []), [
    "Window A [2.5,3):", "input_image", "input_audio", "Window B [0.5,1.5):", "input_image", "input_audio", "Window C [3,4):", "input_image",
  ]);
  done();
});

test("windows inherit frame defaults, override them independently and skip them for audio", async t => {
  const { file, run, media } = fixture(t);
  const batch = await run({ file, mode: "frames", maxEdge: 96, fps: 4, windows: [
    { start: 0, end: 1 }, { start: 2, end: 3, mode: "both", maxEdge: 128, fps: 1 },
    { start: 3, end: 4, mode: "audio" },
  ] });
  assert.deepEqual(batch.details.astraMedia, { frames: 5, audio: 2 });
  assert.match(batch.content[0].text, /Window A .*"maxEdge":96,"audio":"not requested"/);
  assert.match(batch.content[0].text, /Window B .*"maxEdge":128,"audio":\{/);
  const images = media().filter((p: any) => p.type === "input_image");
  assert.equal(decodeWidth(images), 96);
  assert.equal(decodeWidth(images.slice(4)), 128);
});

test("visual windows inherit crop and allow an override; audio ignores all inherited frame options", async t => {
  const { file, run, media } = fixture(t);
  const crop = { x: 0, y: 10, width: 80, height: 60 };
  const other = { x: 40, y: 0, width: 112, height: 90 };
  const batch = await run({ file, crop, fps: 1, maxEdge: 128, windows: [
    { start: 0, end: 1 }, { start: 2, end: 3, mode: "frames" },
    { start: 2, end: 3, mode: "frames", crop: other }, { start: 3, end: 4, mode: "audio" },
  ] });
  assert.deepEqual(batch.details.astraMedia, { frames: 3, audio: 2 });
  const lines = batch.content[0].text.split("\n").filter((s: string) => s.startsWith("Window"));
  assert.ok(lines[0].includes(JSON.stringify(crop)) && lines[1].includes(JSON.stringify(crop)));
  assert.ok(lines[2].includes(JSON.stringify(other)));
  assert.doesNotMatch(lines[3], /crop|framePTS|maxEdge/);
  const images = media().filter((p: any) => p.type === "input_image");
  assert.deepEqual(images.map((p: any) => decodeWidth([p])), [80,80,112]);
});

test("batches accept 15 + 18 and 6 × 6 frames, and suggest a usable rate after per-window rounding", async t => {
  const { file, run, media, done } = fixture(t, true);
  const args = { file, mode: "frames", fps: 10 };
  const two = [{ start: 0, end: 1.5 }, { start: 2, end: 3.8 }];
  const six = Array.from({length: 6}, (_,i) => ({ start: i * .6, end: (i+1) * .6 }));
  for (const [windows, count] of [[two, 33], [six, 36]] as const) {
    const batch = await run({ ...args, windows });
    assert.equal(batch.details.astraMedia.frames, count);
    assert.equal(media().filter((p: any) => p.type === "input_image").length, count);
    done();
  }
  const windows = [{ start: 0, end: 1.85 }, { start: 1.9, end: 4 }];
  const error = await run({ ...args, windows }).catch((e: Error) => e);
  assert.match(error.message, /36 frames across windows/);
  const fps = Number(/uniform fps <= ([\d.]+)/.exec(error.message)?.[1]);
  assert.equal(fps, 9.047619); // 36 / 3.95 would round to 17 + 20, still one too many.
  assert.equal((await run({ ...args, windows, fps })).details.astraMedia.frames, 36);
});

test("high-resolution windows share 18 frames within 36 total and still cap each at 12", async t => {
  const { file, run, media, done } = fixture(t, true);
  const args = { file, mode: "frames", maxEdge: 960, fps: 10 };
  const pair = [{ start: 0, end: 1 }, { start: 1, end: 2 }];
  await assert.rejects(run({ ...args, windows: [pair[0], { start: 1, end: 2.3 }] }), /12 frames/);
  await assert.rejects(run({ ...args, windows: pair }), /18 frames across windows.*fps <= 9/);
  const windows = [...pair, { start: 2, end: 4, maxEdge: 640 }];
  assert.equal((await run({ ...args, windows, fps: 9 })).details.astraMedia.frames, 36);
  media(); done();
  const automatic = await run({ ...args, windows: Array(6).fill({ start: 0, end: 4 }), fps: undefined });
  assert.equal(automatic.details.astraMedia.frames, 18);
});

test("ceil frame counts at 640 and 641px: strict per-window and shared caps survive inheritance and clipping", async t => {
  const { file, run, done } = fixture(t, true);
  for (const [maxEdge, per, total] of [[640,32,36], [641,12,18]]) {
    const args = { file, mode: "frames", maxEdge, fps: 10 };
    const a = { start: 0, end: per / 10 };
    const b = { start: 4 - (total - per) / 10, end: 99 };
    await assert.rejects(run({ ...args, ...a, end: a.end + 0.001 }), new RegExp(`${per+1} frames.*max ${per} frames`));
    await assert.rejects(run({ ...args, windows: [a, { ...b, start: b.start - 0.001 }] }),
      new RegExp(`${total+1} frames required.*max ${total} frames across windows`));
    const ok = await run({ ...args, windows: [a,b] });
    assert.equal(ok.details.astraMedia.frames, total);
    assert.match(ok.content[0].text, /Window B .*"clippedAtEnd":true/);
    done();
  }
});

test("an automatic window requires only one slot and never reduces a neighboring explicit rate", async t => {
  const { file, run } = fixture(t, true);
  const a = { start: 0, end: 3.2, fps: 10 }, b = { start: 0, end: 0.3, fps: 10 }, auto = { start: 0, end: 4 };
  await assert.rejects(run({ file, windows: [a, b, auto, auto] }), /37 frames required.*36 frames across windows/);
  const result = await run({ file, windows: [a, b, auto] });
  assert.equal(result.details.astraMedia.frames, 36);
  assert.match(result.content[0].text, /Window C .*"framePTS":\[0\]/);
});

test("overlapping crops of the same interval retain distinct pixels and labels", async t => {
  const { file, run, media } = fixture(t);
  const windows = [0, 80].map(x => ({ start: 2, end: 3, crop: { x, y: 0, width: 80, height: 80 } }));
  const result = await run({ file, mode: "frames", fps: 1, windows });
  assert.deepEqual(result.details.astraMedia, { frames: 2, audio: 0 });
  const parts = media();
  assert.deepEqual(parts.filter((p: any) => p.text?.startsWith("Window ")).map((p: any) => p.text),
    ["Window A [2,3):", "Window B [2,3):"]);
  const images = parts.filter((p: any) => p.type === "input_image");
  assert.notEqual(images[0].image_url, images[1].image_url);
});

test("seven and eight distributed windows support sparse seeks beyond 60 seconds", async t => {
  const { ctx, tools, run, media, done } = fixture(t, true);
  assert.equal(tools.video_read.parameters.properties.windows.maxItems, 8);
  const file = join(ctx.cwd, "sweep.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=512", "-c:v", "ffv1", file]);
  for (const length of [7, 8]) {
    const windows = Array.from({ length }, (_, i) => ({ start: i * 64, end: (i + 1) * 64 }));
    const batch = await run({ file, mode: "frames", fps: 1/64, windows });
    assert.equal(batch.details.astraMedia.frames, length);
    assert.equal(media().filter((p: any) => p.type === "input_image").length, length);
    done();
  }
});

test("batched audio allows 160 seconds paired and 240 audio-only; single reads retain their limits", async t => {
  const { ctx, run, done, media } = fixture(t);
  const file = join(ctx.cwd, "audio.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=301", "-f", "lavfi", "-i", "sine=d=301:r=8000",
    "-c:v", "ffv1", "-c:a", "pcm_s16le", file]);
  await assert.rejects(run({ file, start: 0, end: 60.001 }), /0.001–60 seconds/);
  await assert.rejects(run({ file, mode: "audio", start: 0, end: 300.001 }), /0.001–300 seconds/);
  const mixed = [{ start: 0, end: 60 }, { start: 121, end: 500, mode: "audio" }, { start: 0, end: 300, mode: "frames" }];
  await assert.rejects(run({ file, windows: [mixed[0], { ...mixed[1], start: 120.999 }, mixed[2]] }),
    /240\.001 seconds of audio.*240 seconds across windows A,B/);
  const clipped = await run({ file, windows: mixed, fps: 1/60 });
  assert.deepEqual(clipped.details.astraMedia, { frames: 6, audio: 2 });
  assert.match(clipped.content[0].text, /Window B \[121,301\):.*"clippedAtEnd":true/);
  media(); done();
  const windows = Array.from({ length: 4 }, (_, i) => ({ start: i * 40, end: (i + 1) * 40 }));
  const paired = await run({ file, windows, fps: 0.1 });
  assert.deepEqual(paired.details.astraMedia, { frames: 16, audio: 4 });
  media(); done();
  const batch = await run({ file, mode: "audio", windows: [{ start: 0, end: 120 }, { start: 120, end: 240 }] });
  assert.deepEqual(batch.details.astraMedia, { frames: 0, audio: 2 });
  assert.equal(media().filter((p: any) => p.type === "input_audio").length, 2);
  done();
  const single = await run({ file, mode: "audio", start: 0, end: 300 });
  assert.deepEqual(single.details.astraMedia, { frames: 0, audio: 1 });
});

test("long visual spans require frames mode and stop at 3600s after clipping", async t => {
  const { ctx, run } = fixture(t, true);
  const file = join(ctx.cwd, "hour.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=3601", "-c:v", "ffv1", file]);
  const args = { file, start: 0, end: 3600.001, fps: 1/1800 };
  await assert.rejects(run(args), /both: choose 0.001–60 seconds/);
  await assert.rejects(run({ ...args, mode: "frames" }), /0.001–3600 seconds/);
  const result = await run({ ...args, start: 1, end: 4000, mode: "frames" });
  assert.match(result.content[0].text, /"window":\[1,3601\],"clippedAtEnd":true,"framePTS":\[1,1801\]/);
});

test("one preflight reports span, audio and both frame budgets with no decoding or media charge", async t => {
  const { ctx, run, media } = fixture(t);
  const file = join(ctx.cwd, "multi.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=301", "-f", "lavfi", "-i", "sine=d=301:r=8000",
    "-c:v", "ffv1", "-c:a", "pcm_s16le", file]);
  const peak = observeDecoders(t);
  const windows = [{ start: 0, end: 61 }, { start: 61, end: 122, maxEdge: 640 }, { start: 122, end: 241, mode: "audio" }];
  let retry = 0;
  await assert.rejects(run({ file, windows, maxEdge: 900, fps: 1 }), (e: Error) => {
    assert.ok(e instanceof VideoError);
    assert.match(e.message, /Window A \[0,61\):.*0.001–60 seconds.*61 frames.*12 frames/);
    assert.match(e.message, /Window B \[61,122\):.*0.001–60 seconds.*61 frames.*32 frames/);
    assert.match(e.message, /241 seconds of audio.*240 seconds/);
    assert.match(e.message, /61 frames required.*18 frames across windows/);
    assert.match(e.message, /122 frames required.*36 frames across windows/);
    retry = Number(/uniform fps <= ([\d.]+)/.exec(e.message)?.[1]);
    assert.equal(retry, 0.196721);
    return true;
  });
  assert.equal(peak(), 0);
  assert.equal(media(), undefined);
  const fixed = await run({ file, mode: "frames", windows: windows.slice(0,2), maxEdge: 900, fps: retry });
  assert.match(fixed.content[0].text, /"audioStreams":1/);
  assert.match(fixed.content[0].text, /budget left: 264 frames, 24 sheets/);
  assert.deepEqual(fixed.details.astraMedia, { frames: 24, audio: 0 });
});

test("single and batched errors include independent option faults alongside frame counts", async t => {
  const { file, run } = fixture(t);
  const peak = observeDecoders(t);
  const a = { start: 0, end: 4, fps: 10, crop: { x: 0, y: 0, width: 161, height: 20 } };
  await assert.rejects(run({ file, ...a }), /crop.*40 frames.*32 frames.*uniform fps <= 8/);
  await assert.rejects(run({ file, windows: [a, { start: 0, end: 1, fps: 61, maxEdge: 63 }] }),
    /Window A .*crop.*40 frames.*Window B .*maxEdge.*60 frames.*100 frames required/);
  assert.equal(peak(), 0);
});

test("bad batches are rejected before starting any decoders", async t => {
  const { file, run, ctx } = fixture(t);
  const long = join(ctx.cwd, "long.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=90", "-f", "lavfi", "-i", "sine=d=90:r=8000",
    "-c:v", "ffv1", "-c:a", "pcm_s16le", long]);
  const peak = observeDecoders(t);
  const a = { start: 0, end: 2 }, b = { start: 2, end: 4 };
  for (const field of ["start", "end"]) await assert.rejects(run({ file, windows: [a,b], [field]: 1 }), /instead/);
  await assert.rejects(run({ file, windows: [a,b], fps: 10 }), /36 frames across windows.*fps <= 9/);
  await assert.rejects(run({ file, windows: [a,b], maxEdge: 900, fps: 7 }), /12 frames/);
  await assert.rejects(run({ file, windows: [{ ...a, mode: "audio", fps: 1 }] }), /require video frames/);
  for (const windows of [[], Array(9).fill(a)]) await assert.rejects(run({ file, windows }), /1–8/);
  await assert.rejects(run({ file, windows: [{ ...a, fps: 9 }, { ...b, fps: 10 }] }), /36 frames/);
  await assert.rejects(run({ file, windows: [{ ...a, fps: 17 }] }), /32 frames/);
  await assert.rejects(run({ file: long, mode: "audio", windows: [{ start: 0, end: 80 }, { start: 5, end: 85 }, { start: 9, end: 90 }] }), /240 seconds/);
  await assert.rejects(run({ file, windows: [a,b], mode: "storyboard" }), /^VideoError: Mode storyboard doesn't take windows\.$|^Error: Mode storyboard doesn't take windows\.$/);
  assert.equal(peak(), 0);
});

test("a batch exceeding 6 MiB fails atomically even when either window alone fits", async t => {
  const { ctx, run, media } = fixture(t);
  const file = join(ctx.cwd, "noise.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "640x640", "-framerate", "5", "-i", "pipe:0",
    "-vf", "loop=9:1:0", "-c:v", "ffv1", file], { input: randomBytes(640 * 640 * 3) });
  const a = { start: 0, end: 1, fps: 5, maxEdge: 640 };
  await assert.rejects(run({ file, windows: [a, { ...a, start: 1, end: 2 }] }), /byte budget/);
  assert.equal(media(), undefined);
  const result = await run({ file, ...a });
  assert.match(result.content[0].text, /"audioStreams":0/);
  assert.match(result.content[0].text, /budget left: 283 frames/);
});

test("without libopus, oversize audio stages nothing and leaves budget for retry", async t => {
  const proto = ChildProcess.prototype as any;
  const spawn = proto.spawn;
  t.mock.method(proto, "spawn", function(this: ChildProcess, options: any) {
    options.args = options.args.map((arg: string) => arg === "libopus" ? "missing-encoder" : arg);
    return spawn.call(this, options);
  });
  const { ctx, run, media } = fixture(t);
  const file = join(ctx.cwd, "loud.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=160", "-f", "lavfi", "-i",
    "anoisesrc=r=16000:d=160:seed=17", "-c:v", "ffv1", "-c:a", "pcm_s16le", file]);
  await assert.rejects(run({ file, mode: "audio", start: 0, end: 160 }), /byte budget.*6 MiB.*Trim audio seconds.*frame count.*maxEdge/);
  assert.equal(media(), undefined);
  const retry = await run({ file, start: 0, end: 1 });
  assert.match(retry.content[0].text, /"duration":160/);
  assert.match(retry.content[0].text, /budget left: 287 frames, 24 sheets, 23\.9\d MiB/);
});

test("only overflow uses Opus, sized across all 240 s and 36 frames or one 300 s clip", async t => {
  const { ctx, run, media, done } = fixture(t);
  const file = join(ctx.cwd, "mixed.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "256x256", "-framerate", "1/5", "-i", "pipe:0",
    "-f", "lavfi", "-i", "anoisesrc=r=16000:d=300:seed=17", "-af", "apad=pad_dur=120", "-vf", "loop=83:1:0",
    "-c:v", "ffv1", "-c:a", "pcm_s16le", file],
    { input: randomBytes(256 * 256 * 3) });
  const read = (end: number) => run({ file, mode: "audio", start: 0, end });
  assert.doesNotMatch((await read(120)).content[0].text, /compressed/);
  const audio = () => media().filter((p: any) => p.type === "input_audio").map((p: any) => Buffer.from(p.audio_url.split(",")[1], "base64"));
  assert.ok(audio()[0].includes("fLaC"));
  done();
  const single = await read(300);
  assert.match(single.content[0].text, /"present":\[\[0,300\]\].*"missing":\[\]/);
  assert.match(single.content[0].text, /Audio compressed .*Opus 96 kb\/s/);
  assert.ok(audio()[0].includes("OpusHead"));
  assert.ok(JSON.stringify(media()).length < 6 * 1024 * 1024);
  done();
  // Sound that is never sent is neither compressed nor charged.
  const { receipt, blocks } = await videoReader()(file, "id", { file, mode: "audio", start: 0, end: 300 }, undefined, { rawAudio: false });
  assert.doesNotMatch(receipt, /compressed/);
  assert.match(receipt, /24\.00 MiB/);
  assert.deepEqual(blocks![0].audio!.spans, [[0, 300]]);
  const windows = Array.from({ length: 4 }, (_, i) => ({ start: i * 60, end: (i+1) * 60 }));
  const mixed = await run({ file, windows, fps: 0.15, maxEdge: 240 });
  assert.deepEqual(mixed.details.astraMedia, { frames: 36, audio: 4 });
  assert.match(mixed.content[0].text, /Audio compressed .*Opus 48 kb\/s.*A,B,C,D/);
  assert.ok(audio().every((ogg: Buffer) => ogg.includes("OpusHead")));
  assert.ok(JSON.stringify(media()).length < 6 * 1024 * 1024);
  done();
  // Two quiet windows already fit as FLAC. Don't inflate those or drop to 48 unnecessarily.
  windows.splice(2, 2, { start: 300, end: 360 }, { start: 360, end: 420 });
  const quiet = await run({ file, windows, fps: 0.15, maxEdge: 240 });
  assert.match(quiet.content[0].text, /Audio compressed .*Opus 96 kb\/s.*A,B\./);
  assert.deepEqual(audio().map((ogg: Buffer) => ogg.includes("OpusHead")), [true, true, false, false]);
});

test("long intervals default to packet analysis and share a single frame allowance when batched", async t => {
  const { ctx, run, media } = fixture(t);
  const file = join(ctx.cwd, "long.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=16x16:r=1:d=610", "-c:v", "ffv1", file]);
  assert.match((await run({ file, mode: "events", dense: true })).content[0].text, /dense: 50 ms.*\nNo audio track/);
  const packet = (await run({ file, mode: "events" })).content[0].text;
  assert.match(packet, /Packet-size/);
  assert.doesNotMatch(packet, /Acoustic|No audio track/);
  const shorter = (await run({ file, mode: "events", start: 600 })).content[0].text;
  assert.match(shorter, /No audio track/);
  const batch = await run({ file, mode: "frames", windows: [{ start: 0, end: 30 }, { start: 580, end: 610 }] });
  assert.equal(batch.details.astraMedia.frames, 36);
  const labels = media().filter((p: any) => p.type === "input_text" && p.text.startsWith("Frame at"));
  assert.equal(labels[18].text, "Frame at 580 s");
});

test("receipts and provider labels show fractional B-frame PTS rounded down to milliseconds", async t => {
  const { ctx, run, media } = fixture(t);
  const file = join(ctx.cwd, "fractional.mp4");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "testsrc2=s=64x32:r=30000/1001:d=1",
    "-c:v", "mpeg4", "-bf", "2", file]);
  const result = await run({ file, mode: "frames", start: 0, end: 0.13, fps: 30000 / 1001 });
  const times = [0, 0.033, 0.066, 0.1];
  assert.deepEqual(JSON.parse(result.content[0].text.split("\n")[1]).framePTS, times);
  assert.deepEqual(media().map((p: any) => p.text).filter((s?: string) => s?.startsWith("Frame at")),
    times.map(t => `Frame at ${t} s`));
});

test("storyboards round tile PTS down to tenths, retain sheets and leave the raw frame allowance intact", async t => {
  const { ctx, run, media, done } = fixture(t);
  const file = join(ctx.cwd, "cards.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=blue:s=80x48:r=8:d=16", "-c:v", "ffv1", file]);
  for (const samples of [3,129]) await assert.rejects(run({ file, mode: "storyboard", samples }), /4–128/);
  const first = await run({ file, mode: "storyboard", samples: 64 });
  assert.match(first.content[0].text, /"duration":16/);
  assert.match(first.content[0].text, /balanced, 64\/64 moments: #01=0s #02=0\.2s .*#64=15\.7s/);
  assert.match(first.content[0].text, /budget left: 288 frames, 20 sheets/);
  assert.deepEqual(first.details.astraMedia, { frames: 4, audio: 0 });
  assert.equal(decodeWidth(media()), 1024);
  done();
  assert.equal(media().filter((p: any) => p.type === "input_image").length, 4);
  const full = await run({ file, mode: "storyboard", samples: 128 });
  assert.match(full.content[0].text, /uniform balanced, 128\/128 moments: .*#128=15\.8s/);
  assert.doesNotMatch(full.content[0].text, /audioStreams/);
  assert.equal(decodeWidth(media()), 1024);
  done();
  await run({ file, mode: "storyboard", samples: 128 }); media(); done();
  await run({ file, mode: "storyboard", samples: 64 }); media(); done();
  await assert.rejects(run({ file, mode: "storyboard", samples: 4 }), /budget reached/);
  assert.match((await run({ file, start: 0, end: 1 })).content[0].text, /budget left: 286 frames, 0 sheets/);
});

test("storyboards default to 48 moments across spans and honor overrides", async t => {
  const { ctx, run, media, done } = fixture(t);
  const file = join(ctx.cwd, "long.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=s=64x32:r=1:d=2501", "-c:v", "ffv1", file]);
  for (const [start, samples, sampling] of [
    [1601, 48, "uniform"], [1600, 48, "hybrid"], [100, 48, "hybrid"],
  ] as const) {
    const board = await run({ file, mode: "storyboard", start });
    const receipt = board.content[0].text as string;
    assert.ok(receipt.includes(`${sampling} balanced, ${samples}/${samples} moments`), receipt);
    const pts = Array.from(receipt.matchAll(/#(\d+)=([\d.]+)s/g), m => Number(m[2]));
    assert.equal(pts.length, samples);
    assert.ok(pts.every((t,i) => t >= start && t < 2501 && (!i || t > pts[i-1])));
    assert.equal(board.details.astraMedia.frames, samples / 16);
    assert.equal(decodeWidth(media()), 1024);
    done();
  }
  assert.match((await run({ file, samples: 16 })).content[0].text, /uniform balanced, 16\/16 moments/);
});

test("mode inference rejects conflicting discovery options and respects explicit modes", async t => {
  const { file, run } = fixture(t);
  for (const args of [{ kind: "text", samples: 12 }, { samples: 64, eventKind: "packet" },
    { query: "*", mode: "events" }, { mode: "frames", samples: 4 },
    { mode: "storyboard", dense: true }, { mode: "events", scene: true },
    { mode: "frames", dense: false }, { mode: "audio", scene: false }])
    await assert.rejects(run({ file, ...args }), /doesn't take/);
  for (const args of [{ mode: "events", dense: "false" }, { mode: "storyboard", scene: 1 }])
    await assert.rejects(run({ file, ...args }), /booleans/);
  for (const args of [{ query: "*" }, { kind: "speech" }])
    await assert.rejects(run({ file, ...args }), /Search requires/);
});

test("videoReader routes dense to audio events and scene cuts to storyboard tiles", async t => {
  const { ctx } = fixture(t);
  const file = join(ctx.cwd, "clues.mkv");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i",
    "color=black:s=96x54:r=4:d=12,drawbox=c=white:t=fill:enable='eq(n,20)'",
    "-f", "lavfi", "-i", "aevalsrc='sin(4000*PI*t)*(between(t,0.5,0.51)+between(t,0.58,0.59))':s=16000:d=12",
    "-c:a", "pcm_s16le", "-c:v", "ffv1", "-g", "4", file]);
  const read = videoReader();
  const stock = await read(file, "id", { file, mode: "events", eventKind: "audio" });
  assert.doesNotMatch(stock.receipt, /dense/);
  assert.match(stock.receipt, /Acoustic onsets \(1\/1,/);
  const hits = await read(file, "id", { file, mode: "events", eventKind: "audio", dense: true });
  assert.match(hits.receipt, /dense: 50 ms spacing/);
  assert.match(hits.receipt, /Acoustic onsets \(2\/2, ms precision\) \[0.5,0.58\]/);
  const board = await read(file, "id", { file, mode: "storyboard", samples: 4, scene: true });
  assert.match(board.receipt, /scene balanced, 4\/4 moments: .*#03=5s/);
  assert.ok(board.blocks?.[0].sheet);
});

test("events give bounded packet and acoustic leads, not media or invented coverage", async t => {
  const { file, run, media } = fixture(t);
  const all = (await run({ file, mode: "events" })).content[0].text;
  assert.match(all, /"duration":4/);
  assert.match(all, /title-card troughs .*high motion peaks/);
  assert.match(all, /Acoustic onsets .*silence .*\[\[1,2\]\]/);
  assert.doesNotMatch(all, /timeline|envelope/);
  const packet = (await run({ file, eventKind: "packet", start: 1, end: 3 })).content[0].text;
  assert.match(packet, /Event leads \[1,3\)/);
  assert.doesNotMatch(packet, /Acoustic|audioStreams/);
  const audio = (await run({ file, mode: "events", eventKind: "audio" })).content[0].text;
  assert.doesNotMatch(audio, /Packet/);
  assert.equal(media(), undefined);
});

test("search returns ranked local OCR and ASR leads with verification guidance", async t => {
  const { file, ctx: { cwd }, run, media } = fixture(t);
  const old = { ...process.env };
  t.after(() => {
    for (const name of ["PATH", "HOME", "TMPDIR", "WHISPER_CLI", "VIDEO_READ_FASTER_WHISPER_MODEL", "VIDEO_READ_WHISPER_MODEL"]) {
      if (old[name] === undefined) delete process.env[name];
      else process.env[name] = old[name];
    }
  });
  for (const tool of ["ffprobe", "ffmpeg"]) {
    const path = old.PATH!.split(delimiter).map(dir => join(dir, tool)).find(existsSync)!;
    symlinkSync(path, join(cwd, tool));
  }
  Object.assign(process.env, { PATH: cwd, HOME: cwd, TMPDIR: cwd, WHISPER_CLI: "", VIDEO_READ_FASTER_WHISPER_MODEL: join(cwd,"absent"), VIDEO_READ_WHISPER_MODEL: join(cwd,"ggml-base.en.bin") });
  writeFileSync(join(cwd, "ggml-base.en.bin"), "test model");
  writeFileSync(join(cwd, "tesseract"), `#!${process.execPath}\nprocess.stdout.write(require("node:fs").readFileSync(0,"utf8").trim().split("\\n").map(() => "Chapter Two " + "x".repeat(300)).join("\\f"));`, { mode: 0o700 });
  writeFileSync(join(cwd, "whisper-cli"), `#!${process.execPath}\nrequire('node:fs').writeFileSync(process.argv.at(-1)+'.json', JSON.stringify({
    transcription: [{offsets: {from: 0, to: 500}, text: 'Hello Sarah ' + 'x'.repeat(300)}]}))`, { mode: 0o700 });
  const args = { file, mode: "search", kind: "speech", query: "Sarah", start: 2, end: 3, limit: 1 };
  for (const bad of [{ query: "" }, { query: " | " }, { query: " | * | " }, { query: "a".repeat(201) }, { kind: undefined }, { limit: 13 }]) await assert.rejects(run({ ...args, ...bad }), /Search requires/);
  const speech = (await run(args)).content[0].text;
  assert.match(speech, /"audioStreams":1/);
  assert.match(speech, /speech discovery leads.*Verify with native video_read/);
  if (process.platform === "linux") assert.match(speech, /English-only backend/);
  assert.match(speech, /1\. \[2,2.5\)s .*Sarah/);
  const outline = (await run({ file, kind: "speech", query: " * " })).content[0].text;
  assert.match(outline, /machine-generated ASR digest; verify exact wording\/tone with native audio\/frames/);
  assert.match(outline, /Hello Sarah/);
  // A full video_read search must populate the same cache a later range checks.
  assert.match((await run({ ...args, start: 1, end: 2 })).content[0].text, /No intelligible speech detected in this range; use storyboard or kind:"text"\./);
  const ocr = (await run({ ...args, kind: "text", query: "Chapter" })).content[0].text;
  assert.match(ocr, /text discovery leads.*Verify with native video_read/);
  assert.match(ocr, /1\. 2(?:\.\d+)?s .*Chapter Two/);
  assert.doesNotMatch(ocr, /audioStreams/);
  for (const [kind, query] of [["text", "Two | Chapter Two"], ["speech", "Sarah | Hello Sarah"]]) {
    const receipt = (await run({ ...args, kind, query })).content[0].text;
    const snippets = [...receipt.matchAll(/^\d+\. .*?s "(.*)"$/gm)];
    assert.equal(snippets.length, 1);
    assert.equal(Buffer.byteLength(snippets[0][1]), 240);
  }
  assert.equal(media(), undefined);
});

test("video_read only takes media requests", t => {
  const { tools } = fixture(t);
  const { properties, required } = tools.video_read.parameters;
  assert.deepEqual(required, ["file"]);
  for (const key of ["layout", "sampling"]) assert.ok(!(key in properties));
});
