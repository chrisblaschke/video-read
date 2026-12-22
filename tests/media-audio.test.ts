import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test, type TestContext } from "node:test";
import { compressAudio, decodeAudio, NoAudioError } from "../src/media-audio.ts";

function ffmpeg(args: string[], input?: Buffer) {
  return execFileSync("ffmpeg", ["-nostdin", "-v", "error", ...args], { input, timeout: 10000 });
}

function fixture(t: TestContext, name: string, ...args: string[]) {
  const dir = mkdtempSync(join(tmpdir(), "media-audio-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, name);
  ffmpeg([...args, path]);
  return path;
}

function pcm({ ogg }: { ogg: string }) {
  const data = Buffer.from(ogg, "base64");
  assert.equal(data.toString("ascii", 0, 4), "OggS");
  // Do not force sample rate or channels here: verify what was actually sent.
  return ffmpeg(["-i", "pipe:0", "-f", "s16le", "pipe:1"], data);
}

const read = (path: string, offset: number, seconds: number, stream = 0) => decodeAudio({ path, offset, seconds, stream });

test("outgoing Ogg FLAC strips container and audio tags and chapters", async t => {
  const dir = mkdtempSync(join(tmpdir(), "media-tags-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "tagged.mkv");
  const metadata = ";FFMETADATA1\ntitle=DECOYtitle\ncomment=DECOYcomment\n" +
    "[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=500\ntitle=DECOYchapter\n";
  ffmpeg(["-f", "lavfi", "-i", "sine=r=16000:d=1", "-f", "ffmetadata", "-i", "pipe:0",
    "-map_metadata", "1", "-map_chapters", "1", "-metadata:s:a", "title=DECOYtrack", "-c:a", "flac", path], Buffer.from(metadata));
  const probe = (file: string, input?: Buffer) => JSON.parse(execFileSync("ffprobe", ["-v", "error",
    "-show_entries", "stream=codec_name:stream_tags:format_tags:chapter=id:chapter_tags", "-of", "json", file], { input, encoding: "utf8" }));
  const source = probe(path);
  assert.deepEqual(Object.values(source.format.tags).filter(v => String(v).startsWith("DECOY")).sort(), ["DECOYcomment", "DECOYtitle"]);
  assert.equal(source.streams[0].tags.title, "DECOYtrack");
  assert.equal(source.chapters[0].tags.title, "DECOYchapter");
  const ogg = Buffer.from((await read(path, 0, 1)).ogg, "base64");
  const output = probe("pipe:0", ogg);
  assert.equal(output.streams[0].codec_name, "flac");
  assert.deepEqual(output.chapters, []);
  assert.ok(!ogg.includes("DECOY"));
});

test("sub-microsecond seeks decode at zero without passing exponents to FFmpeg", async t => {
  const path = fixture(t, "tiny.wav", "-f", "lavfi", "-i", "sine=sample_rate=16000:duration=1");
  const tiny = await read(path, 1e-7, 0.25);
  assert.equal(tiny.duration, 0.25);
  assert.deepEqual(pcm(tiny), pcm(await read(path, 0, 0.25)));
  await assert.rejects(read(path, 1e21, 0.25), /outside FFmpeg range/);
});

test("an internal PTS hole pads PCM without claiming it; real silent samples stay covered", async t => {
  // A 1/4 second tone, 1/4 second of recorded silence, 1/2 second missing, then another tone.
  const source = ffmpeg(["-f", "lavfi", "-i", "aevalsrc=if(lt(t\\,0.25)\\,sin(880*PI*t)/2\\,if(lt(t\\,1)\\,0\\,sin(1320*PI*t)/2)):s=16000:d=1.5", "-f", "s16le", "pipe:1"]);
  const dir = mkdtempSync(join(tmpdir(), "media-gap-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "gap.mkv");
  ffmpeg(["-f", "s16le", "-ar", "16000", "-ac", "1", "-i", "pipe:0", "-af",
    "asetnsamples=n=1600:p=0,asetpts='PTS+gte(N,8000)*0.5/TB'", "-c:a", "pcm_s16le", path],
    Buffer.concat([source.subarray(0, 16000), source.subarray(32000)]));
  const full = await read(path, 0.125, 2);
  assert.deepEqual(full.spans, [[0.125, 0.5], [1, 1.5]]);
  assert.equal(full.delay, 0);
  assert.equal(full.duration, 1.375);
  assert.deepEqual(pcm(full), source.subarray(4000));
  await assert.rejects(read(path, 0.5, 0.5), NoAudioError);
  const leading = await read(path, 0.75, 0.5);
  assert.deepEqual(leading.spans, [[1, 1.25]]);
  assert.equal(leading.delay, 0.25);
  assert.deepEqual(pcm(leading), source.subarray(32000, 40000));
  const trailing = await read(path, 0.25, 0.625);
  assert.deepEqual(trailing.spans, [[0.25, 0.5]]);
  assert.equal(trailing.duration, 0.25);
  assert.deepEqual(pcm(trailing), Buffer.alloc(8000));
});

test("Opus pre-skip and tail trimming preserve a delayed track, internal gap and fractional end", async t => {
  const path = fixture(t, "delayed.mkv", "-f", "lavfi", "-i", "color=s=16x16:r=5:d=2", "-f", "lavfi", "-i",
    "aevalsrc=if(eq(mod(n\\,8000)\\,1600)\\,0.9\\,0.04*random(0)):s=16000:d=1", "-af",
    "asetnsamples=n=1600:p=0,asetpts='PTS+(0.25+gte(N,8000)*0.5)/TB'", "-c:v", "ffv1", "-c:a", "pcm_s16le");
  const clip = await read(path, 0.125, 1.5000625);
  assert.equal(clip.delay, 0.125);
  assert.deepEqual(clip.spans, [[0.25, 0.75], [1.25, 1.6250625]]);
  for (const kbps of [48, 96] as const) {
    const ogg = await compressAudio(clip, kbps, new AbortController().signal);
    assert.ok(ogg);
    const decoded = pcm({ ogg }); // Default Opus decoder output is at 48 kHz.
    assert.equal(decoded.length, clip.duration * 48000 * 2);
    for (const time of [0.35, 1.35]) {
      const sample = Math.round((time - clip.spans[0][0]) * 48000);
      const values = Array.from({ length: 801 }, (_, i) => decoded.readInt16LE((sample + i - 400) * 2));
      const peak = Math.max(...values);
      assert.ok(peak > 10000);
      assert.ok(Math.abs(values.indexOf(peak) - 400) <= 3); // one input sample
    }
  }
});

test("a seek an hour in keeps two holes on the source clock before 48 kHz resampling", async t => {
  // Sparse fixture: one packet at zero, then five packets near the hour mark.
  const path = fixture(t, "sparse.mkv", "-f", "lavfi", "-i", "sine=r=48000:d=0.6", "-af",
    "asetnsamples=n=4800:p=0,asetpts='PTS+(gte(N,4800)*3599.9+gte(N,9600)*0.2+gte(N,19200)*0.05)/TB'",
    "-c:a", "pcm_s16le");
  const clip = await read(path, 3599.75, 1.25);
  assert.equal(clip.delay, 0.25);
  assert.equal(clip.duration, 0.75);
  assert.deepEqual(clip.spans, [[3600, 3600.1], [3600.3, 3600.5], [3600.55, 3600.75]]);
  const raw = pcm(clip);
  assert.equal(raw.length, 24000);
  // Exclude the transition samples of the low-pass filter at the two edges.
  assert.deepEqual(raw.subarray(4000, 8800), Buffer.alloc(4800));
  assert.deepEqual(raw.subarray(16200, 17400), Buffer.alloc(1200));
  assert.ok(raw.subarray(18000).some(byte => byte !== 0));
});

test("clean adjacent reads meet at the same sample and EOF never pads the end", async t => {
  const path = fixture(t, "tone.wav", "-f", "lavfi", "-i", "sine=r=16000:d=2");
  const source = ffmpeg(["-i", path, "-f", "s16le", "pipe:1"]);
  const left = await read(path, 0.125, 1);
  const right = await read(path, 1.125, 2);
  assert.deepEqual(left.spans, [[0.125, 1.125]]);
  assert.deepEqual(right.spans, [[1.125, 2]]);
  assert.equal(right.duration, 0.875);
  assert.deepEqual(Buffer.concat([pcm(left), pcm(right)]), source.subarray(4000));
  await assert.rejects(read(path, 2, 1), NoAudioError);
});

test("nonzero file origin, delayed 48 kHz track and a fractional tail use the same file clock", async t => {
  const path = fixture(t, "late.mov", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=2", "-itsoffset", "1",
    "-f", "lavfi", "-i", "aevalsrc=0.5+floor(t*4)/8:d=1:s=48000", "-c:v", "mpeg4", "-c:a", "pcm_s16le", "-output_ts_offset", "3");
  const late = await read(path, 0.5, 0.75005);
  assert.equal(late.delay, 0.5);
  assert.equal(late.duration, 0.25);
  assert.deepEqual(late.spans, [[1, 1.25]]);
  assert.deepEqual(pcm(late), Buffer.alloc(8000, Buffer.from([0, 64])));
  assert.equal(pcm(await read(path, 1, 0.001)).length, 32);
  await assert.rejects(read(path, 0, 1), NoAudioError);
  await assert.rejects(read(path, 0, 1, 1), NoAudioError);
});

test("AAC seek retains the short first frame and two-sample tail", async t => {
  const path = fixture(t, "tone.m4a", "-f", "lavfi", "-i", "sine=d=2:r=16000", "-c:a", "aac", "-output_ts_offset", "-0.036");
  const offset = 0.8591139316559, seconds = 0.064125;
  const source = ffmpeg(["-ss", String(offset), "-i", path, "-t", String(seconds), "-f", "s16le", "pipe:1"]);
  assert.equal(source.length, 1026 * 2);
  const clip = await read(path, offset, seconds);
  assert.deepEqual(clip.spans, [[offset, offset + seconds]]);
  assert.deepEqual(pcm(clip), source);
});

test("absence is distinct from invalid requests, decoder failures and aborts", async t => {
  const path = fixture(t, "silent.mov", "-f", "lavfi", "-i", "color=s=16x16:r=10:d=1", "-c:v", "mpeg4");
  await assert.rejects(read(path, 0, 1), NoAudioError);
  await assert.rejects(read(path + ".missing", 0, 1), e => e instanceof Error && !(e instanceof NoAudioError));
  await assert.rejects(read(path, 0, 601), /window/);
  await assert.rejects(read(path, 0, 1, 2 ** 32), /stream index/);
  const controller = new AbortController();
  const clip = { path, stream: 0, offset: 0, seconds: 1 };
  const pending = decodeAudio(clip, controller.signal);
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
  await assert.rejects(decodeAudio(clip, controller.signal), { name: "AbortError" });
});

test("Ogg Vorbis block switches at sharp sounds don't cut the audio or invent gaps", async t => {
  if (!/ libvorbis /.test(ffmpeg(["-hide_banner", "-encoders"]).toString())) return t.skip("this FFmpeg can't encode Vorbis");
  const dir = mkdtempSync(join(tmpdir(), "video-vorbis-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const clicks = join(dir, "clicks.ogg");
  execFileSync("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "aevalsrc='0.5*sin(2*PI*600*t)*exp(-40*mod(t,0.5))':d=20:s=44100", "-c:a", "libvorbis", clicks]);
  const { spans, ogg } = await decodeAudio({ path: clicks, stream: 0, offset: 0, seconds: 20 });
  assert.deepEqual(spans, [[0, 20]]);
  const pcm = (args: string[], input?: Buffer) => {
    const bytes = execFileSync("ffmpeg", ["-v", "error", ...args, "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"], { input });
    return new Int16Array(bytes.buffer, bytes.byteOffset, bytes.length >> 1);
  };
  const got = pcm(["-i", "pipe:0"], Buffer.from(ogg, "base64")), want = pcm(["-i", clicks, "-af", "asetpts=N/SR/TB"]);
  let worst = 0;
  for (let i = 0; i < 16000 * 19; i++) worst = Math.max(worst, Math.abs(got[i] - want[i]));
  assert.ok(worst < 300, `largest sample difference ${worst}`);
  // This window ends just after a slip, before its time comes back.
  await decodeAudio({ path: clicks, stream: 0, offset: 8.1945, seconds: 1.3 });
});
