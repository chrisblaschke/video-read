# video_read

Inspect a local video with a Pi extension or a TypeScript library for multimodal agents. Get timestamped frames and audio, scan a long recording with contact sheets, or find a line of dialogue and check it against the original clip. No runtime npm dependencies.

```json
{ "file": "match.mp4", "mode": "storyboard" }
```

```json
{ "file": "match.mp4", "start": 42, "end": 45, "fps": 8 }
```

The first call samples the match. The second returns the picture and sound from `[42, 45)` seconds. The clock stays the same across calls.

## Pure-media guarantee

**Only decoded video frames and audio supply evidence.** `video_read` never uses sidecar subtitles, embedded subtitle tracks, container tags, titles, chapters, filenames or external text to answer questions. Burned-in captions count as pixels. FFprobe supplies technical data such as dimensions, timing and packet sizes for navigation, not descriptions of the content.

Decoding, OCR and transcription run locally. **Pi sends selected media and text to the model provider.** Tool arguments may include paths, and search stores text indexes on disk. For local-only use, call the library. See [Security and data handling](SECURITY.md).

## Requirements and install

Use Node.js **22.6+**, `ffmpeg` and `ffprobe` **6+**. Use trusted local MP4/MOV, Matroska/WebM or AVI files. Search backends are optional.

| Platform | Media tools | Local search |
| --- | --- | --- |
| macOS | `brew install ffmpeg` | `xcode-select --install` for Apple Vision. `brew install whisper-cpp` and supply a local GGML model for speech. |
| Linux | `sudo apt install ffmpeg tesseract-ocr` on recent Debian/Ubuntu | Tesseract for text. Use `faster-whisper` with CUDA and cuDNN 9 or `whisper-cli` with a local model for CPU inference. |
| Windows | Install an FFmpeg build with `ffprobe.exe` and put its `bin` directory on `PATH`. | Put `tesseract.exe` and `whisper-cli.exe` on `PATH` for search. Windows is not in the CI matrix. |

### Pi extension

```sh
pi install git:github.com/chrisblaschke/video-read
```

Or try a checkout for one session:

```sh
git clone https://github.com/chrisblaschke/video-read
cd video-read
pi -e ./src/index.ts
```

Select `openai-codex/gpt-6.3-astra` on the ChatGPT subscription. The extension targets that provider's native audio and image payload format and rejects other models. Ask Pi to use `video_read` on a local path. For another provider, use the library and adapt its blocks to your API.

### TypeScript library

From the checkout, save this as `example.ts` and run `node --experimental-strip-types example.ts`. Node 22.18+ can run it without the flag on the 22.x line. Use a checkout or a TypeScript-aware loader: Node's built-in type stripping does not load TypeScript under `node_modules`.

```ts
import { stat } from "node:fs/promises";
import { resolve } from "node:path";
import { videoReader } from "./src/index.ts";

const read = videoReader(); // One reader per user request.
const file = resolve("match.mp4");
const info = await stat(file);
const identity = [info.dev, info.ino, info.size, info.mtimeMs].join(":");
const { receipt, blocks } = await read(file, identity, { file, start: 42, end: 45, fps: 8 });
console.log(receipt);
console.log(blocks?.[0].frames.map(frame => frame.timestamp));
```

Authorize each path before reading. Recompute the identity before each call. Pass an `AbortSignal` as the fourth argument to cancel. `receipt` is text. Each block can carry base64 JPEG frames, a storyboard sheet, or Ogg FLAC audio with the actual time spans covered. Search and events return text only.

### Local search configuration

| Environment variable | Purpose |
| --- | --- |
| `FFMPEG`, `FFPROBE`, `WHISPER_CLI` | Executable paths, without arguments. Otherwise uses `PATH`. |
| `VIDEO_READ_WHISPER_MODEL` or `WHISPER_MODEL` | Local `ggml-*.bin` for `whisper-cli`. The first variable wins. |
| `VIDEO_READ_FASTER_WHISPER_PYTHON` | Linux Python interpreter with `faster-whisper` installed. |
| `VIDEO_READ_FASTER_WHISPER_MODEL` | Local CTranslate2 model directory containing `model.bin`. |
| `HF_HUB_CACHE` or `HF_HOME` | Optional Hugging Face snapshot cache for Linux model discovery (`~/.cache/huggingface/hub` and `~/.cache/faster-whisper` by default). |

Without a pin, `whisper-cli` model discovery checks `~/.cache/whisper`, `~/.local/share/whisper.cpp/models` and `~/.local/share/whisper`. On macOS it also checks `/opt/homebrew/share/whisper-cpp` and `/usr/local/share/whisper-cpp`. Install models separately. The tool does not download them.

## Architecture and modes

| Mode | What it returns | When to use it |
| --- | --- | --- |
| `both` | Frames and aligned audio, with missing spans marked | Inspect up to 60 seconds. Default with `start` and `end`. |
| `frames` | Timestamped JPEGs, optionally cropped in display pixels | Read small text or compare details over up to an hour. |
| `audio` | Mono 16 kHz audio from a zero-based `stream` | Check speech or sounds over up to 300 seconds. |
| `storyboard` | 48 moments by default on balanced 4×4 sheets | Survey a long video. Set `samples` from 4 to 128. |
| `search` | Ranked timestamps and snippets | Use `kind: "text"` for OCR or `kind: "speech"` for ASR. Supply `query`; `"*"` gives a speech outline. |
| `events` | Acoustic onsets with millisecond precision, silence and packet-size peaks or troughs | Locate impacts or likely motion changes. Use `eventKind: "audio"` to request sound timing on spans over 10 minutes. |

The first read includes duration, dimensions, frame rate and audio track count. Use `windows` to batch up to eight intervals. The batch shares 36 frames, 240 seconds of audio and 6 MiB. Check the receipt for actual frame times and gaps. Samples do not establish continuous coverage.

- **Storyboards:** For spans over 15 minutes with at least 48 samples, hybrid selection keeps about 80% of the grid uniform and uses packet-size peaks and troughs for extra moments. Shorter spans and missing packet data use a uniform grid. Packet sizes are motion proxies, not proof of an event.
- **Search:** Apple Vision warms up with one frame before splitting work across up to four shards. Linux uses Tesseract. macOS speech search uses `whisper-cli`. Linux discovers CUDA and cuDNN libraries in the Python environment, tries `faster-whisper`, then falls back to `whisper-cli` if configured. Verify hits against frames or audio. A miss does not prove absence.
- **Pi requests:** The extension runs sequentially. It stores text receipts in tool history and attaches media to matching provider call IDs. Within a user request it replays byte-identical serialized outputs across retries and later tool calls so the prompt prefix remains eligible for cache hits. The 26 MiB retention limit evicts oldest outputs first. A new request, final turn, abort, model switch or session change clears the retained media.

## Verified benchmarks

These are v4 evaluation results versus v3, not measurements from installing this package. Cost is API-equivalent, not a subscription bill. Deltas and confidence intervals (CIs) compare v4 with v3. The held-out accuracy interval includes zero.

### Held-out interleaved A/B

84 questions on 30 unseen videos, GPT-6.3 Astra High. Zero aborts.

| Measure | Result | Change | 95% CI for change |
| --- | ---: | ---: | ---: |
| Accuracy | **90.5% (76/84)** | +3.6 pp | [−1.25, +8.75] pp |
| API-equivalent cost per question | $0.111 → $0.084 | **−23.9%** | [−$0.038, −$0.017] |
| Tool time per question | 6.21 → 4.74 s | **−23.7%** | [−3.04, −0.21] s |
| Video-MME-v2 group score | 85.4 | +7.8 points | |

### One-shot sealed blind evaluation

172 questions. API-equivalent cost fell **26.8%**, from $19.69 to $14.41.

| Dataset | Accuracy | Comparison or caveat |
| --- | ---: | --- |
| Video-MME-v2 | 83.3% (80/96) | Group score 72.1, +4.1 points |
| LVBench | 85.0% (51/60) | −5.0 pp, CI [−11.7, +1.7] pp |
| Frozen MME | 87.5% (14/16) | Both misses hit the harness's eight-call cap. |

Across all 256 unseen questions (84 validation + 172 blind), v4 matched v3 exactly at **86.3% (221/256)** for about **25% lower cost**.

### Timing, footprint and local processing

- **Live tennis rallies:** 6/6 strikes classified, 2.7 ms MAD (median 2 ms, maximum 5 ms), $0.069. This small sample does not establish timing accuracy for other recordings.
- **Tool definition:** 2,057 → 1,120 `o200k_base` tokens (−45.6%). Schema JSON: 6,697 → 3,001 bytes (−55.2%). Video script lines of code: −9.8%. No patch-clamping heuristics. These figures refer to the evaluated schema, before standalone packaging.
- **macOS:** Warm Vision OCR ran 2.0–2.16× faster (4.23 → 1.96 s and 3.54 → 1.77 s).
- **Linux:** CUDA `faster-whisper` had 3.7× lower word error rate (9.76% → 2.65%) and 11× tighter median localization (7.29 → 0.66 s). Tesseract ran 1.75× faster.
- **FFmpeg:** Dense-span extraction ran 3.3–6.2× faster. Local performance depends on hardware and media.

## Testing and license

```sh
npm test
npm run typecheck
```

No `npm install` step. Tests generate synthetic media with FFmpeg. Most inference tests use stand-ins; platform-specific cases skip when their requirements are missing. Type checking uses `npx` to fetch pinned TypeScript and Node declarations into the npm cache.

[MIT](LICENSE) © 2026 Chris Blaschke
