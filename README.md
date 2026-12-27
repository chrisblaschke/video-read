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

**Only decoded video frames and audio supply evidence.** `video_read` never uses sidecar subtitles, embedded subtitle tracks, container tags, titles, chapters, filenames or external text to answer questions. Burned-in captions count as pixels. The standalone package strips source tags and chapters from outgoing Ogg audio. FFprobe supplies technical data such as dimensions, timing and packet sizes for navigation, not descriptions of the content.

Decoding, OCR and transcription run locally. **Pi sends selected media and text to the model provider.** Tool arguments may include paths, and search stores text indexes on disk. For local-only use, call the library. See [Security and data handling](SECURITY.md).

## Requirements and install

Use Node.js **22.6+**, `ffmpeg` and `ffprobe` **6+**. Use trusted local MP4/MOV, Matroska/WebM, AVI, MPEG-TS/PS, FLV, WMV/ASF, Ogg or GIF files. Search backends are optional.

| Platform | Media tools | Local search |
| --- | --- | --- |
| macOS | `brew install ffmpeg` | `xcode-select --install` for Apple Vision, and on macOS 26 for English speech. `brew install whisper-cpp` and supply local GGML models for other languages. |
| Linux | `sudo apt install ffmpeg tesseract-ocr` on recent Debian/Ubuntu | Tesseract for text, or RapidOCR on an NVIDIA GPU. Use `faster-whisper` for speech, with CUDA and cuDNN 9 for anything over 15 minutes, or `whisper-cli` with a local model. See [Linux GPU setup](#linux-gpu-setup). |
| Windows | Install an FFmpeg build with `ffprobe.exe` and put its `bin` directory on `PATH`. | Put `tesseract.exe` and `whisper-cli.exe` on `PATH` for search. Windows is not in the CI matrix. |

For the library example and tests, use a Node build with TypeScript support (CI uses upstream Node 24). Some distributions disable it even on recent Node versions. From a checkout, check that the library loads:

```sh
node --experimental-strip-types -e 'import("./src/video-read.ts").then(() => console.log("ready"))'
```

If this reports `ERR_NO_TYPESCRIPT`, switch to a TypeScript-enabled Node build. No `npm install` is required.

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

Ask Pi to use `video_read` on a local path. It works with any Pi model (Pi 0.87+), but what the model receives differs:

| Model | Picture | Sound |
| --- | --- | --- |
| `openai-codex/gpt-6.3-astra` on the ChatGPT subscription | Frames and storyboards | Native audio |
| Other models with image input | Frames and storyboards | A local transcript with segment times, sound onsets and silences, labelled as not heard |
| Text-only models | None. Use search and events. | The same text |

The transcript needs a local speech backend from the table above. Without one, the receipt says so and still gives onsets.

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

Authorize each path before reading. Recompute the identity before each call. Pass an `AbortSignal` as the fourth argument to cancel. `receipt` is text. Each block can carry base64 JPEG frames, a storyboard sheet, or Ogg audio with the actual time spans covered: lossless FLAC, or Opus when FLAC would not fit the size limit. Search hits and visual event leads can also include pictures; speech hits can include sound.

### Local search configuration

| Environment variable | Purpose |
| --- | --- |
| `FFMPEG`, `FFPROBE`, `WHISPER_CLI` | Executable paths, without arguments. Otherwise uses `PATH`. |
| `VIDEO_READ_WHISPER_MODEL` or `WHISPER_MODEL` | Local `ggml-*.bin` for `whisper-cli`. The first variable wins. |
| `VIDEO_READ_FASTER_WHISPER_PYTHON` | Interpreter with `faster-whisper` installed. Otherwise Linux checks `~/.venvs/*`, uv tool and pipx environments, the active environment, then `python3`. |
| `VIDEO_READ_FASTER_WHISPER_MODEL` | Local CTranslate2 model directory containing `model.bin`. |
| `VIDEO_READ_OCR_PYTHON` | Interpreter with `rapidocr` installed. A pin also allows it without a GPU, where dense screens are slow. |
| `VIDEO_READ_TESSERACT_LANG` | Languages for Tesseract, such as `eng+rus`. Each needs its language pack and adds time. |
| `HF_HUB_CACHE` or `HF_HOME` | Optional Hugging Face snapshot cache for Linux model discovery (`~/.cache/huggingface/hub` and `~/.cache/faster-whisper` by default). |

Without a pin, `whisper-cli` model discovery checks `~/.cache/whisper`, `~/.local/share/whisper.cpp/models` and `~/.local/share/whisper`. On macOS it also checks `/opt/homebrew/share/whisper-cpp` and `/usr/local/share/whisper-cpp`. Install models separately. The tool does not download them.

#### Linux GPU setup

```sh
uv venv --python 3.12 ~/.venvs/faster-whisper
uv pip install --python ~/.venvs/faster-whisper/bin/python faster-whisper nvidia-cublas-cu12 nvidia-cudnn-cu12
~/.venvs/faster-whisper/bin/python -c 'from faster_whisper import download_model; download_model("large-v3-turbo")'
uv venv --python 3.12 ~/.venvs/rapidocr
uv pip install --python ~/.venvs/rapidocr/bin/python rapidocr onnxruntime-gpu nvidia-cublas-cu12 nvidia-cudnn-cu12
```

RapidOCR reads English, accented Latin text, Chinese and Japanese. Use Tesseract language packs for Cyrillic, Greek, Korean, Arabic, Hindi or Thai.

## Architecture and modes

| Mode | What it returns | When to use it |
| --- | --- | --- |
| `both` | Frames and aligned audio, with missing spans marked | Inspect up to 120 seconds. Default with `start` and `end`. |
| `frames` | Timestamped JPEGs, optionally cropped in display pixels | Read small text or compare details over up to an hour. |
| `audio` | Mono 16 kHz audio from a zero-based `stream` | Check speech or sounds over up to 300 seconds. |
| `storyboard` | 48 moments by default on balanced 4×4 sheets | Survey a long video. Set `samples` from 4 to 128. |
| `search` | Ranked timestamps and snippets, with pictures of the best hits. Speech hits also carry their sound and the neighboring sentences. | Use `kind: "text"` for OCR or `kind: "speech"` for ASR. Supply `query`; `"*"` gives a speech outline. |
| `events` | The 32 strongest acoustic onsets in 1 ms bins, silence, brief picture changes and packet-size peaks or troughs. Pictures of brief changes and unusually large non-keyframes when available. | Locate impacts, pop-ups, warning lights, passers-by or likely motion changes. Use `eventKind: "audio"` to request sound timing on spans over 10 minutes. |

A call with only `file` reads all of a clip up to 120 seconds in `both` mode, or a storyboard of a longer one. The first read includes duration, dimensions, frame rate and audio track count. Use `windows` to batch up to eight intervals. A call takes up to 96 frames, of which 18 can have a `maxEdge` above 640 px. Without `fps` it picks up to 32 per window and 48 in all. Multiple windows share 240 seconds of audio. Each call has a 6 MiB limit. Before decoding, `video_read` reports per-window faults and batch limit violations together. If the frame count is too high, it suggests a uniform `fps` that fits the frame limits. Check the receipt for actual frame times and gaps. Samples do not establish continuous coverage.

- **Storyboards:** For spans over 15 minutes with at least 48 samples, hybrid selection keeps about 80% of the grid uniform and uses packet-size peaks and troughs for extra moments. Shorter spans and missing packet data use a uniform grid. Where decoding up to each moment would take seconds, as in long films and 4K, a tile can move to a keyframe up to 15% of a grid step away. The printed times are always the actual ones. Packet sizes are motion proxies, not proof of an event. Set `scene: true` on any span to look for brief visual clues at keyframe cuts. If no cuts fit or the scan fails, the usual sampling applies.
- **Events:** By default, the detector suppresses weaker peaks within 200 ms of a stronger one. For rapid impacts, set `dense: true` with audio events. This narrows suppression to 50 ms but still rejects possible echoes below 35% of a preceding peak within 200 ms. Millisecond bins do not guarantee millisecond accuracy.
- **Brief picture changes:** On spans up to an hour, events compare small frames 1 to 8 seconds apart and list up to 10 moments when part of the picture changed and then changed back, strongest first. On spans up to a minute the detector samples at up to 30 fps, otherwise at up to 5 fps. It also checks the packet index for unusually large non-keyframes, which can catch a flash between samples. Neither timestamp necessarily marks the onset. The picture scan stops after 20 seconds and says how far it got. Busy footage gives weaker leads, and something that recurs often isn't listed.
- **Color:** Untagged HD is read as BT.709. HDR10 and HLG are converted to SDR: ordinary colors stay as they are and only highlights are compressed. Dolby Vision profile 5 isn't handled.
- **Search queries:** For text or speech, separate alternatives with `|`, as in `"query": "red fox | blue jay"`. Each phrase scores separately and the results share one `limit`. Use `"*"` alone for a speech outline. `"foo | *"` searches only for `foo`, and `" | "` is invalid.
- **Search backends:** Apple Vision reads 12 frames at a time in one process on macOS 15 and later. Older versions warm up with one frame before splitting work across up to four processes. Linux uses RapidOCR when it is installed with a working GPU, otherwise Tesseract. If a phrase isn't in the first 64 frames, text search spends up to 8 seconds reading more, mostly keyframes, and stops at a clear match. Set `dense: true` to keep reading after a hit, for up to 20 seconds, when every occurrence matters. The receipt says how many frames were read. On macOS 26 and later, English speech uses Apple's recognizer when the system already has its en-US model (it is never downloaded) and no Whisper model is pinned. Everything else on macOS uses `whisper-cli`. Without a large-v3-turbo model to check the language, macOS assumes English. Linux discovers CUDA and cuDNN libraries in the Python environment, tries `faster-whisper` (with less GPU memory, then on the CPU for up to 15 minutes of audio), then falls back to `whisper-cli` if configured. Speech search re-transcribes a range if it cuts through a cached segment without word times. In speech results, `@12.3` marks where the match starts within its segment. If transcription fails, a warning marks any overlapping context returned with its original times. Verify hits against frames or audio. A miss does not prove absence.
- **Pi requests:** The model can make several reads in one response, for example one per file. They run together, up to three at a time, and share the request’s budget of 576 frames, 24 sheets and 24 MiB. The extension stores text receipts in tool history and attaches media to matching provider call IDs. Within a user request it replays byte-identical serialized outputs across retries and later tool calls so the prompt prefix remains eligible for cache hits. The 26 MiB retention limit evicts the oldest outputs first, but never one the model has yet to see. A read that would need that fails and asks for a retry. A new request, final turn, abort, model switch or session change clears the retained media.

## Verified benchmarks

### v4.3.0

A speed release. The model can make several reads in one response, and most reads take less time. Local tool time on Linux with a Core i9-14900KF and an RTX 5070 Ti, median of three runs:

| Read | v4.2 | v4.3 |
|---|---|---|
| 56 s clip, frames and sound | 0.29 s | 0.14 s |
| Storyboard of a short clip | 0.58 s | 0.26 s |
| Events, 10 minutes at 1440p | 2.7 s | 1.7 s |
| Events, one hour at 720p | 4.7 s | 1.0 s |
| Text search, phrase found | 4.5 s | 1.8 s |
| Text search, phrase absent | 9.5 s | 3.6 s |
| Speech search, 45 minutes | 6.6 s | 4.3 s |

On an M4 Max, 24 frames from 8 seconds of 4K HEVC went from 2.6 to 0.6 s. MPEG-TS and GIF reads didn't get faster. 4K reads use more memory than before, up to about 1.3 GB for the 4K HEVC clip we measured. A repeated text search takes about 0.08 s instead of a few milliseconds, because hits now come with pictures.

On our [36 generated clips](bench/README.md):

| Model | v4.2 | v4.3 | Time per question |
|---|---|---|---|
| GPT-6.3 Astra, one trial | 36/36 | 36/36 | 30 → 17 s median, on different days |
| Claude Opus 5.6, two trials, run together | 64/72 | 66/72 | 18.7 → 12.1 s mean |

These clips guided development, so read the scores as a regression check. The runs used builds from before the final review, which fixed 14 bugs.

### v4.2.0

Against v4.1 on two public benchmark samples, both versions running at the same time with GPT-6.3 Astra High:

| Sample | v4.1 | v4.2 | Cost per question | Time per question |
|---|---|---|---|---|
| LVBench, 36 questions | 32 | 33 | $0.104 → $0.111 | 30.4 → 28.8 s |
| Video-MME-v2, 48 questions | 44 | 45 | $0.082 → $0.077 | 28.8 → 26.1 s |

v4.2 got three questions right that v4.1 missed, and missed one that v4.1 got. Two more out of 84 is within chance, so read this as no loss in accuracy at the same cost, with fewer failed tool calls (8 down to 1). We ran it on the last test build. The release then changed how brief changes are ranked, fixed errors found in review and raised the frame allowance from 192 to 288. We checked the release itself on the clips below.

On our own [36 generated clips](bench/README.md), v4.2.0 answered 36. Astra with a plain FFmpeg shell also got 36, at twice the calls and more than twice the cost. OpenAI's own Video Understanding app got 28, or 32 with a higher call limit. The previous release answered 33. We fixed v4.2.0 after seeing those misses, so read that as a regression check, not a ranking.

### Earlier versions

The question-answering runs used GPT-6.3 Astra High. Costs are API-equivalent token estimates, not subscription charges.

### Same-input comparison: `owned-av-18`

On the same 18 short MP4s and prompts, standalone **v4.0.0 answered 18/18 correctly** versus **4/18** for 12 uniformly spaced frames plus a full Whisper transcript. The difference was **+77.8 percentage points** (95% paired bootstrap CI by clip: [+55.6, +94.4] pp). No answer repeated a planted subtitle or metadata decoy (0/9 in each setup).

The baseline solved all four speech questions but missed the brief flashes, small UI text and acoustic strikes. Each category used one synthetic template, with one run per clip and setup. These results don't estimate performance on real footage. Pi v3 also scored 18/18. Mean tool time fell from 1.77 s to **0.53 s** with v4.0.0, but these short clips cost **$0.0036 more per question** than v3.

### Dec 21, 2026: interleaved validation and controls

On `gpt-6.3-astra` (high), `0255d59` answered one more question correctly than the same-run `v3-r5` baseline. The 84 questions across 30 videos (`lv-val` + `mme2-val`) were development data, not a blind test. The 95% paired bootstrap intervals resample videos. The intervals for accuracy and wall time include zero.

| Measure | `v3-r5` | `0255d59` | Change | 95% CI for change |
| --- | ---: | ---: | ---: | ---: |
| Pooled accuracy | 75/84 (89.29%) | 76/84 (90.48%) | +1.19 pp | [−3.85, +6.41] pp |
| Video-MME-v2 official nonlinear group score | 83.85% | 85.42% | | |
| API-equivalent cost per question | $0.1046 | $0.0870 | −16.9% | [−$0.0246, −$0.0107] |
| Mean wall time per question | 28.67 s | 24.93 s | −3.73 s | [−10.09, +1.14] s |
| Tool errors | 18 | 7 | −61% | [−20, −4] errors |
| Aborts | 1 | 0 | | |

- **`dev`:** `0255d59` passed 55/56 checks for $0.895 API-equivalent. The only miss was a grader format mismatch: `"three days"` versus `"3"`.
- **AI-generated tennis rally:** `0255d59` located all 6 impacts (3 racket hits and 3 bounces) in 2 calls. Mean absolute error against the published markers was 2.67 ms (median 2 ms, maximum 5 ms). Tool time was 0.39 s, wall time 17.96 s and API-equivalent cost $0.0568. This development clip has no physical ground truth.

[LVBench](https://huggingface.co/datasets/zai-org/LVBench#license) and [Video-MME-v2](https://github.com/MME-Benchmarks/Video-MME-v2#-dataset) restrict use to noncommercial academic research. The results here cover samples, not the full benchmarks.

### Historical Pi evaluations

These runs compared v3 and v4 before standalone packaging on samples from [Video-MME-v2](https://github.com/MME-Benchmarks/Video-MME-v2) and [LVBench](https://lvbench.github.io/). They are not full benchmark scores. Unlike the standalone package, the Pi audio encoder could retain source titles and comments.

**Interleaved validation.** All 84 questions on 30 videos had already been used during v3 development. The retained v3 run hit the call limit once. An earlier LVBench run stopped on a v4 budget error and was restarted. The confidence interval for the accuracy change includes zero.

| Measure | v3 → v4 | Change | 95% CI for change |
| --- | ---: | ---: | ---: |
| Accuracy | 73/84 → **76/84 (90.5%)** | +3.6 pp | [−1.25, +8.75] pp |
| API-equivalent cost per question | $0.111 → $0.084 | **−23.9%** | [−$0.038, −$0.017] |
| Tool time per question | 6.21 → 4.74 s | **−23.7%** | [−3.04, −0.21] s |
| Video-MME-v2 group score | 77.60 → 85.42 | +7.8 points | |

**Sealed blind evaluations (Dec 20 and Dec 21, 2026).** Both v4 holdout runs were one-shot, aggregate-only passes (no per-case traces retained, so individual answers can't be regraded; paired 95% intervals resample groups or videos against the archived v3 reference and include zero for accuracy). The Dec 21 `v4.1` pass tested the updated tool contract (`M1–M6`) without tuning on blind items. Compared with Dec 20 `v4-final`, `v4.1` recovered 4 answers (**149/172** vs 145/172, including **16/16** with zero call-cap aborts on Frozen MME), cut tool errors from 21 to **9**, and shortened mean wall time from 24.13 to **23.14 s/q** (local tool time **5.16 s/q**), at 10.4% higher API-equivalent cost than `v4-final` (**$15.91** vs $14.41; still **−19.2%** vs v3's $19.69).

| Sample | v3 | Dec 20 `v4-final` | Dec 21 `v4.1` (`M1–M6`) | `v4.1` notes / 95% CI vs v3 |
| --- | ---: | ---: | ---: | --- |
| LVBench (`lv-blind`) | 54/60 (90.0%) | 51/60 (85.0%) | **53/60 (88.3%)** | −1.7 pp, 95% CI [−6.7, +3.3] pp; −25.1% cost vs v3 |
| Video-MME-v2 (`mme2-blind`) | 78/96 (81.3%) | 80/96 (83.3%) | **80/96 (83.3%)** | Group 67.97 → 72.05 (`v4-final`) → **71.61%** (`v4.1`, CI [−5.7, +12.2] pp) |
| Frozen MME (`blind-mme`) | 16/16 (100%) | 14/16 (87.5%) | **16/16 (100%)** | Four length-selected Video-MME-v2 groups; group 100 → 80 → **100%**, **0** aborts |
| **Pooled (172q)** | **148/172 (86.0%)** | **145/172 (84.3%)** | **149/172 (86.6%)** | **$15.91** (−19.2% vs v3 $19.69), wall **23.14 s** (tool **5.16 s**, model 15.50 s), **9** errors, **0** aborts |

Across the historical Dec 20 validation and blind runs, v3 and `v4-final` both totaled 221/256; on the Dec 21 `M1–M6` code, validation (76/84) and blind (149/172) totaled **225/256 (87.9%)** with zero aborts. Because protocols and dates differed across cohorts, pooled totals are descriptive summaries rather than proof of statistical superiority.

**AI-generated tennis rally.** Pi v4 identified 6/6 impacts (3 racket hits, 3 bounces) for $0.069. Mean absolute error (MAE) against OpenAI's published markers was **2.67 ms** (median absolute error 2 ms, maximum 5 ms). This synthetic clip also served in development. The markers are not physical ground truth.

### Tool footprint

At `0255d59`, standalone `video_read` parameters occupy **1,897 bytes / 471 `o200k_base` tokens**. The full Codex function (`strict: null`) occupies **3,069 bytes / 749 tokens**, 37.5% fewer tokens than v3's 1,199. The Pi v3 → v4 comparison combined `video_read` and `listen`: 2,057 → 1,120 tokens for the tool definitions and 6,697 → 3,001 bytes for parameter JSON.

### Local processing

- **FFmpeg:** On a dense 30 s storyboard grid (64 or 128 thumbnails), Linux v4.0.0 extracted identical RGB frames and timestamps **5.55–7.03×** faster than v3. Full storyboards were **3.15–3.98×** faster with a changed JPEG quality setting. A 3 s, 24-frame read was essentially unchanged. On macOS, RGB extraction for 48 thumbnails was **5.68×** faster.
- **Linux OCR:** Parallel Tesseract in v4.0.0 built a cold index of 12 synthetic slides **2.53×** faster end to end than v3.
- **macOS OCR:** Warm Vision OCR ran **2.0–2.16×** faster on two LVBench training clips with prototype `p4` and preloaded metadata, not the released package.
- **Linux CUDA speech:** On 160 concatenated TIMIT clips with 1 s of silence after each, switching `faster-whisper` from fixed 30 s windows with word timestamps to voice activity detection with segment timestamps cut word error rate from **9.76% to 2.65%**. Median distance from a matched reference word's midpoint to the returned segment midpoint fell from **7.29 to 0.66 s**. This measures segment localization, not word alignment.

## Testing and license

```sh
npm test
npm run typecheck
```

No `npm install` step. Tests generate synthetic media with FFmpeg. Most inference tests use stand-ins; platform-specific cases skip when their requirements are missing. Type checking uses `npx` to fetch pinned TypeScript and Node declarations into the npm cache.

[MIT](LICENSE) © 2026 Chris Blaschke
