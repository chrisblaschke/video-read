# Video questions with known answers

36 short tasks on clips we draw and voice ourselves, for comparing `video_read` with other ways of giving a model a video. Every answer is known because the generator put it there.

## Test a version

```bash
uv run bench/generate.py                    # once: 220 MB in bench/media, about 5 minutes on 24 cores
uv run bench/run.py video_read@HEAD         # any commit, branch or checkout path
uv run bench/run.py report                  # tables, and pairwise wins and losses
```

A commit is exported before it runs, so uncommitted edits don't leak in. Pass a checkout path to test those. `--only clip,clip` runs part of the set and `--trial 2` adds a repeat. Finished trials are skipped, so the same command resumes a stopped run.

You need Pi signed in to `openai-codex`, FFmpeg with libx264 and libx265, and uv. For transcripts set `BENCH_WHISPER_PYTHON` (a Python with faster-whisper) and `BENCH_WHISPER_MODEL` (a model directory). The runner passes both on to `video_read`.

## What the clips cover

| Clips | Task |
|---|---|
| `flash_*` | A clue on screen for 0.8 to 3 s in a 12 to 32 minute video, with no sound to give it away |
| `tiny_*` | 13 to 19 px text in 1080p and 1440p, at an unknown place and time |
| `color_*` | Pick the paint colour from five hex codes, in BT.709, HDR10 and HLG |
| `impact_*` | Count impacts as little as 130 ms apart and time one of them, past echoes, fading bounces and other sounds |
| `say_*` | Tie a spoken fact to what is on screen at that moment |
| `count_*` | Count repeated actions, with misses and half repetitions |
| `order_*` | Put events in order, some 60 ms or 1.4 s apart |
| `sync_*` | Measure a constant sound offset, once written only in the container's timestamps |
| `long_*` | Find the right one of many near-matches in 30 to 60 minutes |
| `absent_*`, `present_bike` | Say whether something happens. Twice it doesn't |
| `lang_*` | Spanish and French speech, Japanese signs |
| `box_*` | MPEG-TS starting at 10 hours, GIF, and a rotated phone MOV with variable frame rate and two audio tracks |

[`clips.py`](clips.py) draws and voices them. [`cases.json`](cases.json) holds the questions, answers, tolerances and planted times. All were committed before any system saw a clip, and none has changed since. `generate.py` stops if its content no longer matches. Another FFmpeg build changes the file bytes, which only prints a note.

Scoring is all or nothing per clip, with exact text and numbers. Times get the tolerance stated in the question. `python3 bench/grade.py` checks the grader itself.

## The systems

Every system gets the same file, question and instructions, 600 seconds and 40 tool calls. The clip is always called `clip`, so its name reveals nothing. All but Gemini run `gpt-6.3-astra` at high effort on a ChatGPT subscription.

| Arm | Setup |
|---|---|
| `video_read@REF` | Only this repository's tool |
| `uniform` | No tools. 192 evenly spaced frames at up to 768 px, the original sound when the clip is 10 minutes or shorter, and a full timed transcript |
| `shell` | A shell with FFmpeg, Tesseract, Python and Whisper large-v3-turbo on the GPU, plus an image viewer. No network, and no view of this repository |
| `claude-video` | The same shell with the [claude-video](https://github.com/bradautomates/claude-video) `/watch` skill, local engine, WhisperX large-v3-turbo |
| `crv` | [claude-real-video](https://github.com/HUANGCHIHHUNGLeo/claude-real-video)'s MCP tools, with its `turbo` transcripts. Its audio clips reach the model |
| `gemini` | Gemini 4 Neon at high effort, watching through the Antigravity CLI's own file reader, which plays video with sound at up to 24 fps |

The extra arms need settings, listed where they are used in [`run.py`](run.py).
