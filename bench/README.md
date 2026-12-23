# Video questions with known answers

36 short tasks on clips we draw and voice ourselves, for comparing `video_read` with other ways of giving a model a video. Every answer is known because the generator put it there.

## Test a version

```bash
uv run bench/generate.py                    # once: 220 MB in bench/media, about 5 minutes on 24 cores
uv run bench/run.py video_read@HEAD         # any commit, branch or checkout path
uv run bench/run.py report                  # tables, and pairwise wins and losses
uv run bench/run.py video_read@HEAD --model anthropic/claude-opus-5-6   # another model, with results kept apart
uv run bench/several.py && uv run bench/run.py video_read@HEAD --cases bench/several.json   # 4, 8 and 12 clips at once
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
| `openai` | OpenAI's Video Understanding app in Codex CLI 0.179.0, with the shell and every other tool off. It uploads the clip to OpenAI. This is not the `video_read` tool in OpenAI's API, which needs a paid key |
| `gemini` | Gemini 4 Neon at high effort, watching through the Antigravity CLI's own file reader, which plays video with sound at up to 24 fps |

The extra arms need settings, listed where they are used in [`run.py`](run.py).

The versions were claude-video `03ceb42` and claude-real-video `531ec42`. claude-video's own Linux setup failed on mismatched torch packages, so we installed the matching torchvision by hand.

## Results, 21 December 2026

One trial per clip and system. `report` prints your own runs beside these, which are in [`baseline.jsonl`](baseline.jsonl).

| System | Correct | Median time | Tool calls | Cost per question* |
|---|---|---|---|---|
| `video_read@v4.3.0`§ | 36/36 | 17 s | 3.5 | $0.07 |
| `video_read@v4.2.0`† | 36/36 | 30 s | 4.3 | $0.08 |
| `shell` | 36/36 | 30 s | 7.8 | $0.18 |
| `claude-video` | 36/36 | 49 s | 8.1 | $0.16 |
| `video_read@db47bdc` | 33/36 | 20 s | 4.5 | $0.09 |
| `crv` | 31/36 | 51 s | 13.3 | $0.11 |
| `openai`‡ | 28/36 | 45 s | 17.6 | $0.12 |
| `uniform` | 26/36 | 28 s | 0 | $0.67 |
| `gemini` | 26/36 | 60 s | 9.2 | not reported |

\* At API list prices. The runs used a subscription.

† Run on 22 December. **This row isn't a fair test of v4.2.0.** Its changes were made after seeing which clips `db47bdc` missed or was slow on, and two HDR clips were used to correct its colors. We tuned the search for brief changes on separate practice clips, not on these. The other rows are first attempts.

§ Run on 23 December, on the last build before review fixes. These clips had guided its development, so read it as a regression check. Run on a different day from v4.2.0, so part of the time difference can be the service.

‡ Also run on 22 December. Its cost includes Codex's own instructions, which the other rows don't have.

**Where others beat `video_read@db47bdc`**, each since addressed in v4.2.0 except the last

- `color_hlg`: it shows HLG frames without converting them, so the model picked the washed-out colour, twice in two trials. `shell` and `claude-video` got it right by reading raw pixels and converting them by hand.
- `box_ts`, `box_gif`: it refuses both formats. Plain FFmpeg reads them.
- `flash_toast`, `flash_beacon`: it got both right, but took 98 s and 127 s against 30 s and 27 s for `shell`. Nothing in the tool points at a brief silent change in the picture, so the model searches by trial and error. `shell` compares frames in a few lines of Python. claude-real-video's list of changed frames held the toast on the first call.
- `count_jacks`, `order_kitchen`: also correct, but two to three times as slow as `shell`.

**Where it leads.** Among the first attempts, `db47bdc` has the lowest time, at about half of `shell`'s calls and cost. It measured all three sound offsets exactly in 3 calls, where `crv` got one, and `uniform` and `gemini` none.

**Read the losses with care**

- Gemini's reader sends nothing for files over about 20 MB and doesn't say so. Three of its misses are such files. With those clips shrunk to 10 MB it got two of them. Another two misses are formats its reader can't play.
- Five misses hit the 40-call limit. With 150 calls allowed, `crv` got both of its two (`flash_beacon`, `sync_early`) and `gemini` still missed its three (`sync_*`). `crv` also missed `sync_track`, which it had got before, so its sync answers are partly luck.
- `openai` missed five clips at the 40-call limit, because each call returns at most 12 frames or 10 seconds of sound. With 150 calls allowed it got four of them, for 32, and still missed `flash_card`. The other misses are `color_hlg` (washed-out colors, as in `db47bdc`), `box_gif` (it takes only MP4 and WebM) and `box_mov` (it can't choose an audio track).
- The set separates tools less than we hoped. Astra with only a shell gets everything, and 21 of 36 clips were right for the first six systems we ran. Use it to catch broken formats, wrong timing and slow searches, not to rank good tools by a point or two.
- One trial each can't show a small difference. 33 against 36 has a sign test p of 0.25.
- The clips are drawn, not filmed. Real footage has noise, camera motion and clutter that these lack.
- We wrote both the tool and the questions. Other systems' setups were checked on a separate practice clip, but their authors might do better.

## Speed of the tool itself

`bench/perf/perf.py` times two checkouts against each other on the same clips, without a model, and reports any difference in receipts, pictures or sound.

```bash
uv run bench/perf/perf.py ../old-checkout . --runs 5
```
