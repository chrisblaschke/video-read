"""whisper FILE [--track N] [--start S] [--end S] [--language xx] [--words]: timed transcript from faster-whisper large-v3-turbo."""
import argparse, os, subprocess

import numpy as np
from faster_whisper import WhisperModel

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("file")
p.add_argument("--track", type=int, default=0, help="audio track, from 0")
p.add_argument("--start", type=float, default=0)
p.add_argument("--end", type=float)
p.add_argument("--language", help="for example en, es or fr. Detected when omitted")
p.add_argument("--words", action="store_true", help="one line per word")
a = p.parse_args()
cut = ["-ss", str(a.start)] + (["-to", str(a.end)] if a.end else [])
pcm = subprocess.run(["ffmpeg", "-v", "error", *cut, "-i", a.file, "-map", f"0:a:{a.track}", "-af", "aresample=async=1:first_pts=0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
    capture_output=True).stdout
if pcm:
    model = WhisperModel(os.environ["BENCH_WHISPER_MODEL"], device=os.environ.get("BENCH_WHISPER_DEVICE", "cuda"))
    segments, info = model.transcribe(np.frombuffer(pcm, "<f4"), language=a.language, vad_filter=True, word_timestamps=a.words, multilingual=not a.language)
    for s in segments:
        for x in s.words if a.words else [s]:
            print(f"[{a.start + x.start:.2f}-{a.start + x.end:.2f}] {(x.word if a.words else x.text).strip()}", flush=True)
