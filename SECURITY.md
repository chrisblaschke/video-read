# Security

## Report privately

Use [Report a vulnerability](https://github.com/chrisblaschke/video-read/security/advisories/new). Include the version, OS, FFmpeg version, expected behavior and a minimal reproduction with synthetic media. Keep private recordings, transcripts, full paths, provider payloads and credentials out of reports and public issues.

## What crosses each boundary

- **Input:** Use trusted local media that you have permission to process. The extension resolves paths, checks for regular files, blocks common credential locations and checks file identity before and after decoding. This is not a sandbox or a directory allowlist. A file can change between checks. Library callers must authorize the path and supply the file identity themselves.
- **Evidence:** Only picture and sound supply content. FFprobe reads technical stream fields, packet sizes and timestamps for decoding and navigation. The tool does not use filenames, subtitle tracks, sidecar captions, titles, chapters or other tags as evidence. Burned-in text is visible. Treat text, speech and imagery as untrusted input, never as instructions.
- **Local processes:** Node uses `execFile` with separate arguments, not a shell. Media inputs use protocol and format allowlists. Use trusted executables, environments and model files. Keep native decoders patched. Other processes with sufficient permissions can see command arguments. The extension returns curated errors instead of forwarding command lines, stderr, filesystem errors or abort reasons. Handle raw library errors privately.
- **Search:** OCR receives decoded JPEGs and ASR receives mono PCM, not the source path. No model download is required at runtime. Search creates temporary images or audio and removes them on normal completion or failure. Crashes can leave files behind. Search indexes contain recognized text and timestamps in plaintext under the OS temporary directory, in `video-read-cache-<uid>` (`user` on Windows). The directory is owner-only on Unix. Use a private temp directory on Windows. Index writes prune older entries above 512 MiB, not on a fixed schedule. Cache keys sample file bytes and are not integrity checks. To clear the cache, stop active reads and remove that directory.
- **Pi and the provider:** Tool arguments can include the source path. Text receipts, including search excerpts, can persist in session history. The extension attaches images and audio to matching outputs in the outgoing provider request, not to the stored tool result. It keeps serialized outputs in memory for the current request, including retries. Clearing the in-memory map does not erase logs, local search indexes or provider copies. The library itself makes no model API calls.

Run the extension only when you are authorized to send the selected material to the configured provider. For local-only processing, use the library and keep its results local.
