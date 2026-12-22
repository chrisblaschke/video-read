// Only these curated diagnostics can cross the Pi tool boundary. Never include
// source paths, raw subprocess errors, stderr, or user-supplied abort reasons.
export class VideoError extends Error {}

export const cancelled = (name = "AbortError") => new DOMException("Video read cancelled", name);
export function throwIfAborted(signal?: AbortSignal) {
	if (signal?.aborted) throw aborted(signal);
}
// Keep only whether it was a timeout: the caller's reason can hold private text.
export const aborted = (signal: AbortSignal) => cancelled(signal.reason?.name === "TimeoutError" ? "TimeoutError" : "AbortError");
