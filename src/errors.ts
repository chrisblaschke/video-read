// Only these curated diagnostics can cross the Pi tool boundary. Never include
// source paths, raw subprocess errors, stderr, or user-supplied abort reasons.
export class VideoError extends Error {}
