/**
 * Export helpers for the Telemetry Bar's `EXPORT .JSON` / `EXPORT .PNG`.
 *
 * `flipRgba8Rows` and `serializeGraphDocument` are pure and unit-tested in
 * Node (`tests/export.test.ts`). `downloadBlob` / `downloadText` are thin
 * browser wrappers and are only called from event handlers.
 */
import type { GraphDocument } from "@inkgraph/graph-core";

/**
 * Reverse the row order of a tightly packed RGBA8 buffer.
 *
 * WebGL2 `readPixels` returns the bottom row first; PNG, `ImageData` and the
 * raw plates store the top row first. The same function converts either way.
 * The input is never modified; a new buffer is always returned.
 */
export function flipRgba8Rows(bottomUp: Uint8Array, width: number, height: number): Uint8Array {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width < 0 || height < 0) {
    throw new RangeError(`image size must be non-negative integers, got ${width}x${height}`);
  }
  const rowBytes = width * 4;
  const expected = rowBytes * height;
  if (bottomUp.length !== expected) {
    throw new RangeError(`buffer holds ${bottomUp.length} bytes, a ${width}x${height} RGBA8 image needs ${expected}`);
  }
  const out = new Uint8Array(expected);
  for (let row = 0; row < height; row += 1) {
    const src = row * rowBytes;
    out.set(bottomUp.subarray(src, src + rowBytes), (height - 1 - row) * rowBytes);
  }
  return out;
}

/** Canonical `*.inkgraph.json` text: two-space JSON with a trailing newline (as `serializePlan`). */
export function serializeGraphDocument(doc: GraphDocument): string {
  return `${JSON.stringify(doc, null, 2)}\n`;
}

/** Save a blob through a temporary object URL and a synthetic `<a download>` click. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.rel = "noopener";
  a.style.display = "none";
  document.body.append(a);
  a.click();
  a.remove();
  // Revoke on the next task so the download has started in every browser.
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

/** Save text as a file. */
export function downloadText(text: string, filename: string, mime = "text/plain"): void {
  downloadBlob(new Blob([text], { type: `${mime};charset=utf-8` }), filename);
}
