/**
 * Shared studio types and fixed-width telemetry formatting. Pure TS.
 */
import type { RendererStats } from "@inkgraph/gl-runtime";

/** `FULL`: one full-frame render blitted to the canvas. `TILED`: every 256 px tile, composited from the tile cache. */
export type RenderMode = "full" | "tiled";

/** Press status shown by the Telemetry Bar LED. */
export type PressStatus = "booting" | "live" | "bypass" | "lost" | "error";

export const STATUS_LABEL: Readonly<Record<PressStatus, string>> = {
  booting: "WARMING",
  live: "ON PRESS",
  bypass: "BYPASS",
  lost: "CTX LOST",
  error: "ERROR",
};

/** What the Darkroom Viewport reports after each frame. */
export interface FrameTelemetry {
  /** Wall time of the frame on the CPU, including a 1 px readback that waits for the GPU. */
  readonly renderMs: number;
  readonly mode: RenderMode;
  /** Tiled frames only: tiles in the grid and how many came straight from the tile cache. */
  readonly tiles: { readonly total: number; readonly hits: number } | null;
  readonly stats: RendererStats;
}

const MIB = 1024 * 1024;

/** `12.34` (ms), or `--` when unknown. */
export function formatMs(ms: number | null): string {
  if (ms === null || !Number.isFinite(ms)) return "--";
  return ms < 100 ? ms.toFixed(2) : ms.toFixed(0);
}

/** Bytes as MiB with one decimal: `12.5`. */
export function formatMiB(bytes: number): string {
  return (bytes / MIB).toFixed(1);
}

/** A 0..1 rate as a whole percentage: `87%`. */
export function formatPercent(rate: number): string {
  if (!Number.isFinite(rate)) return "--%";
  return `${Math.round(Math.min(1, Math.max(0, rate)) * 100)}%`;
}

/** Zero-padded integer for counters: `pad(7, 3) === "007"`. */
export function pad(value: number, width: number): string {
  return String(Math.max(0, Math.trunc(value))).padStart(width, "0");
}
