/**
 * Telemetry Bar: the sticky hardware strip across the top of the press.
 * Brand + status LED, live render telemetry in tabular mono cells, and the
 * mechanical action switches (mode, bypass, exports). A slim workbench row
 * underneath holds the workspace view switch (DARKROOM | SPLIT | PATCHBAY),
 * the UNDO / REDO keys with the history depth, and the SFX switch.
 */
import { memo } from "react";

import { DetentSwitch, type DetentOption } from "./controls";
import { STATUS_LABEL, formatMiB, formatMs, formatPercent, pad, type FrameTelemetry, type PressStatus, type RenderMode } from "../lib/telemetry";

export type WorkspaceView = "darkroom" | "split" | "patchbay";

const VIEW_OPTIONS: readonly DetentOption<WorkspaceView>[] = [
  { value: "darkroom", label: "DARKROOM", title: "Full-height darkroom and patch deck" },
  { value: "split", label: "SPLIT", title: "Darkroom and deck above, patchbay below" },
  { value: "patchbay", label: "PATCHBAY", title: "Full-size node board" },
];

const IS_MAC = typeof navigator !== "undefined" && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent);
const MOD = IS_MAC ? "⌘" : "CTRL+";

export interface TelemetryBarProps {
  readonly status: PressStatus;
  readonly statusDetail: string | null;
  readonly generation: number;
  readonly mode: RenderMode;
  readonly bypass: boolean;
  readonly fps: number;
  readonly frame: FrameTelemetry | null;
  readonly canExport: boolean;
  readonly onToggleMode: () => void;
  readonly onToggleBypass: () => void;
  readonly onExportJson: () => void;
  readonly onExportPng: () => void;
  readonly view: WorkspaceView;
  readonly onSetView: (view: WorkspaceView) => void;
  readonly canUndo: boolean;
  readonly canRedo: boolean;
  /** Undo steps available / redo steps available. */
  readonly historyDepth: readonly [number, number];
  readonly onUndo: () => void;
  readonly onRedo: () => void;
  readonly sfx: boolean;
  readonly onToggleSfx: () => void;
}

const LED_STATE: Readonly<Record<PressStatus, string>> = {
  booting: "idle",
  live: "live",
  bypass: "idle",
  lost: "error",
  error: "error",
};

function Cell({ label, value, sub, title }: { readonly label: string; readonly value: string; readonly sub?: string; readonly title?: string }) {
  return (
    <div className="tm-cell" title={title}>
      <span className="tm-cell__label hw-label">{label}</span>
      <span className="tm-cell__value">
        {value}
        {sub !== undefined ? <span className="tm-cell__sub"> {sub}</span> : null}
      </span>
    </div>
  );
}

function TelemetryBarImpl(props: TelemetryBarProps) {
  const { status, statusDetail, generation, mode, bypass, fps, frame, canExport, view, canUndo, canRedo, historyDepth, sfx } = props;
  const pool = frame?.stats.pool;
  const cache = frame?.stats.cache;
  const fallback = pool?.usingFloatFallback ?? false;
  const fboInUse = pool === undefined ? 0 : pool.inUseCount + pool.pinnedCount;

  return (
    <header className="telemetry" role="banner">
      <div className="telemetry__brand">
        <span className="telemetry__logo">INKGRAPH</span>
        <span className="telemetry__badge hw-label">// POCKET PRESS</span>
        <span className="telemetry__status" data-status={status} title={statusDetail ?? STATUS_LABEL[status]} role="status" aria-live="polite">
          <span className="hw-led" data-state={LED_STATE[status]} aria-hidden="true" />
          <span className="hw-label">{STATUS_LABEL[status]}</span>
        </span>
      </div>

      <div className="telemetry__strip" aria-label="Render telemetry">
        <Cell label="GEN" value={pad(generation, 4)} title="Plan generation: bumps on every committed edit (DirtyTracker)" />
        <Cell label="MODE" value={mode === "full" ? "FULL" : "TILED"} />
        <Cell
          label="RENDER_MS"
          value={formatMs(frame?.renderMs ?? null)}
          {...(frame?.tiles != null ? { sub: `${frame.tiles.hits}/${frame.tiles.total}T` } : {})}
          title="CPU wall time of the last frame, synced with a 1 px readback. Tiled: cache-hit tiles / total"
        />
        <Cell label="FPS" value={fps > 0 ? String(Math.round(fps)).padStart(2, "0") : "--"} title="Frames rendered in the last second" />
        <Cell
          label="FBO"
          value={pool === undefined ? "--/--" : `${fboInUse}/${pool.peakInUseCount}`}
          {...(pool !== undefined ? { sub: `${formatMiB(pool.totalBytes)}M` } : {})}
          title="Pooled render targets: in use + pinned / peak, and GPU bytes allocated"
        />
        <Cell
          label="CACHE"
          value={cache === undefined ? "--%" : formatPercent(cache.hitRate)}
          {...(cache !== undefined ? { sub: `${cache.entryCount}E` } : {})}
          title="LRU tile cache: lifetime hit rate and live entries"
        />
        <div className="tm-cell" title={fallback ? "EXT_color_buffer_float is missing: rgba passes fall back to RGBA8" : "Linear-light rgba passes render to RGBA16F"}>
          <span className="tm-cell__label hw-label">FMT</span>
          <span className="tm-fmt" data-fallback={fallback}>
            {pool === undefined ? "----" : fallback ? "RGBA8" : "RGBA16F"}
          </span>
        </div>
      </div>

      <div className="telemetry__actions" role="group" aria-label="Press switches">
        <button
          type="button"
          className="hw-btn hw-btn--sm telemetry__mode"
          onClick={props.onToggleMode}
          aria-label={`Render mode: ${mode === "full" ? "full frame" : "tiled"}. Switch mode.`}
        >
          <span data-on={mode === "full"}>FULL</span>
          <span aria-hidden="true">/</span>
          <span data-on={mode === "tiled"}>TILED</span>
        </button>
        <button type="button" className="hw-btn hw-btn--sm" aria-pressed={bypass} onClick={props.onToggleBypass}>
          BYPASS
        </button>
        <button type="button" className="hw-btn hw-btn--sm" onClick={props.onExportJson}>
          EXPORT .JSON
        </button>
        <button type="button" className="hw-btn hw-btn--sm hw-btn--red" onClick={props.onExportPng} disabled={!canExport}>
          EXPORT .PNG
        </button>
      </div>

      <div className="telemetry__bench" role="group" aria-label="Workbench">
        <DetentSwitch label="WORKSPACE" options={VIEW_OPTIONS} value={view} onChange={props.onSetView} className="bench__views" />
        <p className="bench__hint hw-label" aria-hidden="true">
          DRAG OUT→IN TO PATCH · CLICK CABLE TO PULL · SPACE+DRAG PAN · WHEEL ZOOM
        </p>
        <div className="bench__keys">
          <button
            type="button"
            className="hw-btn hw-btn--sm"
            onClick={props.onUndo}
            disabled={!canUndo}
            title={`Undo (${MOD}Z)`}
            aria-keyshortcuts={IS_MAC ? "Meta+Z" : "Control+Z"}
          >
            ↶ UNDO
          </button>
          <button
            type="button"
            className="hw-btn hw-btn--sm"
            onClick={props.onRedo}
            disabled={!canRedo}
            title={`Redo (${MOD}${IS_MAC ? "⇧Z" : "Y"})`}
            aria-keyshortcuts={IS_MAC ? "Meta+Shift+Z" : "Control+Y"}
          >
            REDO ↷
          </button>
          <span className="bench__depth hw-mono" title="Undo steps / redo steps">
            H {pad(historyDepth[0], 2)}/{pad(historyDepth[1], 2)}
          </span>
          <button
            type="button"
            className="hw-btn hw-btn--sm bench__sfx"
            aria-pressed={sfx}
            onClick={props.onToggleSfx}
            title="Micro-foley: jack snaps, switch clicks, knob ticks (Web Audio)"
          >
            <span className="hw-led" data-state={sfx ? "live" : "idle"} aria-hidden="true" />
            SFX
          </button>
        </div>
      </div>
    </header>
  );
}

export const TelemetryBar = memo(TelemetryBarImpl);
