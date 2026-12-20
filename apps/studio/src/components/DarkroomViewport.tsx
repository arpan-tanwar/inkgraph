/**
 * Darkroom Viewport: the anodized bezel that holds the WebGL2 press output.
 *
 * - One `InkGraphRenderer` per mounted canvas, context `{ antialias: false,
 *   preserveDrawingBuffer: true, alpha: false }`.
 * - `FULL` renders the plan full-frame and blits it to the canvas. `TILED`
 *   renders every 256 px tile through the LRU tile cache and blits each
 *   tile's interior straight into the default framebuffer at its canvas
 *   position. Canvas space and the default framebuffer both have a lower-left
 *   origin, so tiles land upright with no CPU round trip.
 * - Renders are coalesced into one `requestAnimationFrame`: a fader drag that
 *   fires many edits per frame still renders once per frame, with the newest plan.
 * - The Split-Wipe Loupe overlays the raw plate on `[0, split%]`; `BYPASS`
 *   shows the raw plate across the whole frame.
 * - The OKLab Pixel Probe reads RAW from the top-down source bytes and OUT
 *   from the preserved drawing buffer, at lower-left canvas coordinates (the
 *   coordinates the kernels see).
 */
import { tileGrid, type ExecutionPlan } from "@inkgraph/graph-core";
import { InkGraphRenderer, ShaderCompileError } from "@inkgraph/gl-runtime";
import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type DragEvent as ReactDragEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
  type Ref,
} from "react";

import { formatOklab, formatSrgb, probeSrgb8Pixel, readRgba8Pixel, type PixelProbe } from "../lib/color-probe";
import { flipRgba8Rows } from "../lib/export";
import type { ImageSourceStore } from "../lib/image-sources";
import { STUDIO_SHADERS } from "../lib/shaders";
import type { FrameTelemetry, RenderMode } from "../lib/telemetry";

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

export type ViewportStatus = "booting" | "live" | "lost" | "error";

export interface DarkroomHandle {
  /** Encode the current press output (upright) as a PNG. `null` if nothing has rendered. */
  capturePng(): Promise<Blob | null>;
}

export interface DarkroomViewportProps {
  readonly plan: ExecutionPlan | null;
  readonly sources: ImageSourceStore;
  /** URI of the raw plate the plan prints (for the loupe, bypass and RAW probe). */
  readonly sourceUri: string | null;
  /** Display name of the raw plate. */
  readonly sourceLabel: string;
  readonly mode: RenderMode;
  readonly bypass: boolean;
  readonly onFrame: (telemetry: FrameTelemetry) => void;
  readonly onStatus: (status: ViewportStatus, detail: string | null) => void;
  readonly onUploadFile: (file: File) => void;
  readonly handleRef?: Ref<DarkroomHandle>;
}

type Zoom = "fit" | 1 | 2 | 4;

const ZOOMS: readonly { readonly value: Zoom; readonly label: string }[] = [
  { value: "fit", label: "FIT" },
  { value: 1, label: "100%" },
  { value: 2, label: "200%" },
  { value: 4, label: "400%" },
];

interface Fault {
  readonly title: string;
  readonly detail: string;
}

interface ProbePoint {
  /** Lower-left canvas pixel, as the kernels see it. */
  readonly x: number;
  readonly y: number;
}

interface ProbeReadout {
  readonly point: ProbePoint;
  readonly raw: PixelProbe | null;
  readonly out: PixelProbe | null;
}

const FALLBACK_SIZE = { width: 960, height: 720 } as const;
const STAGE_PADDING = 2; // ResizeObserver reports the content box: the stage padding already holds the marks

// ---------------------------------------------------------------------------
// Decorative hardware
// ---------------------------------------------------------------------------

function HexScrew({ className }: { readonly className: string }) {
  return (
    <svg className={`darkroom__screw ${className}`} viewBox="0 0 20 20" aria-hidden="true" focusable="false">
      <circle cx="10" cy="10" r="8.5" fill="#1B1B1B" stroke="#3A3A3A" strokeWidth="1.5" />
      <circle cx="10" cy="10" r="6" fill="none" stroke="#262626" strokeWidth="1" />
      <polygon points="10,6.2 13.3,8.1 13.3,11.9 10,13.8 6.7,11.9 6.7,8.1" fill="#070707" stroke="#4A4A4A" strokeWidth="0.75" />
    </svg>
  );
}

function RegMark({ className }: { readonly className: string }) {
  return (
    <svg className={`darkroom__reg ${className}`} viewBox="0 0 24 24" aria-hidden="true" focusable="false">
      <circle cx="12" cy="12" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.25" />
      <path d="M12 1v22M1 12h22" stroke="currentColor" strokeWidth="1.25" />
      <circle cx="12" cy="12" r="2.25" fill="currentColor" />
    </svg>
  );
}

function ProbeChip({ tag, probe }: { readonly tag: string; readonly probe: PixelProbe | null }) {
  return (
    <div className="probe__cell" data-empty={probe === null}>
      <span className="probe__tag hw-label">{tag}</span>
      <span className="probe__swatch" style={probe === null ? undefined : { background: probe.hex }} aria-hidden="true" />
      <span className="probe__values">
        <span className="probe__hex">{probe?.hex ?? "#------"}</span>
        <span>{probe === null ? "R ---  G ---  B ---" : formatSrgb(probe.rgba8)}</span>
        <span className="probe__lab">{probe === null ? "L ------  a -------  b -------" : formatOklab(probe.oklab)}</span>
      </span>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Component
// ---------------------------------------------------------------------------

export function DarkroomViewport(props: DarkroomViewportProps) {
  const { plan, sources, sourceUri, sourceLabel, mode, bypass, onUploadFile, handleRef } = props;

  const glCanvasRef = useRef<HTMLCanvasElement>(null);
  const rawCanvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const rendererRef = useRef<InkGraphRenderer | null>(null);
  const glRef = useRef<WebGL2RenderingContext | null>(null);
  const rafRef = useRef(0);
  const renderedRef = useRef(false);
  const pointRef = useRef<ProbePoint | null>(null);
  const pinnedRef = useRef(false);
  const draggingSplitRef = useRef(false);

  // Latest props for the rAF callback, which outlives any one render.
  const latest = useRef(props);
  useLayoutEffect(() => {
    latest.current = props;
  });

  const [fault, setFault] = useState<Fault | null>(null);
  const [lost, setLost] = useState(false);
  const [zoom, setZoom] = useState<Zoom>("fit");
  const [stageSize, setStageSize] = useState({ width: 0, height: 0 });
  const [splitOn, setSplitOn] = useState(true);
  const [splitPct, setSplitPct] = useState(50);
  const [seams, setSeams] = useState(true);
  const [dragOver, setDragOver] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [readout, setReadout] = useState<ProbeReadout | null>(null);
  const [canvasSize, setCanvasSize] = useState<{ width: number; height: number }>(FALLBACK_SIZE);

  useEffect(() => {
    if (plan !== null && (plan.canvas.width !== canvasSize.width || plan.canvas.height !== canvasSize.height)) {
      setCanvasSize({ width: plan.canvas.width, height: plan.canvas.height });
    }
  }, [plan, canvasSize.width, canvasSize.height]);

  // --- Pixel probe ----------------------------------------------------------

  const refreshProbe = useCallback(() => {
    const point = pointRef.current;
    if (point === null) {
      setReadout(null);
      return;
    }
    const { sources: store, sourceUri: uri, plan: p } = latest.current;
    const canvas = glCanvasRef.current;
    const size = p?.canvas ?? { width: canvas?.width ?? FALLBACK_SIZE.width, height: canvas?.height ?? FALLBACK_SIZE.height };
    if (point.x >= size.width || point.y >= size.height) {
      // The canvas shrank under the probe (e.g. a smaller upload): release it.
      pointRef.current = null;
      pinnedRef.current = false;
      setPinned(false);
      setReadout(null);
      return;
    }
    let raw: PixelProbe | null = null;
    const image = uri === null ? null : store.get(uri);
    if (image !== null) {
      // The image is stretched to the canvas: map the pixel center into the source.
      const rx = Math.floor(((point.x + 0.5) * image.width) / size.width);
      const ryTop = Math.floor(((size.height - 1 - point.y + 0.5) * image.height) / size.height);
      const px = readRgba8Pixel(image.data, image.width, image.height, rx, ryTop, "top-down");
      raw = px === null ? null : probeSrgb8Pixel(px);
    }
    let out: PixelProbe | null = null;
    const gl = glRef.current;
    if (gl !== null && canvas !== null && renderedRef.current && !gl.isContextLost() && point.x < canvas.width && point.y < canvas.height) {
      const px = new Uint8Array(4);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      gl.readPixels(point.x, point.y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
      out = probeSrgb8Pixel([px[0] ?? 0, px[1] ?? 0, px[2] ?? 0, px[3] ?? 0]);
    }
    setReadout({ point, raw, out });
  }, []);

  // --- Rendering ------------------------------------------------------------

  const renderNow = useCallback(() => {
    const renderer = rendererRef.current;
    const gl = glRef.current;
    const canvas = glCanvasRef.current;
    const { plan: p, mode: m, sources: store, onFrame, onStatus } = latest.current;
    if (renderer === null || gl === null || canvas === null || p === null) return;
    if (renderer.disposed || renderer.isContextLost) return;
    try {
      if (canvas.width !== p.canvas.width || canvas.height !== p.canvas.height) {
        canvas.width = p.canvas.width;
        canvas.height = p.canvas.height;
      }
      for (const pass of p.passes) {
        for (const uri of Object.values(pass.resources ?? {})) {
          if (renderer.hasImageResource(uri)) continue;
          const image = store.get(uri);
          if (image === null) throw new Error(`no image is loaded for ${uri}`);
          renderer.setImageResource(uri, image);
        }
      }
      const t0 = performance.now();
      let tiles: FrameTelemetry["tiles"] = null;
      if (m === "full") {
        renderer.renderFullFrame(p, { toScreen: true });
      } else {
        renderer.releaseFrame();
        let hits = 0;
        const grid = tileGrid(p.canvas, renderer.tileSize);
        for (const t of grid) {
          const tile = renderer.renderTile(p, t.tileX, t.tileY);
          if (tile.fromCache) hits += 1;
          const { x, y, width, height } = tile.interior;
          gl.bindFramebuffer(gl.READ_FRAMEBUFFER, tile.target.framebuffer);
          gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
          gl.blitFramebuffer(0, 0, width, height, x, y, x + width, y + height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
        }
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        tiles = { total: grid.length, hits };
      }
      // A 1 px readback waits for the GPU, so RENDER_MS covers the draws, not just their submission.
      const sync = new Uint8Array(4);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, sync);
      const renderMs = performance.now() - t0;
      renderedRef.current = true;
      setFault(null);
      onStatus("live", null);
      onFrame({ renderMs, mode: m, tiles, stats: renderer.getStats() });
      refreshProbe();
    } catch (error) {
      if (renderer.isContextLost || gl.isContextLost()) return; // the lost handler reports it
      const message = error instanceof Error ? error.message : String(error);
      const title = error instanceof ShaderCompileError ? "SHADER COMPILE FAILED" : "PRESS JAM";
      setFault({ title, detail: message });
      onStatus("error", `${title}: ${message}`);
    }
  }, [refreshProbe]);

  const requestRender = useCallback(() => {
    if (rafRef.current !== 0) return;
    rafRef.current = requestAnimationFrame(() => {
      rafRef.current = 0;
      renderNow();
    });
  }, [renderNow]);

  // Mount: context + renderer, context-loss wiring. StrictMode-safe (dispose on cleanup).
  useEffect(() => {
    const canvas = glCanvasRef.current;
    if (canvas === null) return;
    const { onStatus } = latest.current;
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      preserveDrawingBuffer: true,
      alpha: false,
      depth: false,
      stencil: false,
    });
    if (gl === null) {
      setFault({ title: "NO WEBGL2", detail: "This browser or GPU did not provide a WebGL2 context. The press needs WebGL2 to run its kernels." });
      onStatus("error", "WebGL2 is unavailable");
      return;
    }
    let renderer: InkGraphRenderer;
    try {
      renderer = new InkGraphRenderer({ gl, shaders: STUDIO_SHADERS, canvas, onFloatFallback: () => {} });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setFault({ title: "PRESS FAILED TO START", detail: message });
      onStatus("error", message);
      return;
    }
    rendererRef.current = renderer;
    glRef.current = gl;
    renderedRef.current = false;

    const onLost = (): void => {
      renderedRef.current = false;
      setLost(true);
      latest.current.onStatus("lost", "WebGL context lost");
    };
    const onRestored = (): void => {
      setLost(false);
      latest.current.onStatus("booting", null);
      requestRender();
    };
    // Registered after the renderer's own listeners, which call preventDefault and rebuild GPU state.
    canvas.addEventListener("webglcontextlost", onLost);
    canvas.addEventListener("webglcontextrestored", onRestored);
    requestRender();

    return () => {
      canvas.removeEventListener("webglcontextlost", onLost);
      canvas.removeEventListener("webglcontextrestored", onRestored);
      if (rafRef.current !== 0) cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
      renderer.dispose();
      rendererRef.current = null;
      glRef.current = null;
    };
  }, [requestRender]);

  // Re-render whenever the plan or mode changes (coalesced into the next frame).
  useEffect(() => {
    requestRender();
  }, [plan, mode, requestRender]);

  // Paint the raw plate for the loupe and bypass.
  useEffect(() => {
    const canvas = rawCanvasRef.current;
    if (canvas === null || sourceUri === null) return;
    const image = sources.get(sourceUri);
    const ctx = canvas.getContext("2d");
    if (image === null || ctx === null) return;
    canvas.width = image.width;
    canvas.height = image.height;
    const pixels = ctx.createImageData(image.width, image.height);
    pixels.data.set(image.data);
    ctx.putImageData(pixels, 0, 0);
    refreshProbe();
  }, [sources, sourceUri, refreshProbe]);

  // Stage size for FIT.
  useEffect(() => {
    const stage = stageRef.current;
    if (stage === null) return;
    const observer = new ResizeObserver((entries) => {
      const box = entries[0]?.contentRect;
      if (box !== undefined) setStageSize({ width: box.width, height: box.height });
    });
    observer.observe(stage);
    return () => observer.disconnect();
  }, []);

  useImperativeHandle(
    handleRef,
    () => ({
      async capturePng() {
        if (rafRef.current !== 0) {
          cancelAnimationFrame(rafRef.current);
          rafRef.current = 0;
          renderNow();
        }
        const gl = glRef.current;
        const canvas = glCanvasRef.current;
        if (gl === null || canvas === null || !renderedRef.current || gl.isContextLost()) return null;
        const { width, height } = canvas;
        const bottomUp = new Uint8Array(width * height * 4);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, bottomUp);
        const upright = flipRgba8Rows(bottomUp, width, height);
        const out = document.createElement("canvas");
        out.width = width;
        out.height = height;
        const ctx = out.getContext("2d");
        if (ctx === null) return null;
        const pixels = ctx.createImageData(width, height);
        pixels.data.set(upright);
        ctx.putImageData(pixels, 0, 0);
        return new Promise<Blob | null>((resolve) => out.toBlob(resolve, "image/png"));
      },
    }),
    [renderNow],
  );

  // --- Geometry -------------------------------------------------------------

  const { width: cw, height: ch } = canvasSize;
  const fitScale =
    stageSize.width > 0 && stageSize.height > 0
      ? Math.max(0.05, Math.min((stageSize.width - STAGE_PADDING) / cw, (stageSize.height - STAGE_PADDING) / ch))
      : 0;
  const scale = zoom === "fit" ? fitScale : zoom;
  const frameWidth = Math.round(cw * scale);
  const frameHeight = Math.round(ch * scale);

  const pointFromEvent = (clientX: number, clientY: number): ProbePoint | null => {
    const frame = frameRef.current;
    if (frame === null) return null;
    const rect = frame.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    const fx = Math.floor(((clientX - rect.left) / rect.width) * cw);
    const fyTop = Math.floor(((clientY - rect.top) / rect.height) * ch);
    if (fx < 0 || fyTop < 0 || fx >= cw || fyTop >= ch) return null;
    return { x: fx, y: ch - 1 - fyTop };
  };

  // --- Pointer: probe -------------------------------------------------------

  const onFramePointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (pinnedRef.current || draggingSplitRef.current) return;
    pointRef.current = pointFromEvent(e.clientX, e.clientY);
    refreshProbe();
  };

  const onFramePointerLeave = (): void => {
    if (pinnedRef.current || draggingSplitRef.current) return;
    pointRef.current = null;
    refreshProbe();
  };

  const onFrameClick = (e: ReactMouseEvent<HTMLDivElement>): void => {
    const point = pointFromEvent(e.clientX, e.clientY);
    if (pinnedRef.current) {
      pinnedRef.current = false;
      setPinned(false);
      pointRef.current = point;
    } else if (point !== null) {
      pinnedRef.current = true;
      setPinned(true);
      pointRef.current = point;
    }
    refreshProbe();
  };

  // --- Pointer + keys: split divider ----------------------------------------

  const setSplitFromClientX = (clientX: number): void => {
    const frame = frameRef.current;
    if (frame === null) return;
    const rect = frame.getBoundingClientRect();
    if (rect.width === 0) return;
    setSplitPct(Math.min(100, Math.max(0, ((clientX - rect.left) / rect.width) * 100)));
  };

  const onSplitPointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    e.stopPropagation();
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingSplitRef.current = true;
    setSplitFromClientX(e.clientX);
  };

  const onSplitPointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (!draggingSplitRef.current) return;
    e.stopPropagation();
    setSplitFromClientX(e.clientX);
  };

  const onSplitPointerUp = (e: ReactPointerEvent<HTMLDivElement>): void => {
    e.stopPropagation();
    draggingSplitRef.current = false;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
  };

  const onSplitKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    const step = e.shiftKey ? 10 : 1;
    let next: number | null = null;
    if (e.key === "ArrowLeft" || e.key === "ArrowDown") next = splitPct - step;
    else if (e.key === "ArrowRight" || e.key === "ArrowUp") next = splitPct + step;
    else if (e.key === "Home") next = 0;
    else if (e.key === "End") next = 100;
    if (next === null) return;
    e.preventDefault();
    setSplitPct(Math.min(100, Math.max(0, Math.round(next))));
  };

  // --- Drag and drop upload -------------------------------------------------

  const hasFiles = (e: ReactDragEvent): boolean => Array.from(e.dataTransfer.types).includes("Files");

  const onDragOver = (e: ReactDragEvent<HTMLDivElement>): void => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
    if (!dragOver) setDragOver(true);
  };

  const onDragLeave = (e: ReactDragEvent<HTMLDivElement>): void => {
    const next = e.relatedTarget;
    if (next instanceof Node && e.currentTarget.contains(next)) return;
    setDragOver(false);
  };

  const onDrop = (e: ReactDragEvent<HTMLDivElement>): void => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file !== undefined) onUploadFile(file);
  };

  const restoreContext = (): void => {
    glRef.current?.getExtension("WEBGL_lose_context")?.restoreContext();
  };

  // --- Render ---------------------------------------------------------------

  const showSplit = splitOn && !bypass;
  const rawClip = bypass ? "none" : showSplit ? `inset(0 ${100 - splitPct}% 0 0)` : "inset(0 100% 0 0)";
  const tileSize = rendererRef.current?.tileSize ?? 256;
  const seamLines: { readonly key: string; readonly x1: number; readonly y1: number; readonly x2: number; readonly y2: number }[] = [];
  if (mode === "tiled" && seams && !bypass) {
    for (let x = tileSize; x < cw; x += tileSize) seamLines.push({ key: `v${x}`, x1: x, y1: 0, x2: x, y2: ch });
    // Tile row 0 is the bottom row: seams sit `k * S` above the bottom edge.
    for (let y = tileSize; y < ch; y += tileSize) seamLines.push({ key: `h${y}`, x1: 0, y1: ch - y, x2: cw, y2: ch - y });
  }
  const marker =
    readout === null
      ? null
      : { left: `${((readout.point.x + 0.5) / cw) * 100}%`, top: `${((ch - 1 - readout.point.y + 0.5) / ch) * 100}%` };

  return (
    <section className="darkroom" aria-label="Darkroom viewport">
      <HexScrew className="darkroom__screw--tl" />
      <HexScrew className="darkroom__screw--tr" />
      <HexScrew className="darkroom__screw--bl" />
      <HexScrew className="darkroom__screw--br" />

      <header className="darkroom__toolbar">
        <div className="darkroom__title">
          <span className="hw-label darkroom__kicker">DARKROOM</span>
          <span className="darkroom__plate hw-mono" title={sourceLabel}>
            {bypass ? "RAW PLATE" : "GRAPH_OUT"} <span aria-hidden="true">//</span> {sourceLabel}
          </span>
          <span className="darkroom__dims hw-mono">
            {cw}×{ch}
          </span>
        </div>
        <div className="darkroom__tools" role="group" aria-label="View controls">
          <button
            type="button"
            className="dk-btn"
            aria-pressed={showSplit}
            disabled={bypass}
            onClick={() => setSplitOn((v) => !v)}
            title="Split-wipe loupe: raw plate on the left, press output on the right"
          >
            SPLIT
          </button>
          {mode === "tiled" ? (
            <button type="button" className="dk-btn" aria-pressed={seams} onClick={() => setSeams((v) => !v)} title="Show 256 px tile seams">
              SEAMS
            </button>
          ) : null}
          <span className="darkroom__sep" aria-hidden="true" />
          <div className="darkroom__zoom" role="radiogroup" aria-label="Zoom">
            {ZOOMS.map((z) => (
              <button
                key={z.label}
                type="button"
                role="radio"
                aria-checked={zoom === z.value}
                className="dk-btn"
                onClick={() => setZoom(z.value)}
              >
                {z.label}
              </button>
            ))}
          </div>
        </div>
      </header>

      <div
        ref={stageRef}
        className="darkroom__stage"
        data-zoom={zoom === "fit" ? "fit" : "pixel"}
        onDragEnter={onDragOver}
        onDragOver={onDragOver}
        onDragLeave={onDragLeave}
        onDrop={onDrop}
      >
        <div className="darkroom__mount" style={{ width: frameWidth, height: frameHeight }}>
          <RegMark className="darkroom__reg--t" />
          <RegMark className="darkroom__reg--b" />
          <RegMark className="darkroom__reg--l" />
          <RegMark className="darkroom__reg--r" />
          <span className="darkroom__crop darkroom__crop--tl" aria-hidden="true" />
          <span className="darkroom__crop darkroom__crop--tr" aria-hidden="true" />
          <span className="darkroom__crop darkroom__crop--bl" aria-hidden="true" />
          <span className="darkroom__crop darkroom__crop--br" aria-hidden="true" />

          <div
            ref={frameRef}
            className="darkroom__frame"
            data-pixelated={zoom !== "fit" || scale >= 1}
            data-pinned={pinned}
            onPointerMove={onFramePointerMove}
            onPointerLeave={onFramePointerLeave}
            onClick={onFrameClick}
          >
            {/* No width/height props: React re-setting them would clear the drawing buffer. renderNow sizes it. */}
            <canvas
              ref={glCanvasRef}
              className="darkroom__gl"
              aria-label={`Press output, ${cw} by ${ch} pixels`}
              role="img"
            />
            <canvas ref={rawCanvasRef} className="darkroom__raw" style={{ clipPath: rawClip }} aria-hidden="true" />

            {seamLines.length > 0 ? (
              <svg className="darkroom__seams" viewBox={`0 0 ${cw} ${ch}`} preserveAspectRatio="none" aria-hidden="true">
                {seamLines.map((l) => (
                  <line key={l.key} x1={l.x1} y1={l.y1} x2={l.x2} y2={l.y2} vectorEffect="non-scaling-stroke" />
                ))}
              </svg>
            ) : null}

            {marker !== null ? <span className="darkroom__marker" data-pinned={pinned} style={marker} aria-hidden="true" /> : null}

            {showSplit ? (
              <div
                className="loupe"
                style={{ left: `${splitPct}%` }}
                role="slider"
                tabIndex={0}
                aria-label="Split-wipe position: raw plate left, press output right"
                aria-valuemin={0}
                aria-valuemax={100}
                aria-valuenow={Math.round(splitPct)}
                aria-valuetext={`${Math.round(splitPct)}% raw`}
                aria-orientation="horizontal"
                onPointerDown={onSplitPointerDown}
                onPointerMove={onSplitPointerMove}
                onPointerUp={onSplitPointerUp}
                onPointerCancel={onSplitPointerUp}
                onClick={(e) => e.stopPropagation()}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  setSplitPct(50);
                }}
                onKeyDown={onSplitKeyDown}
              >
                <span className="loupe__line" aria-hidden="true" />
                <span className="loupe__grip" aria-hidden="true">
                  <span>RAW</span>
                  <span className="loupe__bar" />
                  <span>PRESS</span>
                </span>
              </div>
            ) : null}
          </div>
        </div>

        {dragOver ? (
          <div className="darkroom__drop" aria-hidden="true">
            <span className="hw-label">DROP PLATE</span>
            <span className="hw-mono">PNG · JPEG · WEBP → RAW sRGB RGBA8</span>
          </div>
        ) : null}

        {lost ? (
          <div className="darkroom__fault" role="alert">
            <span className="hw-label darkroom__fault-title">CTX LOST</span>
            <span className="hw-mono">The GPU dropped the WebGL2 context. Waiting for the browser to restore it.</span>
            <button type="button" className="hw-btn hw-btn--sm hw-btn--red" onClick={restoreContext}>
              FORCE RESTORE
            </button>
          </div>
        ) : fault !== null ? (
          <div className="darkroom__fault" role="alert">
            <span className="hw-label darkroom__fault-title">{fault.title}</span>
            <pre className="hw-mono darkroom__fault-detail">{fault.detail}</pre>
          </div>
        ) : plan === null ? (
          <div className="darkroom__fault darkroom__fault--soft" role="status">
            <span className="hw-label darkroom__fault-title">PLAN REJECTED</span>
            <span className="hw-mono">Showing the last good frame. See the PLAN tab for diagnostics.</span>
          </div>
        ) : null}
      </div>

      <footer className="probe" aria-label="OKLab pixel probe" aria-live="off">
        <div className="probe__cell probe__cell--coords">
          <span className="probe__tag hw-label">{pinned ? "PINNED" : "PROBE"}</span>
          <span className="probe__xy">
            {readout === null ? (
              <>
                X ---- <br />Y ----
              </>
            ) : (
              <>
                X {String(readout.point.x).padStart(4, "0")} <br />Y {String(readout.point.y).padStart(4, "0")}
              </>
            )}
          </span>
          <span className="probe__hint">{pinned ? "click to release" : "lower-left origin · click to pin"}</span>
        </div>
        <ProbeChip tag="RAW" probe={readout?.raw ?? null} />
        <ProbeChip tag="OUT" probe={readout?.out ?? null} />
      </footer>
    </section>
  );
}
