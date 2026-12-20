/**
 * `InkGraphRenderer`: executes an `inkplan` on a WebGL2 context, full-frame
 * or one tile at a time (docs/architecture.md, section 5).
 *
 * Geometry (section 5.5 and the preamble in shader-lib):
 *
 * - Canvas space is in pixels with a lower-left origin, exactly as the
 *   kernels see it. Tile `(tileX, tileY)` owns the interior
 *   `[tileX * S, tileX * S + S) x [tileY * S, tileY * S + S)` clipped to the
 *   canvas, so tile row 0 is the bottom row. Dirty rectangles passed to
 *   `renderDirtyTiles` use the same space.
 * - Every texture of one tile job is concentric with the *unclipped*
 *   `S x S` tile square. A pass with margin `m` renders the square grown by
 *   `m` on every side, also unclipped: pixels outside the canvas are computed
 *   from canvas-clamped reads and are never sampled downstream, because the
 *   kernels clamp every read to the canvas. That is what makes tiled and
 *   full-frame output identical (invariant 4).
 * - A ping-pong pass (`dot_gain@1`) renders every iteration at its *input*
 *   margin (`margin + radius`): each iteration's valid region shrinks by the
 *   stencil reach, so after `radius` iterations exactly `margin` stays valid.
 *   The output and the scratch texture both have the input's padded size, so
 *   the iterations alternate between two equally sized textures.
 * - Full-frame barrier passes (`fullFrame: true`, from an unbounded radius)
 *   render once at canvas size, are pinned (keyed by content key) and are
 *   cropped per tile, with a margin-padded `blitFramebuffer`, for the tiled
 *   passes that read them.
 *
 * Caching (section 5.4): the tile cache holds the interior (`S x S`) of
 * checkpoint passes: `OUTPUT`, `checkpointHint` kernels and fan-out nodes.
 * An interior-only entry can stand in for a pass only when the pass needs no
 * margin, so intermediate checkpoints with `margin > 0` are recomputed and
 * not cached. New entries are inserted at the end of a tile job, so an
 * eviction can never recycle a texture the job is still reading.
 *
 * Browser-safe: GL enums are read from the context; no Node APIs, no DOM
 * globals.
 */
import {
  DEFAULT_TILE_SIZE,
  EMPTY_RECT,
  assertTileSize,
  computeRequiredMargins,
  planKeys,
  propagateDirtyRegions,
  tileRequest,
  tilesIntersecting,
  type ExecutionPass,
  type CanvasSize,
  type ExecutionPlan,
  type Rect,
} from "@inkgraph/graph-core";
import { getKernelMeta, type KernelMeta, type ShaderSourceMap } from "@inkgraph/shader-lib";
import { FboPool, assignAliasedTargets, type AliasAssignment, type FboPoolStats, type GlTextureFormat, type PooledTarget } from "./fbo-pool.js";
import { computeLivenessIntervals, outputPassIndex, selectCheckpoints } from "./liveness.js";
import { runPingPong } from "./ping-pong.js";
import { ProgramCache, type CompiledProgram, type ProgramCacheStats } from "./program-cache.js";
import { LruTileCache, type TileCacheStats } from "./tile-cache.js";

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/** Raw pixels: RGBA8, straight alpha, sRGB-encoded, top row first, tightly packed. */
export interface RawImageData {
  readonly width: number;
  readonly height: number;
  readonly data: Uint8Array | Uint8ClampedArray;
}

/** An image resource: raw pixels or anything `texSubImage2D` accepts. */
export type ImageResourceData = RawImageData | TexImageSource;

export interface SetImageResourceOptions {
  /**
   * Keep a reference to `image` so it can be re-uploaded after a context
   * restore. Default true. No pixels are copied, so a caller that mutates
   * or closes the source afterwards changes what gets re-uploaded.
   */
  readonly retain?: boolean;
}

/** Anything with `addEventListener`/`removeEventListener`, normally the canvas. */
export interface ContextEventSource {
  addEventListener(type: string, listener: (event: Event) => void): void;
  removeEventListener(type: string, listener: (event: Event) => void): void;
}

export interface InkGraphRendererOptions {
  readonly gl: WebGL2RenderingContext;
  /** GLSL sources keyed by path relative to `packages/shader-lib/shaders/`. */
  readonly shaders: ShaderSourceMap;
  /** Tile cache budget in bytes. Default `DEFAULT_TILE_CACHE_BYTES` (256 MiB). */
  readonly maxTileCacheBytes?: number;
  /** Tile edge length in pixels. Default `DEFAULT_TILE_SIZE` (256). Fixed for the renderer's life. */
  readonly tileSize?: number;
  /** Called once if `EXT_color_buffer_float` is missing and rgba passes fall back to RGBA8. Default `console.warn`. */
  readonly onFloatFallback?: (message: string) => void;
  /** If given, `webglcontextlost` / `webglcontextrestored` are handled automatically. */
  readonly canvas?: ContextEventSource;
}

export interface RenderFullFrameOptions {
  /** Also blit the result to the default framebuffer (the canvas), scaled to the drawing buffer. */
  readonly toScreen?: boolean;
}

export interface TileResult {
  readonly tileX: number;
  readonly tileY: number;
  /** The canvas pixels this tile owns (clipped at the canvas edge). */
  readonly interior: Rect;
  /** Canvas position of texel (0, 0) of `target`: `[tileX * S, tileY * S]`. */
  readonly origin: readonly [number, number];
  /**
   * `S x S` texture holding the `OUTPUT` tile. Owned by the tile cache: valid
   * until a later render evicts it. Never release or unpin it.
   */
  readonly target: PooledTarget;
  readonly fromCache: boolean;
  /** Draw calls this tile job issued (0 on a cache hit). */
  readonly draws: number;
}

export interface ResourceStats {
  readonly count: number;
  /** GPU bytes of the uploaded resource textures. */
  readonly bytes: number;
  /** URIs whose texture is missing (set while the context was lost, or not re-uploadable after a restore). */
  readonly pendingUpload: readonly string[];
}

export interface RendererStats {
  readonly pool: FboPoolStats;
  readonly cache: TileCacheStats;
  readonly programs: ProgramCacheStats;
  readonly resources: ResourceStats;
  readonly contextLost: boolean;
  /** Full-frame barrier outputs currently pinned for tiled rendering. */
  readonly fullFrameCount: number;
  /** Draw calls issued over the renderer's life. */
  readonly draws: number;
}

// ---------------------------------------------------------------------------
// Plan analysis
// ---------------------------------------------------------------------------

interface ProducerRef {
  readonly port: string;
  readonly index: number;
}

interface PassInfo {
  readonly pass: ExecutionPass;
  readonly index: number;
  readonly meta: KernelMeta;
  readonly key: string;
  readonly fullFrame: boolean;
  /** Required output margin (0 for full-frame passes, which never tile). */
  readonly margin: number;
  /** Margin the pass's inputs carry: `margin + radius`. Ping-pong passes render at this size. */
  readonly inputMargin: number;
  /** Requested texture format (`RGBA8` for the display output). */
  readonly format: GlTextureFormat;
  /** Producers in the manifest's (sorted) input-port order. */
  readonly producers: readonly ProducerRef[];
  /** Distinct consumer pass indices, ascending. */
  readonly consumers: readonly number[];
  readonly checkpoint: boolean;
  /** A full-frame pass read by a tiled pass, or the output itself. */
  readonly fullFrameBoundary: boolean;
  /** Ping-pong draw count; 1 for single-draw kernels. */
  readonly iterations: number;
}

interface PlanContext {
  readonly plan: ExecutionPlan;
  readonly infos: readonly PassInfo[];
  readonly out: number;
  readonly fullFrameBoundaryKeys: ReadonlySet<string>;
}

function analyzePlan(plan: ExecutionPlan, tileSize: number): PlanContext {
  const { passes } = plan;
  if (passes.length === 0) throw new Error("InkGraphRenderer: the plan has no passes");
  const out = outputPassIndex(plan);
  const intervals = computeLivenessIntervals(plan); // also validates topological order
  const margins = computeRequiredMargins(passes);
  const keys = planKeys(plan, tileSize);
  const checkpoints = selectCheckpoints(plan);
  const indexOf = new Map(passes.map((p, i) => [p.node, i]));

  const infos = passes.map((pass, index): PassInfo => {
    const meta = getKernelMeta(pass.kernel);
    if (meta === undefined) throw new Error(`InkGraphRenderer: pass ${pass.node} uses unknown kernel ${pass.kernel}`);
    const ports = Object.keys(pass.inputs).sort();
    const expected = meta.inputs.map((i) => i.port);
    if (ports.join(",") !== expected.join(",")) {
      throw new Error(`InkGraphRenderer: pass ${pass.node} binds inputs [${ports.join(", ")}] but ${meta.id} expects [${expected.join(", ")}]`);
    }
    for (const res of meta.resources) {
      if (pass.resources?.[res.resource] === undefined) {
        throw new Error(`InkGraphRenderer: pass ${pass.node} (${meta.id}) has no "${res.resource}" resource`);
      }
    }
    const computed = margins.get(pass.node);
    const fullFrame = pass.fullFrame === true || computed?.fullFrame === true;
    const margin = fullFrame ? 0 : (pass.margin ?? computed?.margin ?? 0);
    let iterations = 1;
    if (meta.pingPong) {
      const name = meta.iterationsUniform ?? "";
      const value = pass.uniforms[name];
      if (typeof value !== "number" || !Number.isInteger(value) || value < 1) {
        throw new Error(`InkGraphRenderer: ping-pong pass ${pass.node} needs a positive integer ${name}, got ${JSON.stringify(value)}`);
      }
      if (meta.inputs.length !== 1) throw new Error(`InkGraphRenderer: ping-pong kernel ${meta.id} must have exactly one texture input`);
      iterations = value;
    }
    const interval = intervals[index];
    return {
      pass,
      index,
      meta,
      key: keys.get(pass.node) as string,
      fullFrame,
      margin,
      inputMargin: margin + (pass.radius ?? 0),
      format: meta.outputType === "display" ? "RGBA8" : (pass.output.format as GlTextureFormat),
      producers: meta.inputs.map((i) => ({ port: i.port, index: indexOf.get(pass.inputs[i.port] as string) as number })),
      consumers: (interval?.consumers ?? []).map((node) => indexOf.get(node) as number),
      checkpoint: checkpoints.has(pass.node),
      fullFrameBoundary: false,
      iterations,
    };
  });

  const boundary = new Set<string>();
  const withBoundary = infos.map((info) => {
    const isBoundary =
      info.fullFrame && (info.index === out || info.consumers.some((c) => !(infos[c] as PassInfo).fullFrame));
    if (isBoundary) boundary.add(info.key);
    return isBoundary ? { ...info, fullFrameBoundary: true } : info;
  });
  return { plan, infos: withBoundary, out, fullFrameBoundaryKeys: boundary };
}

// ---------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------

interface ResourceRecord {
  readonly uri: string;
  readonly width: number;
  readonly height: number;
  readonly source: ImageResourceData | null;
  texture: WebGLTexture | null;
}

function isRawImage(image: ImageResourceData): image is RawImageData {
  const data = (image as { data?: unknown }).data;
  return data instanceof Uint8Array || data instanceof Uint8ClampedArray;
}

function imageSize(image: ImageResourceData): { width: number; height: number } {
  const s = image as {
    naturalWidth?: number;
    naturalHeight?: number;
    videoWidth?: number;
    videoHeight?: number;
    displayWidth?: number;
    displayHeight?: number;
    width?: unknown;
    height?: unknown;
  };
  const pick = (w: unknown, h: unknown): { width: number; height: number } | undefined =>
    typeof w === "number" && typeof h === "number" && w > 0 && h > 0 ? { width: w, height: h } : undefined;
  const size =
    pick(s.naturalWidth, s.naturalHeight) ?? pick(s.videoWidth, s.videoHeight) ?? pick(s.displayWidth, s.displayHeight) ?? pick(s.width, s.height);
  if (size === undefined || !Number.isInteger(size.width) || !Number.isInteger(size.height)) {
    throw new RangeError("InkGraphRenderer: image resource has no positive integer size (is the image decoded?)");
  }
  return size;
}

// ---------------------------------------------------------------------------
// Renderer
// ---------------------------------------------------------------------------

const LOST_MESSAGE = "InkGraphRenderer: the WebGL context is lost; rendering resumes after webglcontextrestored";

export class InkGraphRenderer {
  readonly #gl: WebGL2RenderingContext;
  readonly #shaders: ShaderSourceMap;
  readonly #tileSize: number;
  readonly #maxTileCacheBytes: number | undefined;
  readonly #onFloatFallback: (message: string) => void;
  readonly #canvas: ContextEventSource | undefined;
  readonly #onLost = (event: Event): void => {
    event.preventDefault(); // required, or the browser never restores the context
    this.handleContextLost();
  };
  readonly #onRestored = (): void => {
    this.handleContextRestored();
  };

  readonly #contexts = new WeakMap<ExecutionPlan, PlanContext>();
  readonly #resources = new Map<string, ResourceRecord>();
  /** Pinned full-frame barrier outputs, by content key. */
  readonly #fullFrame = new Map<string, PooledTarget>();

  #pool!: FboPool;
  #programs!: ProgramCache;
  #cache!: LruTileCache;
  #vao: WebGLVertexArrayObject | null = null;
  #lastFrame: PooledTarget | undefined;
  #floatWarned = false;
  #lost = false;
  #disposed = false;
  #draws = 0;

  constructor(options: InkGraphRendererOptions) {
    this.#gl = options.gl;
    this.#shaders = options.shaders;
    this.#tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
    assertTileSize(this.#tileSize);
    this.#maxTileCacheBytes = options.maxTileCacheBytes;
    this.#onFloatFallback = options.onFloatFallback ?? ((message) => globalThis.console?.warn(message));
    this.#canvas = options.canvas;
    this.#createGpuState();
    if (this.#canvas !== undefined) {
      this.#canvas.addEventListener("webglcontextlost", this.#onLost);
      this.#canvas.addEventListener("webglcontextrestored", this.#onRestored);
    }
  }

  get tileSize(): number {
    return this.#tileSize;
  }

  get isContextLost(): boolean {
    return this.#lost;
  }

  get disposed(): boolean {
    return this.#disposed;
  }

  // --- Image resources --------------------------------------------------------

  /**
   * Upload (or replace) the image behind a resource URI, as RGBA8 with
   * straight alpha and sRGB-encoded bytes, top row first: no Y flip, no
   * premultiply, no browser color-space conversion; `LINEAR` filtering,
   * `CLAMP_TO_EDGE`. While the context is lost the image is only recorded.
   *
   * Content keys hash the URI, not the pixels, so replacing or deleting an
   * existing URI clears the tile cache and the full-frame barriers.
   */
  setImageResource(uri: string, image: ImageResourceData, options: SetImageResourceOptions = {}): void {
    this.#assertNotDisposed();
    const { width, height } = isRawImage(image) ? image : imageSize(image);
    if (isRawImage(image)) {
      if (!Number.isInteger(width) || !Number.isInteger(height) || width < 1 || height < 1) {
        throw new RangeError(`InkGraphRenderer: image ${uri} must have positive integer size, got ${width}x${height}`);
      }
      if (image.data.length !== width * height * 4) {
        throw new RangeError(`InkGraphRenderer: image ${uri} has ${image.data.length} bytes, expected ${width * height * 4} (RGBA8 ${width}x${height})`);
      }
    }
    const existing = this.#resources.get(uri);
    if (existing !== undefined) {
      this.#deleteResourceTexture(existing);
      this.#invalidateCaches();
    }
    const record: ResourceRecord = { uri, width, height, source: options.retain === false ? null : image, texture: null };
    this.#resources.set(uri, record);
    if (!this.#lost) this.#uploadResource(record, image);
  }

  /** Delete a resource and its texture. Returns false if the URI was not set. */
  deleteImageResource(uri: string): boolean {
    this.#assertNotDisposed();
    const record = this.#resources.get(uri);
    if (record === undefined) return false;
    this.#deleteResourceTexture(record);
    this.#resources.delete(uri);
    this.#invalidateCaches();
    return true;
  }

  hasImageResource(uri: string): boolean {
    return this.#resources.has(uri);
  }

  // --- Plan execution ---------------------------------------------------------

  /** Compile every program a plan needs (otherwise they compile on first draw). */
  compilePlan(plan: ExecutionPlan): void {
    this.#assertUsable();
    for (const info of this.#context(plan).infos) this.#programs.getProgram(info.pass.kernel);
  }

  /**
   * Aliasing assignment of a full-frame render of `plan` (section 5.2): how
   * many physical textures each `(format, width, height)` pool needs.
   * Ping-pong scratch textures are borrowed on top of this.
   */
  aliasingPlan(plan: ExecutionPlan): AliasAssignment {
    const ctx = this.#context(plan);
    const { width, height } = plan.canvas;
    return assignAliasedTargets(computeLivenessIntervals(plan), (interval) => {
      const info = ctx.infos[interval.startPass] as PassInfo;
      return { format: this.#pool.resolveFormat(info.format), width, height };
    });
  }

  /**
   * Execute every pass at canvas size (`u_tileOrigin = [0, 0]`,
   * `u_tileSize = u_canvasSize`). Intermediate targets go back to the pool
   * right after their last consumer, so the physical texture count equals the
   * aliasing plan's. The returned `OUTPUT` target stays valid until the next
   * `renderFullFrame`, `releaseFrame`, context loss or `dispose`.
   */
  renderFullFrame(plan: ExecutionPlan, options: RenderFullFrameOptions = {}): PooledTarget {
    this.#assertUsable();
    const ctx = this.#context(plan);
    this.releaseFrame();
    const { width, height } = plan.canvas;
    const rect: Rect = { x: 0, y: 0, width, height };
    const lastUse = ctx.infos.map((info) => info.consumers[info.consumers.length - 1] ?? -1);
    const live = new Map<number, PooledTarget>();
    this.#beginFrame();
    try {
      for (const info of ctx.infos) {
        const inputs = new Map<string, WebGLTexture>();
        for (const p of info.producers) inputs.set(p.port, (live.get(p.index) as PooledTarget).texture);
        const target = this.#pool.acquire(info.format, width, height);
        live.set(info.index, target);
        this.#executePass(info, inputs, target, rect, plan.canvas);
        for (const p of new Set(info.producers.map((r) => r.index))) {
          if (lastUse[p] === info.index && p !== ctx.out) {
            this.#pool.release(live.get(p) as PooledTarget);
            live.delete(p);
          }
        }
      }
      const result = live.get(ctx.out) as PooledTarget;
      live.delete(ctx.out);
      this.#lastFrame = result;
      if (options.toScreen === true) this.#blitToScreen(result);
      return result;
    } finally {
      for (const target of live.values()) this.#pool.release(target);
      this.#endFrame();
    }
  }

  /** Return the last `renderFullFrame` result to the pool. */
  releaseFrame(): void {
    if (this.#lastFrame !== undefined && !this.#lost && !this.#disposed) this.#pool.release(this.#lastFrame);
    this.#lastFrame = undefined;
  }

  /**
   * Render one tile of the `OUTPUT` pass, reusing cached checkpoint tiles and
   * pinned full-frame barriers. See the module comment for the geometry.
   */
  renderTile(plan: ExecutionPlan, tileX: number, tileY: number): TileResult {
    this.#assertUsable();
    const ctx = this.#context(plan);
    const S = this.#tileSize;
    const { interior } = tileRequest({ tileX, tileY }, plan.canvas, S);
    const base = { tileX, tileY, interior, origin: [tileX * S, tileY * S] as const };
    this.#pruneFullFrame(ctx);

    const outInfo = ctx.infos[ctx.out] as PassInfo;
    const hit = this.#cache.get(outInfo.key, tileX, tileY);
    if (hit !== undefined) return { ...base, target: hit, fromCache: true, draws: 0 };

    // Backward sweep from OUTPUT: what must be drawn, and what can be reused.
    const avail = new Map<number, PooledTarget>();
    const needed = new Set<number>([ctx.out]);
    const toRender: number[] = [];
    for (let i = ctx.out; i >= 0; i -= 1) {
      if (!needed.has(i)) continue;
      const info = ctx.infos[i] as PassInfo;
      if (info.fullFrame) {
        const ff = this.#fullFrame.get(info.key);
        if (ff !== undefined) {
          avail.set(i, ff);
          continue;
        }
      } else if (i !== ctx.out && this.#tileCacheable(info)) {
        const cached = this.#cache.get(info.key, tileX, tileY);
        if (cached !== undefined) {
          avail.set(i, cached);
          continue;
        }
      }
      toRender.push(i);
      for (const p of info.producers) needed.add(p.index);
    }
    toRender.reverse();
    const rendering = new Set(toRender);
    const lastUse = new Map<number, number>();
    for (const i of toRender) {
      for (const p of (ctx.infos[i] as PassInfo).producers) lastUse.set(p.index, Math.max(lastUse.get(p.index) ?? -1, i));
    }

    const owned = new Set<PooledTarget>();
    const crops = new Map<number, PooledTarget>();
    const pending: { info: PassInfo; target: PooledTarget }[] = [];
    const drawsBefore = this.#draws;
    let committed = false;
    this.#beginFrame();
    try {
      for (const i of toRender) {
        const info = ctx.infos[i] as PassInfo;
        const inputs = new Map<string, WebGLTexture>();
        for (const p of info.producers) {
          const producer = ctx.infos[p.index] as PassInfo;
          if (!info.fullFrame && producer.fullFrame) {
            let crop = crops.get(p.index);
            if (crop === undefined) {
              let cropMargin = 0;
              for (const c of producer.consumers) {
                const consumer = ctx.infos[c] as PassInfo;
                if (rendering.has(c) && !consumer.fullFrame) cropMargin = Math.max(cropMargin, consumer.inputMargin);
              }
              crop = this.#cropFullFrame(avail.get(p.index) as PooledTarget, producer.format, tileX, tileY, cropMargin);
              crops.set(p.index, crop);
              owned.add(crop);
            }
            inputs.set(p.port, crop.texture);
          } else {
            inputs.set(p.port, (avail.get(p.index) as PooledTarget).texture);
          }
        }

        let target: PooledTarget;
        if (info.fullFrame) {
          const { width, height } = plan.canvas;
          target = this.#pool.acquire(info.format, width, height);
          owned.add(target);
          this.#executePass(info, inputs, target, { x: 0, y: 0, width, height }, plan.canvas);
          if (info.fullFrameBoundary && !this.#fullFrame.has(info.key)) {
            owned.delete(target);
            this.#pool.pin(target);
            this.#fullFrame.set(info.key, target);
          }
        } else {
          const m = info.meta.pingPong ? info.inputMargin : info.margin;
          const size = S + 2 * m;
          target = this.#pool.acquire(info.format, size, size);
          owned.add(target);
          this.#executePass(info, inputs, target, { x: tileX * S - m, y: tileY * S - m, width: size, height: size }, plan.canvas);
          if (i === ctx.out || this.#tileCacheable(info)) {
            if (size === S) {
              owned.delete(target);
              this.#pool.pin(target);
              pending.push({ info, target });
            } else {
              const interiorTarget = this.#pool.acquire(info.format, S, S);
              this.#copyRegion(target, m, m, interiorTarget, 0, 0, S, S, false);
              this.#pool.pin(interiorTarget);
              pending.push({ info, target: interiorTarget });
            }
          }
        }
        avail.set(i, target);

        for (const p of new Set(info.producers.map((r) => r.index))) {
          if (lastUse.get(p) !== i) continue;
          const crop = crops.get(p);
          if (crop !== undefined) {
            owned.delete(crop);
            crops.delete(p);
            this.#pool.release(crop);
          }
          const t = avail.get(p);
          if (t !== undefined && owned.has(t)) {
            owned.delete(t);
            this.#pool.release(t);
          }
        }
      }

      if (outInfo.fullFrame) {
        const interiorTarget = this.#cropFullFrame(avail.get(ctx.out) as PooledTarget, outInfo.format, tileX, tileY, 0);
        this.#pool.pin(interiorTarget);
        pending.push({ info: outInfo, target: interiorTarget });
      }

      // Insert at the very end (OUTPUT last), so evictions only recycle textures this job no longer reads.
      const outEntry = pending.find((e) => e.info.index === ctx.out) as { info: PassInfo; target: PooledTarget };
      for (const entry of pending) {
        if (entry !== outEntry) this.#cache.set(entry.info.key, tileX, tileY, entry.target);
      }
      this.#cache.set(outInfo.key, tileX, tileY, outEntry.target);
      committed = true;
      return { ...base, target: outEntry.target, fromCache: false, draws: this.#draws - drawsBefore };
    } finally {
      if (!committed) for (const entry of pending) this.#pool.unpin(entry.target);
      for (const target of owned) this.#pool.release(target);
      this.#endFrame();
    }
  }

  /**
   * Render only the tiles whose `OUTPUT` interior intersects the dilated
   * dirty region: `edits` maps node ids to edited rectangles (in each node's
   * input space, canvas pixels, lower-left origin), propagated forward with
   * `propagateDirtyRegions`.
   */
  renderDirtyTiles(plan: ExecutionPlan, edits: ReadonlyMap<string, Rect> | Readonly<Record<string, Rect>>): TileResult[] {
    this.#assertUsable();
    const ctx = this.#context(plan);
    const dirty = propagateDirtyRegions(plan.passes, edits, plan.canvas);
    const outRect = dirty.get((ctx.infos[ctx.out] as PassInfo).pass.node) ?? EMPTY_RECT;
    return tilesIntersecting(outRect, plan.canvas, this.#tileSize).map((t) => this.renderTile(plan, t.tileX, t.tileY));
  }

  /**
   * Read back a target (or a sub-rectangle in texel coordinates, lower-left
   * origin): `RGBA16F` as `Float32Array`, `RGBA8` and `R8` as `Uint8Array`,
   * always 4 channels per pixel, bottom row first.
   */
  readPixels(target: PooledTarget, rect?: Rect): Uint8Array | Float32Array {
    this.#assertUsable();
    const r = rect ?? { x: 0, y: 0, width: target.width, height: target.height };
    if (
      ![r.x, r.y, r.width, r.height].every(Number.isInteger) ||
      r.x < 0 ||
      r.y < 0 ||
      r.width < 1 ||
      r.height < 1 ||
      r.x + r.width > target.width ||
      r.y + r.height > target.height
    ) {
      throw new RangeError(`InkGraphRenderer: readPixels rect ${JSON.stringify(r)} is outside the ${target.width}x${target.height} target`);
    }
    const gl = this.#gl;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, target.framebuffer);
    try {
      if (target.format === "RGBA16F") {
        const out = new Float32Array(r.width * r.height * 4);
        gl.readPixels(r.x, r.y, r.width, r.height, gl.RGBA, gl.FLOAT, out);
        return out;
      }
      const out = new Uint8Array(r.width * r.height * 4);
      gl.readPixels(r.x, r.y, r.width, r.height, gl.RGBA, gl.UNSIGNED_BYTE, out);
      return out;
    } finally {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    }
  }

  // --- Context loss -----------------------------------------------------------

  /**
   * Drop every GPU object without touching GL (the handles are already dead):
   * tile cache, full-frame barriers, pool, programs, resource textures, VAO.
   * Resource pixels are kept for re-upload. Rendering throws until
   * `handleContextRestored`.
   */
  handleContextLost(): void {
    if (this.#lost || this.#disposed) return;
    this.#lost = true;
    this.#teardown(true);
  }

  /** Recreate the GPU state and re-upload retained resources. */
  handleContextRestored(): void {
    if (!this.#lost || this.#disposed) return;
    this.#createGpuState();
    this.#lost = false;
    for (const record of this.#resources.values()) {
      if (record.source === null) continue;
      try {
        this.#uploadResource(record, record.source);
      } catch {
        record.texture = null; // stays in pendingUpload; setImageResource again to fix
      }
    }
  }

  // --- Stats and teardown -----------------------------------------------------

  getStats(): RendererStats {
    let bytes = 0;
    const pendingUpload: string[] = [];
    for (const r of this.#resources.values()) {
      if (r.texture === null) pendingUpload.push(r.uri);
      else bytes += r.width * r.height * 4;
    }
    return {
      pool: this.#pool.getStats(),
      cache: this.#cache.getStats(),
      programs: this.#programs.getStats(),
      resources: { count: this.#resources.size, bytes, pendingUpload: pendingUpload.sort() },
      contextLost: this.#lost,
      fullFrameCount: this.#fullFrame.size,
      draws: this.#draws,
    };
  }

  /** Remove listeners and delete every GL object the renderer created. Idempotent. */
  dispose(): void {
    if (this.#disposed) return;
    if (this.#canvas !== undefined) {
      this.#canvas.removeEventListener("webglcontextlost", this.#onLost);
      this.#canvas.removeEventListener("webglcontextrestored", this.#onRestored);
    }
    this.#teardown(this.#lost);
    this.#resources.clear();
    this.#disposed = true;
  }

  // -------------------------------------------------------------------------
  // Internals
  // -------------------------------------------------------------------------

  #assertNotDisposed(): void {
    if (this.#disposed) throw new Error("InkGraphRenderer: used after dispose()");
  }

  #assertUsable(): void {
    this.#assertNotDisposed();
    if (this.#lost || this.#gl.isContextLost()) throw new Error(LOST_MESSAGE);
  }

  #context(plan: ExecutionPlan): PlanContext {
    let ctx = this.#contexts.get(plan);
    if (ctx === undefined) {
      ctx = analyzePlan(plan, this.#tileSize);
      this.#contexts.set(plan, ctx);
    }
    return ctx;
  }

  #tileCacheable(info: PassInfo): boolean {
    return !info.fullFrame && info.checkpoint && info.margin === 0;
  }

  #createGpuState(): void {
    const gl = this.#gl;
    const vao = gl.createVertexArray() as WebGLVertexArrayObject | null;
    if (vao === null) throw new Error("InkGraphRenderer: createVertexArray failed (is the WebGL context lost?)");
    this.#vao = vao;
    this.#pool = new FboPool(gl, { onFallbackWarning: (message) => this.#warnFloat(message) });
    this.#programs = new ProgramCache(gl, this.#shaders);
    const cacheOptions = {
      onEvict: (entry: { target: PooledTarget }) => this.#pool.unpin(entry.target),
      ...(this.#maxTileCacheBytes === undefined ? {} : { maxBytes: this.#maxTileCacheBytes }),
    };
    this.#cache = new LruTileCache(cacheOptions);
  }

  #teardown(contextLost: boolean): void {
    const gl = this.#gl;
    const callGl = !contextLost;
    this.#lastFrame = undefined;
    // Unpinning is bookkeeping only; the pool deletes (or forgets) everything next.
    for (const target of this.#fullFrame.values()) this.#pool.unpin(target);
    this.#fullFrame.clear();
    this.#cache.clear();
    this.#pool.dispose({ contextLost });
    this.#programs.dispose({ contextLost });
    for (const record of this.#resources.values()) {
      if (callGl && record.texture !== null) gl.deleteTexture(record.texture);
      record.texture = null;
    }
    if (this.#vao !== null) {
      if (callGl) {
        gl.bindVertexArray(null);
        gl.deleteVertexArray(this.#vao);
      }
      this.#vao = null;
    }
  }

  #warnFloat(message: string): void {
    if (this.#floatWarned) return;
    this.#floatWarned = true;
    this.#onFloatFallback(message);
  }

  #invalidateCaches(): void {
    if (this.#lost) return; // already empty
    for (const target of this.#fullFrame.values()) this.#pool.unpin(target);
    this.#fullFrame.clear();
    this.#cache.clear();
  }

  #pruneFullFrame(ctx: PlanContext): void {
    for (const [key, target] of this.#fullFrame) {
      if (!ctx.fullFrameBoundaryKeys.has(key)) {
        this.#pool.unpin(target);
        this.#fullFrame.delete(key);
      }
    }
  }

  #uploadResource(record: ResourceRecord, image: ImageResourceData): void {
    const gl = this.#gl;
    const texture = gl.createTexture() as WebGLTexture | null;
    if (texture === null) throw new Error("InkGraphRenderer: createTexture failed (is the WebGL context lost?)");
    try {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, texture);
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
      gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
      gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, record.width, record.height);
      if (isRawImage(image)) {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, record.width, record.height, gl.RGBA, gl.UNSIGNED_BYTE, image.data);
      } else {
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, gl.RGBA, gl.UNSIGNED_BYTE, image);
      }
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.bindTexture(gl.TEXTURE_2D, null);
    } catch (error) {
      gl.bindTexture(gl.TEXTURE_2D, null);
      gl.deleteTexture(texture);
      throw error;
    }
    record.texture = texture;
  }

  #deleteResourceTexture(record: ResourceRecord): void {
    if (record.texture !== null && !this.#lost) this.#gl.deleteTexture(record.texture);
    record.texture = null;
  }

  #resourceTexture(info: PassInfo, key: string): WebGLTexture {
    const uri = info.pass.resources?.[key];
    const record = uri === undefined ? undefined : this.#resources.get(uri);
    if (record?.texture == null) {
      throw new Error(
        `InkGraphRenderer: image resource ${JSON.stringify(uri)} (pass ${info.pass.node}, resource "${key}") ${record === undefined ? "has not been set; call setImageResource first" : "is not uploaded"}`,
      );
    }
    return record.texture;
  }

  /** Reset state that would change what a fullscreen draw writes. */
  #beginFrame(): void {
    const gl = this.#gl;
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.STENCIL_TEST);
    gl.disable(gl.SCISSOR_TEST);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(this.#vao);
  }

  #endFrame(): void {
    const gl = this.#gl;
    if (this.#lost) return;
    gl.bindVertexArray(null);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  }

  #executePass(info: PassInfo, inputs: ReadonlyMap<string, WebGLTexture>, output: PooledTarget, rect: Rect, canvas: CanvasSize): void {
    const compiled = this.#programs.getProgram(info.pass.kernel);
    if (!info.meta.pingPong) {
      this.#draw(compiled, info, inputs, output, rect, canvas);
      return;
    }
    const port = (info.meta.inputs[0] as { port: string }).port;
    runPingPong({
      iterations: info.iterations,
      source: inputs.get(port) as WebGLTexture,
      output,
      pool: this.#pool,
      drawStep: (step) => {
        const stepInputs = new Map(inputs);
        stepInputs.set(port, step.read);
        this.#draw(compiled, info, stepInputs, step.write, rect, canvas);
      },
    });
  }

  #draw(
    compiled: CompiledProgram,
    info: PassInfo,
    inputs: ReadonlyMap<string, WebGLTexture>,
    target: PooledTarget,
    rect: Rect,
    canvas: CanvasSize,
  ): void {
    const gl = this.#gl;
    if (target.width !== rect.width || target.height !== rect.height) {
      throw new Error(`InkGraphRenderer: internal error: ${info.pass.node} target is ${target.width}x${target.height}, render rect ${rect.width}x${rect.height}`);
    }
    const { width, height } = canvas;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target.framebuffer);
    gl.viewport(0, 0, rect.width, rect.height);
    this.#programs.uploadUniforms(
      compiled,
      info.meta,
      { u_canvasSize: [width, height], u_tileOrigin: [rect.x, rect.y], u_tileSize: [rect.width, rect.height] },
      info.pass.uniforms,
    );
    for (const t of compiled.textureUnits) {
      const texture = t.kind === "input" ? inputs.get(t.key) : this.#resourceTexture(info, t.key);
      if (texture === undefined) throw new Error(`InkGraphRenderer: internal error: no texture for ${info.pass.node}.${t.key}`);
      gl.activeTexture(gl.TEXTURE0 + t.unit);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    this.#draws += 1;
    // Unbind so a recycled texture can never be both sampled and attached later.
    for (const t of compiled.textureUnits) {
      gl.activeTexture(gl.TEXTURE0 + t.unit);
      gl.bindTexture(gl.TEXTURE_2D, null);
    }
    gl.activeTexture(gl.TEXTURE0);
  }

  /**
   * Copy a `size x size` window of a full-frame texture, centered on tile
   * `(tileX, tileY)` with `margin` on every side, into a new pooled target.
   * Texels outside the canvas are cleared to zero (kernels never read them).
   */
  #cropFullFrame(source: PooledTarget, format: GlTextureFormat, tileX: number, tileY: number, margin: number): PooledTarget {
    const S = this.#tileSize;
    const size = S + 2 * margin;
    const x0 = tileX * S - margin;
    const y0 = tileY * S - margin;
    const target = this.#pool.acquire(format, size, size);
    const sx0 = Math.max(0, x0);
    const sy0 = Math.max(0, y0);
    const sx1 = Math.min(source.width, x0 + size);
    const sy1 = Math.min(source.height, y0 + size);
    const clear = sx0 !== x0 || sy0 !== y0 || sx1 !== x0 + size || sy1 !== y0 + size;
    this.#copyRegion(source, sx0, sy0, target, sx0 - x0, sy0 - y0, sx1 - sx0, sy1 - sy0, clear);
    return target;
  }

  /** Exact (NEAREST, unscaled) framebuffer blit of a `w x h` region. */
  #copyRegion(source: PooledTarget, sx: number, sy: number, dest: PooledTarget, dx: number, dy: number, w: number, h: number, clear: boolean): void {
    const gl = this.#gl;
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, dest.framebuffer);
    if (clear) {
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT);
    }
    if (w > 0 && h > 0) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, source.framebuffer);
      gl.blitFramebuffer(sx, sy, sx + w, sy + h, dx, dy, dx + w, dy + h, gl.COLOR_BUFFER_BIT, gl.NEAREST);
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
    }
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
  }

  #blitToScreen(target: PooledTarget): void {
    const gl = this.#gl;
    const dw = gl.drawingBufferWidth;
    const dh = gl.drawingBufferHeight;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, target.framebuffer);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
    const exact = dw === target.width && dh === target.height;
    gl.blitFramebuffer(0, 0, target.width, target.height, 0, 0, dw, dh, gl.COLOR_BUFFER_BIT, exact ? gl.NEAREST : gl.LINEAR);
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
  }
}
