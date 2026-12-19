/**
 * Pooled render targets and FBO resource aliasing (docs/architecture.md,
 * sections 5.1 and 5.2).
 *
 * - Every texture is immutable storage (`texStorage2D`, one mip level) with
 *   `LINEAR` filtering and `CLAMP_TO_EDGE` wrapping. Linear filtering of
 *   `RGBA16F` and `R8` is core in WebGL2 (no `OES_texture_float_linear`; the
 *   runtime never uses 32-bit float textures).
 * - `RGBA16F` is only color-renderable with `EXT_color_buffer_float`. Without
 *   it the pool hands out `RGBA8` instead and warns once.
 * - Each pooled texture keeps one framebuffer attached for its whole life;
 *   re-attaching to a shared FBO every pass is the slow path on most drivers.
 * - Targets are pooled by `(format, width, height)` and reused as soon as
 *   they are released. Pinned targets (owned by the tile cache) are out of
 *   the pool until unpinned.
 *
 * Browser-safe: no DOM globals are referenced at runtime (GL enums are read
 * from the context), no Node APIs.
 */
import type { LivenessInterval } from "./liveness.js";

/** Texture formats the runtime allocates. */
export type GlTextureFormat = "RGBA16F" | "RGBA8" | "R8";

/** Bytes per pixel of each format. */
export const BYTES_PER_PIXEL: Readonly<Record<GlTextureFormat, number>> = Object.freeze({
  RGBA16F: 8,
  RGBA8: 4,
  R8: 1,
});

/** A pooled texture with its permanently attached framebuffer. */
export interface PooledTarget {
  /** Pool-unique id, assigned in allocation order starting at 1. */
  readonly id: number;
  readonly texture: WebGLTexture;
  readonly framebuffer: WebGLFramebuffer;
  /** The format actually allocated (`RGBA8` for an `RGBA16F` request under the float fallback). */
  readonly format: GlTextureFormat;
  readonly width: number;
  readonly height: number;
  /** GPU memory of the texture: `width * height * BYTES_PER_PIXEL[format]`. */
  readonly bytes: number;
  /** True while the target is owned by a long-lived holder (the tile cache) and out of the aliasing pool. */
  readonly pinned: boolean;
}

/** Snapshot of pool counters. */
export interface FboPoolStats {
  /** Targets currently allocated on the GPU (free + in use + pinned). */
  readonly allocatedCount: number;
  /** Allocated targets waiting in the free lists. */
  readonly freeCount: number;
  /** Targets acquired and not yet released or pinned. */
  readonly inUseCount: number;
  /** Targets pinned out of the pool. */
  readonly pinnedCount: number;
  /** Highest number of simultaneously non-free targets (in use + pinned) seen so far. */
  readonly peakInUseCount: number;
  /** GPU bytes of every allocated target. */
  readonly totalBytes: number;
  /** Highest `totalBytes` seen so far. */
  readonly peakBytes: number;
  /** Number of `acquire` calls served from a free list instead of a new allocation. */
  readonly reuseCount: number;
  /** True when `EXT_color_buffer_float` is unavailable and `RGBA16F` requests get `RGBA8`. */
  readonly usingFloatFallback: boolean;
}

export interface FboPoolOptions {
  /**
   * Called at most once, the first time an `RGBA16F` request is downgraded
   * to `RGBA8` because `EXT_color_buffer_float` is unavailable.
   */
  readonly onFallbackWarning?: (message: string) => void;
}

export interface FboPoolDisposeOptions {
  /**
   * The context is lost: every GL handle is already dead, so the pool only
   * clears its tables and makes no `delete*` calls.
   */
  readonly contextLost?: boolean;
}

/** Bytes of a `width x height` texture in `format`. Throws on non-positive or non-integer sizes. */
export function bytesForTexture(format: GlTextureFormat, width: number, height: number): number {
  assertSize(width, height);
  return width * height * BYTES_PER_PIXEL[format];
}

function assertSize(width: number, height: number): void {
  if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
    throw new RangeError(`texture size must be positive integers, got ${width}x${height}`);
  }
}

function poolKey(format: GlTextureFormat, width: number, height: number): string {
  return `${format}:${width}x${height}`;
}

type TargetState = "free" | "inUse" | "pinned";

/** Internal mutable record behind a `PooledTarget`. */
interface TargetRecord {
  readonly target: { -readonly [K in keyof PooledTarget]: PooledTarget[K] };
  readonly key: string;
  state: TargetState;
}

const FALLBACK_WARNING =
  "INKGRAPH: EXT_color_buffer_float is unavailable; rendering rgba passes into RGBA8 instead of RGBA16F (expect banding).";

/**
 * A pool of render targets keyed by `(format, width, height)`.
 *
 * Lifecycle of a target: `acquire` → in use → `release` → free (reusable),
 * or `acquire` → `pin` → pinned → `unpin` → free. Misuse (releasing twice,
 * releasing a pinned target, pinning a free one, using a target from another
 * pool) throws immediately so aliasing bugs surface at the call site instead
 * of as corrupted pixels.
 *
 * The pool leaves `TEXTURE_2D` and `FRAMEBUFFER` unbound after allocating.
 */
export class FboPool {
  readonly #gl: WebGL2RenderingContext;
  readonly #onFallbackWarning: ((message: string) => void) | undefined;
  readonly #floatRenderable: boolean;
  readonly #records = new Map<PooledTarget, TargetRecord>();
  /** Free targets per pool key; acquire pops the most recently released (LIFO keeps hot textures hot). */
  readonly #free = new Map<string, TargetRecord[]>();
  #nextId = 1;
  #warned = false;
  #disposed = false;
  #totalBytes = 0;
  #peakBytes = 0;
  #inUse = 0;
  #pinned = 0;
  #peakInUse = 0;
  #reuseCount = 0;

  constructor(gl: WebGL2RenderingContext, options: FboPoolOptions = {}) {
    this.#gl = gl;
    this.#onFallbackWarning = options.onFallbackWarning;
    // Enabling the extension is what makes RGBA16F color-renderable; checked once.
    this.#floatRenderable = gl.getExtension("EXT_color_buffer_float") !== null;
  }

  /** True when `RGBA16F` requests are served as `RGBA8`. */
  get usingFloatFallback(): boolean {
    return !this.#floatRenderable;
  }

  /** The format an acquire of `format` actually allocates. Does not warn. */
  resolveFormat(format: GlTextureFormat): GlTextureFormat {
    return format === "RGBA16F" && !this.#floatRenderable ? "RGBA8" : format;
  }

  /** Get a target of the given format and size, reusing a free one if possible. */
  acquire(format: GlTextureFormat, width: number, height: number): PooledTarget {
    this.#assertLive();
    assertSize(width, height);
    const resolved = this.resolveFormat(format);
    if (resolved !== format) this.#warnFallback();

    const key = poolKey(resolved, width, height);
    const free = this.#free.get(key);
    let record = free?.pop();
    if (record !== undefined) {
      this.#reuseCount += 1;
    } else {
      record = this.#allocate(resolved, width, height, key);
    }
    record.state = "inUse";
    this.#inUse += 1;
    this.#peakInUse = Math.max(this.#peakInUse, this.#inUse + this.#pinned);
    return record.target;
  }

  /** Return an in-use target to its free list. Throws on double release or on a pinned target. */
  release(target: PooledTarget): void {
    const record = this.#recordOf(target, "release");
    if (record.state === "free") throw new Error(`FboPool: target ${target.id} released twice`);
    if (record.state === "pinned") throw new Error(`FboPool: target ${target.id} is pinned; unpin it instead of releasing it`);
    this.#inUse -= 1;
    this.#pushFree(record);
  }

  /** Take an in-use target out of the aliasing pool until `unpin` (section 5.2). */
  pin(target: PooledTarget): void {
    const record = this.#recordOf(target, "pin");
    if (record.state !== "inUse") throw new Error(`FboPool: only an acquired target can be pinned (target ${target.id} is ${record.state})`);
    record.state = "pinned";
    record.target.pinned = true;
    this.#inUse -= 1;
    this.#pinned += 1;
  }

  /** Unpin a pinned target and return it to the free list for reuse. */
  unpin(target: PooledTarget): void {
    const record = this.#recordOf(target, "unpin");
    if (record.state !== "pinned") throw new Error(`FboPool: target ${target.id} is not pinned`);
    record.target.pinned = false;
    this.#pinned -= 1;
    this.#pushFree(record);
  }

  /** True if `target` was allocated by this pool and not yet deleted. */
  owns(target: PooledTarget): boolean {
    return this.#records.has(target);
  }

  /** Delete every free target from the GPU. In-use and pinned targets are untouched. Returns bytes freed. */
  trim(): number {
    this.#assertLive();
    let freed = 0;
    for (const list of this.#free.values()) {
      for (const record of list) {
        freed += record.target.bytes;
        this.#delete(record, true);
      }
    }
    this.#free.clear();
    return freed;
  }

  getStats(): FboPoolStats {
    let freeCount = 0;
    for (const list of this.#free.values()) freeCount += list.length;
    return {
      allocatedCount: this.#records.size,
      freeCount,
      inUseCount: this.#inUse,
      pinnedCount: this.#pinned,
      peakInUseCount: this.#peakInUse,
      totalBytes: this.#totalBytes,
      peakBytes: this.#peakBytes,
      reuseCount: this.#reuseCount,
      usingFloatFallback: this.usingFloatFallback,
    };
  }

  /**
   * Delete every allocated framebuffer and texture (free, in use and pinned)
   * and clear the pool. With `{ contextLost: true }` no GL calls are made.
   * The pool cannot be used afterwards; calling `dispose` again is a no-op.
   */
  dispose(options: FboPoolDisposeOptions = {}): void {
    if (this.#disposed) return;
    const callGl = options.contextLost !== true;
    for (const record of [...this.#records.values()]) this.#delete(record, callGl);
    this.#free.clear();
    this.#inUse = 0;
    this.#pinned = 0;
    this.#disposed = true;
  }

  get disposed(): boolean {
    return this.#disposed;
  }

  // -------------------------------------------------------------------------

  #assertLive(): void {
    if (this.#disposed) throw new Error("FboPool: used after dispose()");
  }

  #recordOf(target: PooledTarget, op: string): TargetRecord {
    this.#assertLive();
    const record = this.#records.get(target);
    if (record === undefined) throw new Error(`FboPool: cannot ${op} target ${target.id}: it does not belong to this pool`);
    return record;
  }

  #pushFree(record: TargetRecord): void {
    record.state = "free";
    let list = this.#free.get(record.key);
    if (list === undefined) {
      list = [];
      this.#free.set(record.key, list);
    }
    list.push(record);
  }

  #warnFallback(): void {
    if (this.#warned) return;
    this.#warned = true;
    this.#onFallbackWarning?.(FALLBACK_WARNING);
  }

  #internalFormat(format: GlTextureFormat): GLenum {
    const gl = this.#gl;
    switch (format) {
      case "RGBA16F":
        return gl.RGBA16F;
      case "RGBA8":
        return gl.RGBA8;
      case "R8":
        return gl.R8;
    }
  }

  #allocate(format: GlTextureFormat, width: number, height: number, key: string): TargetRecord {
    const gl = this.#gl;
    // DOM typings say non-null, but both return null on a lost context.
    const texture = gl.createTexture() as WebGLTexture | null;
    if (texture === null) throw new Error("FboPool: createTexture failed (is the WebGL context lost?)");
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texStorage2D(gl.TEXTURE_2D, 1, this.#internalFormat(format), width, height);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.bindTexture(gl.TEXTURE_2D, null);

    const framebuffer = gl.createFramebuffer() as WebGLFramebuffer | null;
    if (framebuffer === null) {
      gl.deleteTexture(texture);
      throw new Error("FboPool: createFramebuffer failed (is the WebGL context lost?)");
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) {
      gl.deleteFramebuffer(framebuffer);
      gl.deleteTexture(texture);
      throw new Error(`FboPool: framebuffer for ${format} ${width}x${height} is incomplete (status 0x${status.toString(16)})`);
    }

    const bytes = bytesForTexture(format, width, height);
    const record: TargetRecord = {
      target: { id: this.#nextId, texture, framebuffer, format, width, height, bytes, pinned: false },
      key,
      state: "free",
    };
    this.#nextId += 1;
    this.#records.set(record.target, record);
    this.#totalBytes += bytes;
    this.#peakBytes = Math.max(this.#peakBytes, this.#totalBytes);
    return record;
  }

  #delete(record: TargetRecord, callGl: boolean): void {
    if (callGl) {
      this.#gl.deleteFramebuffer(record.target.framebuffer);
      this.#gl.deleteTexture(record.target.texture);
    }
    this.#records.delete(record.target);
    this.#totalBytes -= record.target.bytes;
  }
}

// ---------------------------------------------------------------------------
// Linear-scan aliasing (section 5.2)
// ---------------------------------------------------------------------------

/** Physical texture shape for one pass output. */
export interface TargetSpec {
  readonly format: GlTextureFormat;
  readonly width: number;
  readonly height: number;
}

/** One physical texture in an aliasing assignment, and the outputs it holds in turn. */
export interface AliasSlot extends TargetSpec {
  /** Slot index, in creation order starting at 0. */
  readonly id: number;
  /** Node ids assigned to this slot, in the order they occupy it. */
  readonly nodes: readonly string[];
  /** True for a dedicated slot that is never reused (see `retain`). */
  readonly retained: boolean;
}

export interface AliasAssignment {
  /** Node id -> slot id. Nodes whose spec function returned `null` are absent. */
  readonly slotOf: ReadonlyMap<string, number>;
  readonly slots: readonly AliasSlot[];
  /** Number of physical textures needed, per pool key `"<format>:<width>x<height>"`. */
  readonly slotsPerPool: ReadonlyMap<string, number>;
}

export interface AssignAliasedTargetsOptions {
  /**
   * Outputs that must outlive the plan (checkpoints pinned by the tile
   * cache). Each gets a dedicated slot that is never handed to another
   * output.
   */
  readonly retain?: ReadonlySet<string>;
}

/**
 * Assign every pass output to a physical texture slot with a linear-scan
 * allocator: process intervals by start pass; before each, return the slots
 * of outputs that are dead (`endPass < startPass`) to their pool; take the
 * lowest-numbered free slot with a matching `(format, width, height)`, or
 * open a new one.
 *
 * An output read by pass `k` is still live *during* pass `k`, so it is never
 * the write target of pass `k` (that would be a feedback loop). Within each
 * pool the slot count equals the maximum number of overlapping intervals,
 * which is optimal for interval graphs.
 *
 * `specFn` returns the texture shape of an output, or `null` to leave it out
 * (for example a pass whose output comes from the tile cache).
 */
export function assignAliasedTargets(
  intervals: readonly LivenessInterval[],
  specFn: (interval: LivenessInterval) => TargetSpec | null,
  options: AssignAliasedTargetsOptions = {},
): AliasAssignment {
  const retain = options.retain ?? new Set<string>();
  const ordered = [...intervals].sort((a, b) =>
    a.startPass !== b.startPass ? a.startPass - b.startPass : a.node < b.node ? -1 : a.node > b.node ? 1 : 0,
  );

  interface MutableSlot extends TargetSpec {
    id: number;
    nodes: string[];
    retained: boolean;
  }
  const slots: MutableSlot[] = [];
  const slotOf = new Map<string, number>();
  const free = new Map<string, number[]>(); // pool key -> free slot ids (kept sorted ascending)
  const active: { endPass: number; slot: MutableSlot; key: string }[] = [];
  const perPool = new Map<string, number>();

  for (const interval of ordered) {
    if (interval.endPass < interval.startPass) {
      throw new RangeError(`interval for ${interval.node} ends (${interval.endPass}) before it starts (${interval.startPass})`);
    }
    // Expire outputs whose last reader ran before this pass.
    for (let i = active.length - 1; i >= 0; i -= 1) {
      const entry = active[i] as (typeof active)[number];
      if (entry.endPass < interval.startPass) {
        active.splice(i, 1);
        const list = free.get(entry.key) ?? [];
        list.push(entry.slot.id);
        list.sort((x, y) => x - y);
        free.set(entry.key, list);
      }
    }

    const spec = specFn(interval);
    if (spec === null) continue;
    assertSize(spec.width, spec.height);
    const key = poolKey(spec.format, spec.width, spec.height);
    const retained = retain.has(interval.node);

    let slot: MutableSlot;
    const reusable = retained ? undefined : free.get(key)?.shift();
    if (reusable !== undefined) {
      slot = slots[reusable] as MutableSlot;
    } else {
      slot = { id: slots.length, format: spec.format, width: spec.width, height: spec.height, nodes: [], retained };
      slots.push(slot);
      perPool.set(key, (perPool.get(key) ?? 0) + 1);
    }
    slot.nodes.push(interval.node);
    slotOf.set(interval.node, slot.id);
    if (!retained) active.push({ endPass: interval.endPass, slot, key });
  }

  return {
    slotOf,
    slots: slots.map((s) => Object.freeze({ ...s, nodes: Object.freeze([...s.nodes]) })),
    slotsPerPool: perPool,
  };
}
