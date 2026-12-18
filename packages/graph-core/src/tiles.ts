/**
 * Tile geometry for incremental evaluation (docs/architecture.md, section 4.2):
 * the backward required-margin pass, forward dirty-region dilation, and the
 * deterministic tile grid.
 *
 * All rectangles are integer pixel rectangles in canvas coordinates, half-open
 * on the right and bottom: `{ x, y, width, height }` covers columns
 * `x .. x + width - 1` and rows `y .. y + height - 1`. A rectangle with zero
 * width or height is empty; every function here returns empty rectangles in
 * the normalized form {@link EMPTY_RECT}.
 *
 * Pure TypeScript: no DOM, no Node APIs.
 */
import type { ExecutionPass } from "./schema.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

/** An integer pixel rectangle in canvas coordinates (half-open). */
export interface Rect {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** Canvas dimensions in pixels. Structurally compatible with the schema's `Canvas`. */
export interface CanvasSize {
  readonly width: number;
  readonly height: number;
}

/** A tile's position in the tile grid (column `tileX`, row `tileY`). */
export interface TileCoord {
  readonly tileX: number;
  readonly tileY: number;
}

/** One tile to render: the interior it owns plus the margin-grown rectangle it must render. */
export interface TileRequest extends TileCoord {
  /** The pixels this tile owns. Interiors of a grid never overlap and cover the canvas exactly. */
  readonly interior: Rect;
  /** `interior` grown by `margin` on every side, clamped to the canvas. */
  readonly render: Rect;
  /** Margin in pixels the render rectangle was grown by (before clamping). */
  readonly margin: number;
}

/** The part of a pass the tile planner needs. Any {@link ExecutionPass} satisfies it. */
export type TilePass = Pick<ExecutionPass, "node" | "inputs" | "radius">;

/** Result of {@link computeRequiredMargins} for one pass. */
export interface RequiredMargin {
  /**
   * m_out(n): how far beyond a tile's interior this node's output must be
   * rendered so that every downstream consumer can produce its own tile.
   * `null` when the node is evaluated full-frame.
   */
  readonly margin: number | null;
  /** True when the node must be evaluated over the whole canvas instead of per tile. */
  readonly fullFrame: boolean;
}

/** Tile edge length in pixels (section 5.4). */
export const DEFAULT_TILE_SIZE = 256;

/** The normalized empty rectangle. */
export const EMPTY_RECT: Rect = Object.freeze({ x: 0, y: 0, width: 0, height: 0 });

// ---------------------------------------------------------------------------
// Validation helpers (programmer errors: these throw)
// ---------------------------------------------------------------------------

function assertNonNegativeInt(value: number, what: string): void {
  if (!Number.isInteger(value) || value < 0) {
    throw new RangeError(`${what} must be a non-negative integer, got ${value}`);
  }
}

function assertPositiveInt(value: number, what: string): void {
  if (!Number.isInteger(value) || value < 1) {
    throw new RangeError(`${what} must be a positive integer, got ${value}`);
  }
}

function assertCanvas(canvas: CanvasSize): void {
  assertPositiveInt(canvas.width, "canvas.width");
  assertPositiveInt(canvas.height, "canvas.height");
}

function assertRect(rect: Rect, what: string): void {
  if (![rect.x, rect.y, rect.width, rect.height].every(Number.isInteger)) {
    throw new RangeError(`${what} must have integer coordinates, got ${JSON.stringify(rect)}`);
  }
  if (rect.width < 0 || rect.height < 0) {
    throw new RangeError(`${what} must have a non-negative size, got ${JSON.stringify(rect)}`);
  }
}

/** Validate a tile size: a positive integer. Throws `RangeError` otherwise. */
export function assertTileSize(tileSize: number): void {
  assertPositiveInt(tileSize, "tileSize");
}

// ---------------------------------------------------------------------------
// Rectangle algebra
// ---------------------------------------------------------------------------

export function isEmptyRect(rect: Rect): boolean {
  return rect.width <= 0 || rect.height <= 0;
}

/** Build a rectangle from edges `[x0, x1) x [y0, y1)`, normalizing empty results. */
function fromEdges(x0: number, y0: number, x1: number, y1: number): Rect {
  return x1 <= x0 || y1 <= y0 ? EMPTY_RECT : { x: x0, y: y0, width: x1 - x0, height: y1 - y0 };
}

/** The whole canvas as a rectangle. */
export function canvasRect(canvas: CanvasSize): Rect {
  assertCanvas(canvas);
  return { x: 0, y: 0, width: canvas.width, height: canvas.height };
}

/** Intersection of `rect` with the canvas. */
export function clampRect(rect: Rect, canvas: CanvasSize): Rect {
  assertCanvas(canvas);
  assertRect(rect, "rect");
  if (isEmptyRect(rect)) return EMPTY_RECT;
  return fromEdges(
    Math.max(0, rect.x),
    Math.max(0, rect.y),
    Math.min(canvas.width, rect.x + rect.width),
    Math.min(canvas.height, rect.y + rect.height),
  );
}

/** Bounding box of two rectangles. The empty rectangle is the identity. */
export function unionRect(a: Rect, b: Rect): Rect {
  if (isEmptyRect(a)) return isEmptyRect(b) ? EMPTY_RECT : b;
  if (isEmptyRect(b)) return a;
  return fromEdges(
    Math.min(a.x, b.x),
    Math.min(a.y, b.y),
    Math.max(a.x + a.width, b.x + b.width),
    Math.max(a.y + a.height, b.y + b.height),
  );
}

/**
 * Minkowski sum of `rect` with a square of half-width `radius`: grow it by
 * `radius` on all four sides, then clamp to `[0, width] x [0, height]`.
 *
 * - `radius === null` (unbounded kernel) returns the full canvas.
 * - An empty `rect` stays empty for any radius: nothing changed, so nothing
 *   downstream changes either.
 */
export function dilateRect(rect: Rect, radius: number | null, canvas: CanvasSize): Rect {
  assertCanvas(canvas);
  assertRect(rect, "rect");
  if (isEmptyRect(rect)) return EMPTY_RECT;
  if (radius === null) return canvasRect(canvas);
  assertNonNegativeInt(radius, "radius");
  return clampRect(
    { x: rect.x - radius, y: rect.y - radius, width: rect.width + 2 * radius, height: rect.height + 2 * radius },
    canvas,
  );
}

// ---------------------------------------------------------------------------
// Pass graph helpers
// ---------------------------------------------------------------------------

/**
 * Producers of each pass, in the pass's sorted input-port order. Throws if a
 * pass reads a node that is not an earlier pass (the plan is not in
 * topological order, or references a missing pass).
 */
function producersOf(passes: readonly TilePass[]): Map<string, string[]> {
  const seen = new Set<string>();
  const producers = new Map<string, string[]>();
  for (const pass of passes) {
    if (seen.has(pass.node)) throw new Error(`pass ${pass.node} appears more than once`);
    const list: string[] = [];
    for (const port of Object.keys(pass.inputs).sort()) {
      const producer = pass.inputs[port] as string;
      if (!seen.has(producer)) {
        throw new Error(`pass ${pass.node} reads ${producer}.${port}, which is not an earlier pass (passes must be in topological order)`);
      }
      list.push(producer);
    }
    producers.set(pass.node, list);
    seen.add(pass.node);
  }
  return producers;
}

// ---------------------------------------------------------------------------
// Backward pass: required margins
// ---------------------------------------------------------------------------

/**
 * Required output margin of every pass, by a single reverse-topological
 * sweep (O(V + E)):
 *
 *     m_out(sink)  = 0                      (OUTPUT, or any pass nobody reads)
 *     m_in(n)      = m_out(n) + r_n
 *     m_out(n)     = max over consumers c of m_in(c)
 *
 * `passes` must be in topological order, as `ExecutionPlan.passes` is.
 *
 * **Unbounded radius (`radius: null`).** `null` acts as +infinity in the
 * recurrence, with these consequences:
 *
 * - A node with `radius: null` is evaluated full-frame (`fullFrame: true`,
 *   `margin: null`). Its full-frame output then acts as a *tile source*:
 *   downstream consumers read it like any finished texture and keep tiling
 *   with their own finite margins, which are computed from OUTPUT backwards
 *   and never pass through the unbounded node.
 * - Its m_in is unbounded, so every node upstream of it (transitively) also
 *   gets `fullFrame: true, margin: null`: it must produce the whole canvas.
 *   An upstream node that also feeds a tiled branch is still full-frame,
 *   because the max over consumers is unbounded.
 */
export function computeRequiredMargins(passes: readonly TilePass[]): Map<string, RequiredMargin> {
  const producers = producersOf(passes);
  /** Running max of m_in over the consumers seen so far; `null` = unbounded. Absent = no consumers yet. */
  const demanded = new Map<string, number | null>();
  const result = new Map<string, RequiredMargin>();

  for (let i = passes.length - 1; i >= 0; i -= 1) {
    const pass = passes[i] as TilePass;
    // Consumers come later in topological order, so they have all been visited.
    const mOut = demanded.has(pass.node) ? (demanded.get(pass.node) as number | null) : 0;
    if (pass.radius !== null) assertNonNegativeInt(pass.radius, `radius of pass ${pass.node}`);
    const fullFrame = pass.radius === null || mOut === null;
    result.set(pass.node, { margin: fullFrame ? null : mOut, fullFrame });

    const mIn = fullFrame ? null : (mOut as number) + (pass.radius as number);
    for (const producer of producers.get(pass.node) ?? []) {
      const current = demanded.get(producer);
      if (current === undefined) demanded.set(producer, mIn);
      else if (current !== null) demanded.set(producer, mIn === null ? null : Math.max(current, mIn));
    }
  }

  // Report in pass (topological) order.
  return new Map(passes.map((p) => [p.node, result.get(p.node) as RequiredMargin]));
}

// ---------------------------------------------------------------------------
// Forward pass: dirty-region dilation
// ---------------------------------------------------------------------------

/**
 * Propagate edited regions forward through the plan and return, for every
 * pass, the bounding box of output pixels that may have changed
 * ({@link EMPTY_RECT} if none):
 *
 *     R_in(n)  = union of R_out(p) over producers p, plus any local edit of n
 *     R_out(n) = dilateRect(R_in(n), r_n, canvas)
 *
 * A local edit is given in the node's input (sampling) space and is dilated by
 * the node's own radius along with the incoming regions; for a source node
 * (r = 0) that is the same as its output space. A param edit that changes a
 * node's whole output should pass `canvasRect(canvas)`.
 *
 * Edits keyed by a node that has no pass (a pruned node, or a CPU value node
 * whose effect is folded into its consumers' uniforms) are ignored; map value
 * node edits onto the consuming passes instead. `passes` must be in
 * topological order.
 */
export function propagateDirtyRegions(
  passes: readonly TilePass[],
  editedRects: ReadonlyMap<string, Rect> | Readonly<Record<string, Rect>>,
  canvas: CanvasSize,
): Map<string, Rect> {
  assertCanvas(canvas);
  const producers = producersOf(passes);
  const edits: ReadonlyMap<string, Rect> = editedRects instanceof Map ? editedRects : new Map(Object.entries(editedRects));
  const dirty = new Map<string, Rect>();

  for (const pass of passes) {
    let region = EMPTY_RECT;
    for (const producer of producers.get(pass.node) ?? []) {
      region = unionRect(region, dirty.get(producer) ?? EMPTY_RECT);
    }
    const local = edits.get(pass.node);
    if (local !== undefined) region = unionRect(region, clampRect(local, canvas));
    if (pass.radius !== null) assertNonNegativeInt(pass.radius, `radius of pass ${pass.node}`);
    dirty.set(pass.node, dilateRect(region, pass.radius, canvas));
  }
  return dirty;
}

// ---------------------------------------------------------------------------
// Tile grid
// ---------------------------------------------------------------------------

/** Number of tile columns and rows covering the canvas. */
export function tileGridSize(canvas: CanvasSize, tileSize: number = DEFAULT_TILE_SIZE): { readonly columns: number; readonly rows: number } {
  assertCanvas(canvas);
  assertTileSize(tileSize);
  return { columns: Math.ceil(canvas.width / tileSize), rows: Math.ceil(canvas.height / tileSize) };
}

/** The request for one tile: its interior (clipped at the canvas edge) and its margin-grown render rectangle. */
export function tileRequest(coord: TileCoord, canvas: CanvasSize, tileSize: number = DEFAULT_TILE_SIZE, margin = 0): TileRequest {
  const { columns, rows } = tileGridSize(canvas, tileSize);
  assertNonNegativeInt(margin, "margin");
  const { tileX, tileY } = coord;
  if (!Number.isInteger(tileX) || !Number.isInteger(tileY) || tileX < 0 || tileY < 0 || tileX >= columns || tileY >= rows) {
    throw new RangeError(`tile (${tileX}, ${tileY}) is outside the ${columns}x${rows} grid`);
  }
  const interior = clampRect({ x: tileX * tileSize, y: tileY * tileSize, width: tileSize, height: tileSize }, canvas);
  return { tileX, tileY, interior, render: dilateRect(interior, margin, canvas), margin };
}

/**
 * Every tile of the canvas in row-major order (all of row 0 left to right,
 * then row 1, ...). Interiors are disjoint and cover the canvas exactly; the
 * last column and row are narrower when the canvas is not a multiple of
 * `tileSize`.
 */
export function tileGrid(canvas: CanvasSize, tileSize: number = DEFAULT_TILE_SIZE, margin = 0): TileRequest[] {
  const { columns, rows } = tileGridSize(canvas, tileSize);
  const out: TileRequest[] = [];
  for (let tileY = 0; tileY < rows; tileY += 1) {
    for (let tileX = 0; tileX < columns; tileX += 1) {
      out.push(tileRequest({ tileX, tileY }, canvas, tileSize, margin));
    }
  }
  return out;
}

/**
 * The tiles whose interior intersects `rect` (clamped to the canvas), in
 * row-major order. An empty or off-canvas `rect` yields no tiles. Feed it a
 * pass's dirty region from {@link propagateDirtyRegions} to get the tiles to
 * invalidate, and the pass's margin from {@link computeRequiredMargins} to get
 * the rectangles to render.
 */
export function tilesIntersecting(rect: Rect, canvas: CanvasSize, tileSize: number = DEFAULT_TILE_SIZE, margin = 0): TileRequest[] {
  tileGridSize(canvas, tileSize);
  assertNonNegativeInt(margin, "margin");
  const clipped = clampRect(rect, canvas);
  if (isEmptyRect(clipped)) return [];
  const x0 = Math.floor(clipped.x / tileSize);
  const y0 = Math.floor(clipped.y / tileSize);
  const x1 = Math.ceil((clipped.x + clipped.width) / tileSize);
  const y1 = Math.ceil((clipped.y + clipped.height) / tileSize);
  const out: TileRequest[] = [];
  for (let tileY = y0; tileY < y1; tileY += 1) {
    for (let tileX = x0; tileX < x1; tileX += 1) {
      out.push(tileRequest({ tileX, tileY }, canvas, tileSize, margin));
    }
  }
  return out;
}
