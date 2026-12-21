/**
 * Pure helpers behind the Patchbay canvas: view transforms (pan/zoom around
 * the cursor, fit to measured cards), add-node placement, the grouped node
 * catalog, and the per-edge / per-node facts the board paints (cycle cables,
 * dirty cables, diagnostics by node, compatible jacks for a live wire).
 *
 * No DOM here, so all of it is unit-tested in Node.
 */
import {
  NODE_REGISTRY,
  parseEndpoint,
  type Diagnostic,
  type GraphDocument,
  type GraphEdge,
  type NodeRegistry,
} from "@inkgraph/graph-core";

import { NODE_ESTIMATED_HEIGHT, NODE_WIDTH, snapToGrid, type LayoutMap, type NodePosition } from "./graph-layout";
import { NODE_CATALOG, canConnectPorts, type NodeCatalogEntry, type NodeFamily } from "./graph-ops";

/** Registration-crosshair pitch of the board, in world px. */
export const PATCHBAY_GRID = 24;
/** Node cards snap to this pitch while dragged and when added. */
export const NODE_SNAP = 12;
/** Multiplier per zoom button press / wheel notch. */
export const ZOOM_STEP = 1.2;
/**
 * Board zoom limits. Wider than the layout module's fit limits so FIT can
 * frame a 15-20 node graph inside the SPLIT workspace's shorter board.
 */
export const PATCHBAY_MIN_ZOOM = 0.3;
export const PATCHBAY_MAX_ZOOM = 1.5;

// ---------------------------------------------------------------------------
// View transform: screen = world * zoom + pan
// ---------------------------------------------------------------------------

export interface ViewTransform {
  readonly panX: number;
  readonly panY: number;
  readonly zoom: number;
}

export const IDENTITY_VIEW: ViewTransform = { panX: 0, panY: 0, zoom: 1 };

export function clampZoom(zoom: number, min = PATCHBAY_MIN_ZOOM, max = PATCHBAY_MAX_ZOOM): number {
  if (!Number.isFinite(zoom)) return 1;
  return Math.min(max, Math.max(min, zoom));
}

export function screenToWorld(view: ViewTransform, sx: number, sy: number): { readonly x: number; readonly y: number } {
  return { x: (sx - view.panX) / view.zoom, y: (sy - view.panY) / view.zoom };
}

/**
 * Zoom to `nextZoom` (clamped) keeping the world point under screen point
 * `(sx, sy)` fixed, so the wheel zooms around the cursor.
 */
export function zoomAround(view: ViewTransform, nextZoom: number, sx: number, sy: number): ViewTransform {
  const zoom = clampZoom(nextZoom);
  if (zoom === view.zoom) return view;
  const world = screenToWorld(view, sx, sy);
  return { panX: sx - world.x * zoom, panY: sy - world.y * zoom, zoom };
}

export interface Box {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}

/** World boxes of every positioned node, using measured heights where known. */
export function nodeBoxes(
  positions: LayoutMap,
  heights: Readonly<Record<string, number>> = {},
  width = NODE_WIDTH,
  fallbackHeight = NODE_ESTIMATED_HEIGHT,
): Box[] {
  return Object.entries(positions)
    .filter(([, p]) => Number.isFinite(p.x) && Number.isFinite(p.y))
    .map(([id, p]) => {
      const h = heights[id];
      return { x: p.x, y: p.y, width, height: h !== undefined && h > 0 ? h : fallbackHeight };
    });
}

/**
 * Pan/zoom framing every box inside a `w × h` viewport with `padding` px of
 * paper around it. Zoom is clamped to the viewport limits; an empty board
 * returns the identity view.
 */
export function fitViewToBoxes(boxes: readonly Box[], w: number, h: number, padding = 40): ViewTransform {
  if (boxes.length === 0 || !(w > 0) || !(h > 0)) return IDENTITY_VIEW;
  const minX = Math.min(...boxes.map((b) => b.x));
  const minY = Math.min(...boxes.map((b) => b.y));
  const maxX = Math.max(...boxes.map((b) => b.x + b.width));
  const maxY = Math.max(...boxes.map((b) => b.y + b.height));
  const bw = Math.max(1, maxX - minX);
  const bh = Math.max(1, maxY - minY);
  const zoom = clampZoom(Math.min(Math.max(1, w - 2 * padding) / bw, Math.max(1, h - 2 * padding) / bh));
  return { panX: w / 2 - ((minX + maxX) / 2) * zoom, panY: h / 2 - ((minY + maxY) / 2) * zoom, zoom };
}

/**
 * Where a new card goes: centered in the visible viewport, snapped to the
 * node grid, nudged diagonally while it would land on top of another card's
 * corner (so repeated adds fan out instead of stacking invisibly).
 */
export function placementAtViewportCenter(
  view: ViewTransform,
  viewportW: number,
  viewportH: number,
  positions: LayoutMap,
  cardHeight = NODE_ESTIMATED_HEIGHT,
): NodePosition {
  const c = screenToWorld(view, viewportW / 2, viewportH / 2);
  let x = snapToGrid(c.x - NODE_WIDTH / 2, NODE_SNAP);
  let y = snapToGrid(c.y - cardHeight / 2, NODE_SNAP);
  const taken = Object.values(positions);
  for (let i = 0; i < 64 && taken.some((p) => Math.abs(p.x - x) < NODE_SNAP * 2 && Math.abs(p.y - y) < NODE_SNAP * 2); i++) {
    x += PATCHBAY_GRID;
    y += PATCHBAY_GRID;
  }
  return { x, y };
}

// ---------------------------------------------------------------------------
// Add-node catalog groups
// ---------------------------------------------------------------------------

export type CatalogGroupId = "sources" | "printfx" | "compositing" | "values";

export interface CatalogGroup {
  readonly id: CatalogGroupId;
  readonly label: string;
  readonly families: readonly NodeFamily[];
}

export const CATALOG_GROUPS: readonly CatalogGroup[] = [
  { id: "sources", label: "SOURCES", families: ["stock", "source"] },
  { id: "printfx", label: "PRINT FX", families: ["separation", "screen", "press"] },
  { id: "compositing", label: "COMPOSITING", families: ["ink", "utility"] },
  { id: "values", label: "VALUES", families: ["value"] },
];

export function groupCatalog(
  catalog: readonly NodeCatalogEntry[] = NODE_CATALOG,
): readonly { readonly group: CatalogGroup; readonly entries: readonly NodeCatalogEntry[] }[] {
  return CATALOG_GROUPS.map((group) => ({ group, entries: catalog.filter((e) => group.families.includes(e.family)) })).filter(
    (g) => g.entries.length > 0,
  );
}

// ---------------------------------------------------------------------------
// Edge and node facts
// ---------------------------------------------------------------------------

export function edgeKey(edge: Pick<GraphEdge, "from" | "to">): string {
  return `${edge.from}->${edge.to}`;
}

/** Diagnostics grouped by every node id they reference, in compiler order. */
export function diagnosticsByNode(diagnostics: readonly Diagnostic[]): ReadonlyMap<string, readonly Diagnostic[]> {
  const out = new Map<string, Diagnostic[]>();
  for (const d of diagnostics) {
    for (const id of new Set(d.nodes)) {
      const list = out.get(id);
      if (list === undefined) out.set(id, [d]);
      else list.push(d);
    }
  }
  return out;
}

/**
 * Keys of the edges on an `E_CYCLE` path. The compiler reports each cycle's
 * `ports` as `[from, to, from, to, ...]` pairs, one pair per edge.
 */
export function cycleEdgeKeys(diagnostics: readonly Diagnostic[]): ReadonlySet<string> {
  const keys = new Set<string>();
  for (const d of diagnostics) {
    if (d.code !== "E_CYCLE") continue;
    for (let i = 0; i + 1 < d.ports.length; i += 2) {
      const from = d.ports[i];
      const to = d.ports[i + 1];
      if (from !== undefined && to !== undefined) keys.add(edgeKey({ from, to }));
    }
  }
  return keys;
}

/** Keys of the edges feeding a node whose content key changed on the last update. */
export function dirtyEdgeKeys(doc: GraphDocument, dirtyNodes: ReadonlySet<string>): ReadonlySet<string> {
  const keys = new Set<string>();
  if (dirtyNodes.size === 0) return keys;
  for (const edge of doc.edges) {
    const to = parseEndpoint(edge.to);
    if (to !== null && dirtyNodes.has(to.node)) keys.add(edgeKey(edge));
  }
  return keys;
}

/** Every input endpoint in `doc` that output `from` may legally drive. */
export function compatibleInputs(doc: GraphDocument, from: string, registry: NodeRegistry = NODE_REGISTRY): ReadonlySet<string> {
  const ok = new Set<string>();
  for (const node of doc.nodes) {
    const def = registry.get(node.type);
    if (def === undefined) continue;
    for (const port of Object.keys(def.inputs)) {
      const to = `${node.id}.${port}`;
      if (canConnectPorts(doc, from, to, registry).ok) ok.add(to);
    }
  }
  return ok;
}

/** Input endpoints that currently have a cable plugged in. */
export function drivenInputs(doc: GraphDocument): ReadonlySet<string> {
  return new Set(doc.edges.map((e) => e.to));
}

/**
 * Number of inks on the `SpotPalette` patched into `nodeId.palette`, or
 * `null` if that input is unpatched or not driven by a palette node.
 */
export function paletteInkCount(doc: GraphDocument, nodeId: string): number | null {
  const edge = doc.edges.find((e) => e.to === `${nodeId}.palette`);
  if (edge === undefined) return null;
  const from = parseEndpoint(edge.from);
  if (from === null) return null;
  const node = doc.nodes.find((n) => n.id === from.node);
  if (node === undefined || node.type !== "SpotPalette") return null;
  const inks = node.params["inks"];
  return Array.isArray(inks) && inks.length > 0 ? inks.length : null;
}
