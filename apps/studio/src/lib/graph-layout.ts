/**
 * Deterministic left-to-right auto-layout for the patch-bay editor.
 *
 * 1. Back edges are found with a DFS that visits nodes and successors in id
 *    order and are ignored, so cycles never loop forever.
 * 2. Column ranks are longest-path ranks over the remaining DAG; a pure
 *    source is then pulled right to sit one column before its nearest
 *    consumer, so stock and palette nodes park next to what they feed.
 * 3. Rows inside a column are ordered by the barycenter of their neighbours,
 *    ties broken by id, then each column is stacked and centered vertically.
 *
 * Everything is sorted by node id before use, so the result depends only on
 * the graph's structure, never on the order of `doc.nodes` or `doc.edges`.
 */
import { parseEndpoint, type GraphDocument } from "@inkgraph/graph-core";

export interface NodePosition {
  readonly x: number;
  readonly y: number;
}

export type LayoutMap = Readonly<Record<string, NodePosition>>;

export const NODE_WIDTH = 228;
export const NODE_ESTIMATED_HEIGHT = 172;
export const COL_GAP = 84;
export const ROW_GAP = 36;

export const MIN_VIEWPORT_ZOOM = 0.45;
export const MAX_VIEWPORT_ZOOM = 1.35;

export interface AutoLayoutOptions {
  readonly nodeWidth?: number;
  readonly nodeHeight?: number;
  readonly colGap?: number;
  readonly rowGap?: number;
  readonly originX?: number;
  readonly originY?: number;
  /** Measured card heights by node id; unlisted nodes use `nodeHeight`. */
  readonly heights?: Readonly<Record<string, number>>;
}

function byId(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

export function autoLayoutGraph(doc: GraphDocument, options: AutoLayoutOptions = {}): LayoutMap {
  const nodeWidth = options.nodeWidth ?? NODE_WIDTH;
  const nodeHeight = options.nodeHeight ?? NODE_ESTIMATED_HEIGHT;
  const colGap = options.colGap ?? COL_GAP;
  const rowGap = options.rowGap ?? ROW_GAP;
  const originX = options.originX ?? 0;
  const originY = options.originY ?? 0;
  const heightOf = (id: string): number => {
    const h = options.heights?.[id];
    return h !== undefined && Number.isFinite(h) && h > 0 ? h : nodeHeight;
  };

  const ids = [...new Set(doc.nodes.map((n) => n.id))].sort(byId);
  if (ids.length === 0) return {};
  const known = new Set(ids);

  // Unique node-level adjacency, sorted.
  const succSets = new Map<string, Set<string>>(ids.map((id) => [id, new Set()]));
  for (const edge of doc.edges) {
    const a = parseEndpoint(edge.from);
    const b = parseEndpoint(edge.to);
    if (a === null || b === null || a.node === b.node) continue;
    if (!known.has(a.node) || !known.has(b.node)) continue;
    succSets.get(a.node)?.add(b.node);
  }
  const succAll = new Map<string, string[]>(ids.map((id) => [id, [...(succSets.get(id) ?? [])].sort(byId)]));

  // 1. Drop back edges (iterative DFS, sources first, all in id order).
  const indegAll = new Map<string, number>(ids.map((id) => [id, 0]));
  for (const id of ids) for (const s of succAll.get(id) ?? []) indegAll.set(s, (indegAll.get(s) ?? 0) + 1);
  const roots = [...ids.filter((id) => indegAll.get(id) === 0), ...ids.filter((id) => indegAll.get(id) !== 0)];

  const state = new Map<string, 0 | 1 | 2>(); // 0/undefined: new, 1: on stack, 2: done
  const back = new Set<string>();
  for (const root of roots) {
    if (state.get(root) !== undefined) continue;
    const stack: Array<{ id: string; next: number }> = [{ id: root, next: 0 }];
    state.set(root, 1);
    while (stack.length > 0) {
      const top = stack[stack.length - 1] as { id: string; next: number };
      const succ = succAll.get(top.id) ?? [];
      if (top.next >= succ.length) {
        state.set(top.id, 2);
        stack.pop();
        continue;
      }
      const s = succ[top.next++] as string;
      const st = state.get(s);
      if (st === 1) back.add(`${top.id}\u0000${s}`);
      else if (st === undefined) {
        state.set(s, 1);
        stack.push({ id: s, next: 0 });
      }
    }
  }

  const succ = new Map<string, string[]>();
  const pred = new Map<string, string[]>(ids.map((id) => [id, []]));
  for (const id of ids) {
    const list = (succAll.get(id) ?? []).filter((s) => !back.has(`${id}\u0000${s}`));
    succ.set(id, list);
    for (const s of list) pred.get(s)?.push(id);
  }
  for (const list of pred.values()) list.sort(byId);

  // 2. Longest-path ranks via Kahn's algorithm (id-ordered queue).
  const indeg = new Map<string, number>(ids.map((id) => [id, pred.get(id)?.length ?? 0]));
  const rank = new Map<string, number>(ids.map((id) => [id, 0]));
  const queue = ids.filter((id) => indeg.get(id) === 0);
  while (queue.length > 0) {
    queue.sort(byId);
    const id = queue.shift() as string;
    for (const s of succ.get(id) ?? []) {
      rank.set(s, Math.max(rank.get(s) ?? 0, (rank.get(id) ?? 0) + 1));
      const d = (indeg.get(s) ?? 0) - 1;
      indeg.set(s, d);
      if (d === 0) queue.push(s);
    }
  }

  // Pull pure sources right, next to their nearest consumer.
  for (const id of ids) {
    const out = succ.get(id) ?? [];
    if ((pred.get(id)?.length ?? 0) > 0 || out.length === 0) continue;
    const nearest = Math.min(...out.map((s) => rank.get(s) ?? 0));
    rank.set(id, Math.max(0, nearest - 1));
  }

  // 3. Columns, ordered by neighbour barycenters.
  const maxRank = Math.max(...ids.map((id) => rank.get(id) ?? 0));
  const columns: string[][] = Array.from({ length: maxRank + 1 }, () => []);
  for (const id of ids) columns[rank.get(id) ?? 0]?.push(id);

  const row = new Map<string, number>();
  const assignRows = (col: readonly string[]): void => col.forEach((id, i) => row.set(id, i));
  columns.forEach(assignRows);

  const barycenter = (neighbours: readonly string[]): number | null => {
    const placed = neighbours.filter((n) => row.has(n));
    if (placed.length === 0) return null;
    return placed.reduce((sum, n) => sum + (row.get(n) ?? 0), 0) / placed.length;
  };
  const reorder = (col: string[], key: (id: string) => number | null): void => {
    const fallback = new Map(col.map((id, i) => [id, i]));
    col.sort((a, b) => {
      const ka = key(a) ?? fallback.get(a) ?? 0;
      const kb = key(b) ?? fallback.get(b) ?? 0;
      return ka - kb || byId(a, b);
    });
    assignRows(col);
  };
  // Left-to-right by predecessors, then right-to-left by successors for nodes with none.
  for (let c = 1; c < columns.length; c++) reorder(columns[c] ?? [], (id) => barycenter(pred.get(id) ?? []));
  for (let c = columns.length - 2; c >= 0; c--) {
    reorder(columns[c] ?? [], (id) =>
      (pred.get(id)?.length ?? 0) > 0 ? barycenter(pred.get(id) ?? []) : barycenter(succ.get(id) ?? []),
    );
  }

  // Stack and center each column.
  const colHeight = (col: readonly string[]): number =>
    col.reduce((sum, id) => sum + heightOf(id), 0) + Math.max(0, col.length - 1) * rowGap;
  const tallest = Math.max(...columns.map(colHeight));

  const positions: Record<string, NodePosition> = {};
  const placed = new Map<string, NodePosition>();
  columns.forEach((col, c) => {
    const x = originX + c * (nodeWidth + colGap);
    let y = originY + Math.round((tallest - colHeight(col)) / 2);
    for (const id of col) {
      placed.set(id, { x, y });
      y += heightOf(id) + rowGap;
    }
  });
  for (const id of ids) {
    const p = placed.get(id);
    if (p !== undefined) positions[id] = p;
  }
  return positions;
}

export interface ViewportFit {
  readonly panX: number;
  readonly panY: number;
  readonly zoom: number;
}

export interface FitOptions {
  readonly nodeWidth?: number;
  readonly nodeHeight?: number;
  readonly minZoom?: number;
  readonly maxZoom?: number;
}

/**
 * Pan/zoom that frames every node in a `viewportW × viewportH` viewport with
 * `padding` px to spare, zoom clamped to `[0.45, 1.35]`. Screen coordinates
 * are `world * zoom + pan`.
 */
export function fitGraphViewport(
  positions: LayoutMap,
  viewportW: number,
  viewportH: number,
  padding = 48,
  options: FitOptions = {},
): ViewportFit {
  const nodeWidth = options.nodeWidth ?? NODE_WIDTH;
  const nodeHeight = options.nodeHeight ?? NODE_ESTIMATED_HEIGHT;
  const minZoom = options.minZoom ?? MIN_VIEWPORT_ZOOM;
  const maxZoom = options.maxZoom ?? MAX_VIEWPORT_ZOOM;
  const points = Object.values(positions).filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
  const w = Number.isFinite(viewportW) ? Math.max(0, viewportW) : 0;
  const h = Number.isFinite(viewportH) ? Math.max(0, viewportH) : 0;
  if (points.length === 0) return { panX: 0, panY: 0, zoom: 1 };

  const minX = Math.min(...points.map((p) => p.x));
  const minY = Math.min(...points.map((p) => p.y));
  const maxX = Math.max(...points.map((p) => p.x + nodeWidth));
  const maxY = Math.max(...points.map((p) => p.y + nodeHeight));
  const bw = Math.max(1, maxX - minX);
  const bh = Math.max(1, maxY - minY);
  const availW = Math.max(1, w - 2 * padding);
  const availH = Math.max(1, h - 2 * padding);
  const raw = Math.min(availW / bw, availH / bh);
  const zoom = Math.min(maxZoom, Math.max(minZoom, Number.isFinite(raw) ? raw : minZoom));
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  return { panX: w / 2 - cx * zoom, panY: h / 2 - cy * zoom, zoom };
}

/** Round `value` to the nearest multiple of `grid` (non-positive grids return `value`). */
export function snapToGrid(value: number, grid = 12): number {
  if (!(grid > 0) || !Number.isFinite(value)) return value;
  return Math.round(value / grid) * grid + 0;
}
