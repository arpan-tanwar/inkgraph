/**
 * Pure graph editing for the patch-bay editor.
 *
 * Every mutation returns a new {@link GraphDocument} and never touches its
 * input; when nothing changes the input document itself is returned, so
 * reference equality means "no edit" (which keeps the undo history clean).
 * Structural facts (ports, port types, param schemas) always come from the
 * node registry, never from the document.
 *
 * Also here: the node catalog the "add node" palette shows, port styling,
 * bypass splicing for compilation, catenary cable geometry and the tiny
 * per-node transfer curves the node cards draw without touching WebGL.
 */
import {
  NODE_ID_PATTERN,
  NODE_REGISTRY,
  OUTPUT_NODE_TYPE,
  formatEndpoint,
  isTextureType,
  parseEndpoint,
  srgbToLinear,
  type GraphDocument,
  type GraphEdge,
  type GraphNode,
  type NodeDef,
  type NodeRegistry,
  type PortType,
} from "@inkgraph/graph-core";

import { DEFAULT_SAMPLE_PLATE_ID } from "./sample-plates";
import { plateUri } from "./presets";

// ---------------------------------------------------------------------------
// Port styling
// ---------------------------------------------------------------------------

/** Cable and jack color per port type (RISO-HW // POCKET PRESS). */
export const PORT_COLORS: Readonly<Record<PortType, string>> = {
  rgba: "#FF3B1D",
  mask: "#1E40FF",
  palette: "#111111",
  scalar: "#B8FF00",
  vec2: "#6E685D",
};

/** Short uppercase tag printed next to each jack. */
export const PORT_LABELS: Readonly<Record<PortType, string>> = {
  rgba: "RGBA",
  mask: "MASK",
  palette: "PAL",
  scalar: "VAL",
  vec2: "VEC2",
};

// ---------------------------------------------------------------------------
// Node catalog
// ---------------------------------------------------------------------------

export type NodeFamily = "stock" | "source" | "separation" | "screen" | "press" | "ink" | "utility" | "value";

export interface NodeCatalogEntry {
  readonly type: string;
  /** Print-shop name shown on the node card, e.g. `AM Halftone`. */
  readonly title: string;
  /** Two-to-four letter code for the card's corner stamp. */
  readonly code: string;
  readonly family: NodeFamily;
  /** One line naming the physical process. */
  readonly description: string;
  /** Fresh, schema-valid params for a newly added node. */
  readonly defaultParams: () => Record<string, unknown>;
}

export const NODE_CATALOG: readonly NodeCatalogEntry[] = [
  {
    type: "PaperStock",
    title: "Paper Stock",
    code: "PPR",
    family: "stock",
    description: "Uncoated sheet: base tone plus fiber grain under every ink.",
    defaultParams: () => ({ tone: "#F3EFE6", grain: 0.25 }),
  },
  {
    type: "ImageSource",
    title: "Image Source",
    code: "SRC",
    family: "source",
    description: "Continuous-tone original loaded onto the copy board.",
    defaultParams: () => ({ uri: plateUri(DEFAULT_SAMPLE_PLATE_ID) }),
  },
  {
    type: "SpotPalette",
    title: "Spot Palette",
    code: "PAL",
    family: "value",
    description: "The drum set: up to eight premixed spot inks.",
    defaultParams: () => ({ inks: ["#FF3B1D", "#1E40FF"] }),
  },
  {
    type: "SpotSeparation",
    title: "Spot Separation",
    code: "SEP",
    family: "separation",
    description: "Pulls one ink's coverage plate out of the original.",
    defaultParams: () => ({ inkIndex: 0 }),
  },
  {
    type: "AMHalftone",
    title: "AM Halftone",
    code: "AM",
    family: "screen",
    description: "Amplitude-modulated round-dot screen at a ruling and angle.",
    defaultParams: () => ({ lpi: 85, angleDeg: 45, dpi: 600 }),
  },
  {
    type: "RisoMisregister",
    title: "Riso Misregister",
    code: "REG",
    family: "press",
    description: "Drum slip: shifts a plate off register by a few pixels.",
    defaultParams: () => ({ offsetPx: [0, 0] }),
  },
  {
    type: "InkLayer",
    title: "Ink Layer",
    code: "INK",
    family: "ink",
    description: "Lays one spot ink through a coverage plate onto the sheet.",
    defaultParams: () => ({ inkIndex: 0 }),
  },
  {
    type: "MaskToGray",
    title: "Mask → Gray",
    code: "M2G",
    family: "utility",
    description: "Proofs a coverage plate as a grayscale film positive.",
    defaultParams: () => ({}),
  },
  {
    type: "DotGain",
    title: "Dot Gain",
    code: "DG",
    family: "press",
    description: "Wet ink wicking into the fibers: dots spread per pass.",
    defaultParams: () => ({ amount: 0.15, iterations: 2 }),
  },
  {
    type: "ScalarValue",
    title: "Scalar Value",
    code: "VAL",
    family: "value",
    description: "A single number patched into a scalar input.",
    defaultParams: () => ({ value: 0.5 }),
  },
  {
    type: "Vec2Value",
    title: "Vec2 Value",
    code: "XY",
    family: "value",
    description: "An x/y pair patched into a vec2 input.",
    defaultParams: () => ({ value: [0, 0] }),
  },
];

const CATALOG_BY_TYPE: ReadonlyMap<string, NodeCatalogEntry> = new Map(NODE_CATALOG.map((e) => [e.type, e]));

export function getCatalogEntry(nodeType: string): NodeCatalogEntry | undefined {
  return CATALOG_BY_TYPE.get(nodeType);
}

/** Card title for a node type: the catalog title, `Output` for the sink, else the raw type. */
export function nodeTitle(nodeType: string): string {
  if (nodeType === OUTPUT_NODE_TYPE) return "Press Output";
  return CATALOG_BY_TYPE.get(nodeType)?.title ?? nodeType;
}

// ---------------------------------------------------------------------------
// Lookup helpers
// ---------------------------------------------------------------------------

function findNode(doc: GraphDocument, id: string): GraphNode | undefined {
  return doc.nodes.find((n) => n.id === id);
}

function defOf(doc: GraphDocument, nodeId: string, registry: NodeRegistry): { node: GraphNode; def: NodeDef } | null {
  const node = findNode(doc, nodeId);
  if (node === undefined) return null;
  const def = registry.get(node.type);
  return def === undefined ? null : { node, def };
}

function snakeCase(type: string): string {
  const snake = type
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1_$2")
    .replace(/([a-z0-9])([A-Z])/g, "$1_$2")
    .toLowerCase()
    .replace(/[^a-z0-9_]+/g, "_")
    .replace(/_+/g, "_")
    .replace(/^_+|_+$/g, "");
  return /^[a-z]/.test(snake) ? snake : `n_${snake}`.replace(/_+$/, "");
}

// ---------------------------------------------------------------------------
// Node mutations
// ---------------------------------------------------------------------------

/** A fresh id for a node of `nodeType`: `<snake_type>_<n>` with the smallest free `n >= 1`. */
export function makeNodeId(doc: GraphDocument, nodeType: string): string {
  const base = snakeCase(nodeType) || "node";
  const taken = new Set(doc.nodes.map((n) => n.id));
  for (let n = 1; ; n++) {
    const id = `${base}_${n}`;
    if (!taken.has(id) && NODE_ID_PATTERN.test(id)) return id;
  }
}

/** Schema defaults for `def`, or `{}` if the schema needs values it cannot default. */
function schemaDefaults(def: NodeDef): Record<string, unknown> {
  const parsed = def.params.safeParse({});
  return parsed.success ? { ...parsed.data } : {};
}

/**
 * Add a node of `nodeType` with catalog (or schema) default params.
 * Throws on an unknown type or a second `OUTPUT`.
 */
export function addNode(
  doc: GraphDocument,
  nodeType: string,
  registry: NodeRegistry = NODE_REGISTRY,
): { readonly doc: GraphDocument; readonly nodeId: string } {
  const def = registry.get(nodeType);
  if (def === undefined) throw new Error(`addNode: unknown node type ${JSON.stringify(nodeType)}`);
  if (nodeType === OUTPUT_NODE_TYPE && doc.nodes.some((n) => n.type === OUTPUT_NODE_TYPE)) {
    throw new Error("addNode: the graph already has an OUTPUT node");
  }
  const nodeId = makeNodeId(doc, nodeType);
  const params = getCatalogEntry(nodeType)?.defaultParams() ?? schemaDefaults(def);
  return { doc: { ...doc, nodes: [...doc.nodes, { id: nodeId, type: nodeType, params }] }, nodeId };
}

function edgeTouches(edge: GraphEdge, nodeId: string): boolean {
  return parseEndpoint(edge.from)?.node === nodeId || parseEndpoint(edge.to)?.node === nodeId;
}

/** Remove a node and every edge incident to it. `OUTPUT` and missing nodes leave `doc` unchanged. */
export function removeNode(doc: GraphDocument, nodeId: string): GraphDocument {
  const node = findNode(doc, nodeId);
  if (node === undefined || node.type === OUTPUT_NODE_TYPE) return doc;
  return {
    ...doc,
    nodes: doc.nodes.filter((n) => n.id !== nodeId),
    edges: doc.edges.filter((e) => !edgeTouches(e, nodeId)),
  };
}

/** Set one param. Returns `doc` itself if the node is missing or the value is unchanged. */
export function updateNodeParam(doc: GraphDocument, nodeId: string, key: string, value: unknown): GraphDocument {
  const node = findNode(doc, nodeId);
  if (node === undefined) return doc;
  if (Object.hasOwn(node.params, key) && Object.is(node.params[key], value)) return doc;
  return {
    ...doc,
    nodes: doc.nodes.map((n) => (n.id === nodeId ? { ...n, params: { ...n.params, [key]: value } } : n)),
  };
}

function sameJson(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/**
 * Reset a node's params to its schema defaults. Params the schema cannot
 * default (an `ImageSource` uri, a palette's inks, an ink index) keep their
 * current values; if they are missing too, the catalog defaults fill in.
 */
export function resetNodeParams(doc: GraphDocument, nodeId: string, registry: NodeRegistry = NODE_REGISTRY): GraphDocument {
  const found = defOf(doc, nodeId, registry);
  if (found === null) return doc;
  const { node, def } = found;

  // Keys the schema rejects when absent are the ones with no default.
  const empty = def.params.safeParse({});
  const required = new Set<string>();
  if (!empty.success) {
    for (const issue of empty.error.issues) {
      const [key] = issue.path;
      if (typeof key === "string" && def.paramNames.includes(key)) required.add(key);
    }
  }

  const kept: Record<string, unknown> = {};
  for (const key of required) {
    if (Object.hasOwn(node.params, key)) kept[key] = node.params[key];
  }

  let params: Record<string, unknown>;
  const parsed = def.params.safeParse(kept);
  if (parsed.success) {
    params = { ...parsed.data };
  } else {
    const fallback = getCatalogEntry(node.type)?.defaultParams() ?? {};
    params = { ...schemaDefaults(def), ...fallback, ...kept };
  }

  if (sameJson(params, node.params)) return doc;
  return { ...doc, nodes: doc.nodes.map((n) => (n.id === nodeId ? { ...n, params } : n)) };
}

// ---------------------------------------------------------------------------
// Edges
// ---------------------------------------------------------------------------

export type ConnectCheck = { readonly ok: true } | { readonly ok: false; readonly reason: string };

export type ConnectResult =
  | { readonly ok: true; readonly doc: GraphDocument; readonly replaced: GraphEdge | null }
  | { readonly ok: false; readonly reason: string };

/** True if `target` is reachable from `start` along edges (ignoring malformed ones). */
function reaches(doc: GraphDocument, start: string, target: string): boolean {
  const next = new Map<string, string[]>();
  for (const edge of doc.edges) {
    const a = parseEndpoint(edge.from);
    const b = parseEndpoint(edge.to);
    if (a === null || b === null) continue;
    next.set(a.node, [...(next.get(a.node) ?? []), b.node]);
  }
  const seen = new Set<string>([start]);
  const stack = [start];
  while (stack.length > 0) {
    const id = stack.pop() as string;
    if (id === target) return true;
    for (const n of next.get(id) ?? []) {
      if (!seen.has(n)) {
        seen.add(n);
        stack.push(n);
      }
    }
  }
  return false;
}

/**
 * Can a cable run from output `from` to input `to`? Checks endpoint syntax,
 * node and port existence, direction (output → input), self-loops, exact
 * port type match and cycles. Replacing an existing driver on `to` is allowed.
 */
export function canConnectPorts(
  doc: GraphDocument,
  from: string,
  to: string,
  registry: NodeRegistry = NODE_REGISTRY,
): ConnectCheck {
  const a = parseEndpoint(from);
  const b = parseEndpoint(to);
  if (a === null) return { ok: false, reason: `malformed endpoint ${JSON.stringify(from)}` };
  if (b === null) return { ok: false, reason: `malformed endpoint ${JSON.stringify(to)}` };

  const src = defOf(doc, a.node, registry);
  const dst = defOf(doc, b.node, registry);
  if (src === null) return { ok: false, reason: `no node ${a.node}` };
  if (dst === null) return { ok: false, reason: `no node ${b.node}` };

  const outPort = src.def.outputs[a.port];
  if (outPort === undefined) {
    return Object.hasOwn(src.def.inputs, a.port)
      ? { ok: false, reason: `${from} is an input; cables start at an output` }
      : { ok: false, reason: `${src.node.type} has no output ${a.port}` };
  }
  const inPort = dst.def.inputs[b.port];
  if (inPort === undefined) {
    return Object.hasOwn(dst.def.outputs, b.port)
      ? { ok: false, reason: `${to} is an output; cables end at an input` }
      : { ok: false, reason: `${dst.node.type} has no input ${b.port}` };
  }
  if (a.node === b.node) return { ok: false, reason: "a node cannot feed itself" };
  if (outPort.type !== inPort.type) {
    return { ok: false, reason: `${PORT_LABELS[outPort.type]} cannot drive ${PORT_LABELS[inPort.type]}` };
  }
  // Ignore the edge currently driving `to`: it is about to be replaced.
  const without = { ...doc, edges: doc.edges.filter((e) => e.to !== to) };
  if (reaches(without, b.node, a.node)) return { ok: false, reason: "that cable would close a feedback loop" };
  return { ok: true };
}

/**
 * Patch `from` into `to`. An input has a single driver, so any existing edge
 * into `to` is replaced. Returns the unchanged `doc` if the edge already exists.
 */
export function connectPorts(
  doc: GraphDocument,
  from: string,
  to: string,
  registry: NodeRegistry = NODE_REGISTRY,
): ConnectResult {
  const check = canConnectPorts(doc, from, to, registry);
  if (!check.ok) return check;
  const existing = doc.edges.find((e) => e.to === to) ?? null;
  if (existing !== null && existing.from === from) return { ok: true, doc, replaced: null };
  const edges = [...doc.edges.filter((e) => e.to !== to), { from, to }];
  return { ok: true, doc: { ...doc, edges }, replaced: existing };
}

/** Pull the cable plugged into input `toEndpoint`. Returns `doc` if there is none. */
export function disconnectEdge(doc: GraphDocument, toEndpoint: string): GraphDocument {
  if (!doc.edges.some((e) => e.to === toEndpoint)) return doc;
  return { ...doc, edges: doc.edges.filter((e) => e.to !== toEndpoint) };
}

// ---------------------------------------------------------------------------
// Bypass
// ---------------------------------------------------------------------------

export interface BypassPorts {
  /** Input whose signal passes straight through when bypassed. */
  readonly fromPort: string;
  /** The node's output, rewired to the pass-through driver. */
  readonly toPort: string;
}

const PASS_THROUGH_PRIORITY = ["in", "base"];

/**
 * Bypass ports for a node with a same-typed texture input/output pair
 * (`AMHalftone`, `RisoMisregister`, `DotGain`: `in → out`; `InkLayer`:
 * `base → out`), else `null`.
 */
export function canBypassNode(doc: GraphDocument, nodeId: string, registry: NodeRegistry = NODE_REGISTRY): BypassPorts | null {
  const found = defOf(doc, nodeId, registry);
  if (found === null || found.node.type === OUTPUT_NODE_TYPE) return null;
  const outputs = Object.entries(found.def.outputs);
  const [only] = outputs;
  if (outputs.length !== 1 || only === undefined) return null;
  const [toPort, outDef] = only;
  if (!isTextureType(outDef.type)) return null;
  const candidates = Object.entries(found.def.inputs)
    .filter(([, p]) => p.type === outDef.type)
    .map(([name]) => name)
    .sort((x, y) => {
      const px = PASS_THROUGH_PRIORITY.indexOf(x);
      const py = PASS_THROUGH_PRIORITY.indexOf(y);
      return (px === -1 ? 99 : px) - (py === -1 ? 99 : py) || x.localeCompare(y);
    });
  const [fromPort] = candidates;
  return fromPort === undefined ? null : { fromPort, toPort };
}

/**
 * A derived document for compilation with every bypassable node in
 * `bypassedIds` spliced out: consumers of its output are rewired to whatever
 * drives its pass-through input (following chains of bypassed nodes), and the
 * node plus its edges are dropped. If a bypassed node has no driver, its
 * consumers are left unconnected so the compiler reports it truthfully.
 * The editor `doc` is never modified; it is returned as-is when nothing is
 * bypassed.
 */
export function applyBypassedNodes(
  doc: GraphDocument,
  bypassedIds: Iterable<string>,
  registry: NodeRegistry = NODE_REGISTRY,
): GraphDocument {
  const bypass = new Map<string, BypassPorts>();
  for (const id of bypassedIds) {
    const ports = canBypassNode(doc, id, registry);
    if (ports !== null) bypass.set(id, ports);
  }
  if (bypass.size === 0) return doc;

  const driverOf = new Map<string, string>();
  for (const edge of doc.edges) driverOf.set(edge.to, edge.from);

  /** The first non-bypassed endpoint feeding bypassed node `id`, or null. */
  const resolve = (id: string): string | null => {
    const seen = new Set<string>();
    let current = id;
    for (;;) {
      if (seen.has(current)) return null; // cycle of bypassed nodes
      seen.add(current);
      const ports = bypass.get(current);
      if (ports === undefined) return null;
      const driver = driverOf.get(formatEndpoint(current, ports.fromPort));
      if (driver === undefined) return null;
      const ep = parseEndpoint(driver);
      if (ep === null) return null;
      const upstream = bypass.get(ep.node);
      if (upstream === undefined || ep.port !== upstream.toPort) return driver;
      current = ep.node;
    }
  };

  const edges: GraphEdge[] = [];
  for (const edge of doc.edges) {
    const a = parseEndpoint(edge.from);
    const b = parseEndpoint(edge.to);
    if (b !== null && bypass.has(b.node)) continue; // edge into a bypassed node
    if (a !== null && bypass.has(a.node)) {
      const driver = resolve(a.node);
      if (driver !== null) edges.push({ from: driver, to: edge.to });
      continue;
    }
    edges.push(edge);
  }
  return { ...doc, nodes: doc.nodes.filter((n) => !bypass.has(n.id)), edges };
}

// ---------------------------------------------------------------------------
// Cable geometry
// ---------------------------------------------------------------------------

export interface CablePathOptions {
  /** Sag as a fraction of the span (default 0.1). */
  readonly sag?: number;
  /** Maximum sag in px (default 72). */
  readonly maxSag?: number;
  /** Minimum horizontal handle length in px (default 48). */
  readonly minHandle?: number;
}

export interface CablePath {
  readonly d: string;
  readonly midX: number;
  readonly midY: number;
}

function fmt(n: number): string {
  const r = Math.round(n * 100) / 100;
  return Object.is(r, -0) ? "0" : String(r);
}

/**
 * A patch cable from an output jack at `(x1, y1)` to an input jack at
 * `(x2, y2)`: a cubic Bézier that leaves and enters horizontally and hangs
 * under gravity like a catenary (sag grows with span). A backward-routed
 * cable (target left of source) swings out and loops underneath instead of
 * kinking. `midX/midY` is the curve's point at t = 0.5 (for a pull handle).
 */
export function computeCablePath(x1: number, y1: number, x2: number, y2: number, options: CablePathOptions = {}): CablePath {
  const sagRatio = options.sag ?? 0.1;
  const maxSag = options.maxSag ?? 72;
  const minHandle = options.minHandle ?? 48;

  const dx = x2 - x1;
  const span = Math.hypot(dx, y2 - y1);
  let sag = Math.min(maxSag, span * sagRatio);
  let handle = Math.max(minHandle, Math.abs(dx) * 0.5);

  if (dx < 0) {
    // Backward: wider handles and an extra drop so the loop clears both nodes.
    handle = Math.max(minHandle * 1.5, Math.abs(dx) * 0.35 + 72);
    sag += Math.min(140, Math.abs(dx) * 0.2 + 48);
  }

  const c1x = x1 + handle;
  const c1y = y1 + sag;
  const c2x = x2 - handle;
  const c2y = y2 + sag;
  const midX = (x1 + 3 * c1x + 3 * c2x + x2) / 8;
  const midY = (y1 + 3 * c1y + 3 * c2y + y2) / 8;
  const d = `M ${fmt(x1)} ${fmt(y1)} C ${fmt(c1x)} ${fmt(c1y)}, ${fmt(c2x)} ${fmt(c2y)}, ${fmt(x2)} ${fmt(y2)}`;
  return { d, midX, midY };
}

// ---------------------------------------------------------------------------
// Signal preview bars
// ---------------------------------------------------------------------------

export const SIGNAL_BAR_COUNT = 16;

function num(params: Readonly<Record<string, unknown>>, key: string, fallback: number): number {
  const v = params[key];
  return typeof v === "number" && Number.isFinite(v) ? v : fallback;
}

function vec2(params: Readonly<Record<string, unknown>>, key: string): readonly [number, number] {
  const v = params[key];
  if (Array.isArray(v) && typeof v[0] === "number" && typeof v[1] === "number" && Number.isFinite(v[0]) && Number.isFinite(v[1])) {
    return [v[0], v[1]];
  }
  return [0, 0];
}

function clamp01(v: number): number {
  return Number.isFinite(v) ? Math.min(1, Math.max(0, v)) : 0;
}

function hexLuminance(hex: unknown): number {
  if (typeof hex !== "string" || !/^#[0-9A-Fa-f]{6}$/.test(hex)) return 0.5;
  const c = (o: number): number => srgbToLinear(Number.parseInt(hex.slice(o, o + 2), 16) / 255);
  return 0.2126 * c(1) + 0.7152 * c(3) + 0.0722 * c(5);
}

/** Deterministic 32-bit string hash (FNV-1a). */
function hashString(s: string): number {
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Deterministic pseudo-random value in [0, 1) for bar `i` of seed `seed`. */
function noise(seed: number, i: number): number {
  let x = (seed ^ Math.imul(i + 1, 0x9e3779b1)) >>> 0;
  x = Math.imul(x ^ (x >>> 16), 0x85ebca6b);
  x = Math.imul(x ^ (x >>> 13), 0xc2b2ae35);
  return ((x ^ (x >>> 16)) >>> 0) / 4294967296;
}

function gaussian(i: number, center: number, sigma: number): number {
  const z = (i - center) / sigma;
  return Math.exp(-0.5 * z * z);
}

/**
 * Sixteen normalized bars (`[0, 1]`) sketching the node's tonal/transfer
 * response: the halftone tone-reproduction curve, the dot-gain spread curve,
 * an ink coverage ramp, the misregister impulse, and so on. Pure and
 * deterministic, so node cards can draw it every render with no GPU work.
 */
export function computeNodeSignalBars(node: Pick<GraphNode, "type" | "params">): readonly number[] {
  const p = node.params;
  const n = SIGNAL_BAR_COUNT;
  const bars: number[] = [];
  const t = (i: number): number => i / (n - 1);

  switch (node.type) {
    case "AMHalftone": {
      // Tone reproduction: S-shaped dot-area curve, quantized to the cell's gray levels.
      const lpi = Math.max(1, num(p, "lpi", 85));
      const dpi = Math.max(2, num(p, "dpi", 600));
      const levels = Math.min(256, Math.max(2, Math.round((dpi / lpi) ** 2)));
      const angle = (num(p, "angleDeg", 45) * Math.PI) / 180;
      const contrast = 0.55 + 0.25 * Math.abs(Math.sin(2 * angle));
      for (let i = 0; i < n; i++) {
        const s = 0.5 - 0.5 * Math.cos(Math.PI * t(i));
        const curve = (1 - contrast) * t(i) + contrast * s;
        bars.push(Math.round(curve * levels) / levels);
      }
      break;
    }
    case "DotGain": {
      // Midtone-peaking spread: coverage + gain * 4t(1-t), compounded per pass.
      const amount = clamp01(num(p, "amount", 0.15));
      const iterations = Math.max(1, Math.min(16, num(p, "iterations", 2)));
      const gain = Math.min(0.9, amount * (1 - Math.pow(0.6, iterations)) * 1.6);
      for (let i = 0; i < n; i++) bars.push(t(i) + gain * 4 * t(i) * (1 - t(i)));
      break;
    }
    case "InkLayer": {
      // Ink coverage ramp: optical density saturates toward solid.
      const k = 1.4 + 0.2 * num(p, "inkIndex", 0);
      for (let i = 0; i < n; i++) bars.push(1 - Math.pow(1 - t(i), k));
      break;
    }
    case "RisoMisregister": {
      // Impulse response: a single spike displaced by the drum offset.
      const [dx, dy] = vec2(p, "offsetPx");
      const shift = Math.max(-7, Math.min(7, dx + 0.5 * dy));
      const sigma = 0.8 + Math.min(2, Math.hypot(dx, dy) * 0.15);
      for (let i = 0; i < n; i++) bars.push(gaussian(i, 7.5 + shift, sigma));
      break;
    }
    case "SpotSeparation": {
      // Separation pick-up: a band around this ink's slot.
      const idx = Math.max(0, num(p, "inkIndex", 0));
      const center = ((idx % 8) + 0.5) * (n / 8) - 0.5;
      for (let i = 0; i < n; i++) bars.push(0.1 + 0.9 * gaussian(i, center, 2.2));
      break;
    }
    case "PaperStock": {
      // Flat paper white at the stock's luminance, roughened by grain.
      const base = 0.35 + 0.6 * hexLuminance(p["tone"]);
      const grain = clamp01(num(p, "grain", 0.25));
      const seed = hashString(String(p["tone"]));
      for (let i = 0; i < n; i++) bars.push(base + (noise(seed, i) - 0.5) * grain * 0.5);
      break;
    }
    case "ImageSource": {
      // A plausible tonal histogram, seeded by the URI.
      const seed = hashString(typeof p["uri"] === "string" ? p["uri"] : "");
      const center = 4 + (seed % 8);
      for (let i = 0; i < n; i++) bars.push(0.15 + 0.7 * gaussian(i, center, 3.5) + 0.15 * noise(seed, i));
      break;
    }
    case "SpotPalette": {
      // Each ink gets an equal slice, drawn at its tonal weight.
      const inks = Array.isArray(p["inks"]) ? (p["inks"] as readonly unknown[]) : [];
      const count = Math.max(1, inks.length);
      for (let i = 0; i < n; i++) {
        const ink = inks[Math.min(count - 1, Math.floor((i / n) * count))];
        bars.push(0.15 + 0.85 * (1 - hexLuminance(ink)));
      }
      break;
    }
    case "ScalarValue": {
      // Level meter.
      const v = num(p, "value", 0);
      const level = clamp01(Math.abs(v) <= 1 ? Math.abs(v) : Math.tanh(Math.abs(v) / 4));
      for (let i = 0; i < n; i++) bars.push((i + 1) / n <= level + 1e-9 ? 0.25 + 0.75 * t(i) : 0.06);
      break;
    }
    case "Vec2Value": {
      // Two meters: |x| then |y|.
      const [x, y] = vec2(p, "value");
      const lx = Math.tanh(Math.abs(x) / 4);
      const ly = Math.tanh(Math.abs(y) / 4);
      for (let i = 0; i < n; i++) {
        const half = i < n / 2;
        const level = half ? lx : ly;
        const k = (half ? i : i - n / 2) / (n / 2 - 1);
        bars.push(k <= level ? 0.3 + 0.7 * k : 0.06);
      }
      break;
    }
    default: {
      // MaskToGray, OUTPUT and unknown nodes: identity transfer.
      for (let i = 0; i < n; i++) bars.push(t(i));
    }
  }
  return bars.map(clamp01);
}
