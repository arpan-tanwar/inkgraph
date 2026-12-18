/**
 * The INKGRAPH compiler: `*.inkgraph.json` in, `inkplan` out (section 3).
 *
 * Stages, in order. Each stage reports all of its diagnostics together, and
 * any error stops compilation before a plan is emitted (warnings do not):
 *
 *   A. Parse JSON and validate the document schema           E_SCHEMA
 *   B. Resolve nodes against the registry                     E_DUPLICATE_NODE_ID,
 *      (ids, types, params, OUTPUT cardinality)                E_UNKNOWN_NODE_TYPE, E_PARAM,
 *                                                              E_NO_OUTPUT, E_MULTIPLE_OUTPUT
 *   C. Resolve edges: ports, exact type match, single driver,  E_UNKNOWN_PORT, E_PORT_TYPE_MISMATCH,
 *      required inputs                                         E_INPUT_MULTIPLY_DRIVEN,
 *                                                              E_REQUIRED_INPUT_UNCONNECTED
 *   D. Kahn topological sort on the full graph, ties by id
 *   E. If Kahn stops early: Tarjan SCCs on the residual,       E_CYCLE
 *      one port-level cycle path per cyclic SCC
 *   F. Reverse BFS from OUTPUT; prune the rest                 W_UNREACHABLE
 *   G. Evaluate value nodes on the CPU, fold value inputs      E_PARAM
 *      into params/uniforms
 *   H. Content keys (section 4.1) and required tile margins (section 4.2)
 *   I. Emit the execution plan
 *
 * Every step that could leak input array order sorts by node id (or port
 * name) first, so reordering `nodes` or `edges` never changes the output.
 */
import {
  DIAGNOSTIC_CODES,
  GraphDocumentSchema,
  PLAN_FORMAT,
  PLAN_VERSION,
  TEXTURE_FORMATS,
  formatEndpoint,
  isTextureType,
  isValueType,
  parseEndpoint,
  severityOf,
  type Diagnostic,
  type DiagnosticCode,
  type Endpoint,
  type ExecutionPass,
  type ExecutionPlan,
  type GraphNode,
  type PortType,
  type UniformValue,
} from "./schema.js";
import {
  NODE_REGISTRY,
  OUTPUT_NODE_TYPE,
  type NodeDef,
  type NodeRegistry,
  type PortValue,
  type ResolvedParams,
  type ValueInputs,
} from "./registry.js";
import { computePassKeys } from "./hash.js";
import { DEFAULT_TILE_SIZE, assertTileSize, computeRequiredMargins } from "./tiles.js";

// ---------------------------------------------------------------------------
// Public result type
// ---------------------------------------------------------------------------

export type CompileResult =
  | {
      readonly ok: true;
      readonly plan: ExecutionPlan;
      /** Warnings only (e.g. W_UNREACHABLE). */
      readonly diagnostics: readonly Diagnostic[];
    }
  | {
      readonly ok: false;
      readonly plan: null;
      /** At least one error; also any warnings from earlier stages. */
      readonly diagnostics: readonly Diagnostic[];
    };

/** Options for {@link compileGraph}. */
export interface CompileOptions {
  /** Node registry to resolve types against. Default {@link NODE_REGISTRY}. */
  readonly registry?: NodeRegistry;
  /** Tile edge length in pixels, hashed into every content key. Default {@link DEFAULT_TILE_SIZE}. */
  readonly tileSize?: number;
}

function isRegistry(value: NodeRegistry | CompileOptions): value is NodeRegistry {
  return value instanceof Map || (typeof (value as { get?: unknown }).get === "function" && typeof (value as { has?: unknown }).has === "function");
}

/** Canonical plan text: two-space JSON with a trailing newline. */
export function serializePlan(plan: ExecutionPlan): string {
  return `${JSON.stringify(plan, null, 2)}\n`;
}

// ---------------------------------------------------------------------------
// Small deterministic helpers
// ---------------------------------------------------------------------------

/** Code-unit string comparison. Never `localeCompare`: plans must not depend on the host locale. */
function cmp(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function sortedKeys<T>(record: Readonly<Record<string, T>>): string[] {
  return Object.keys(record).sort(cmp);
}

function sortRecord<T>(record: Readonly<Record<string, T>>): Record<string, T> {
  const out: Record<string, T> = {};
  for (const key of sortedKeys(record)) out[key] = record[key] as T;
  return out;
}

function uniqueSorted(values: Iterable<string>): string[] {
  return [...new Set(values)].sort(cmp);
}

/** Binary min-heap of strings (node ids), for Kahn's ready set. */
class MinHeap {
  readonly #items: string[] = [];

  get size(): number {
    return this.#items.length;
  }

  push(value: string): void {
    const items = this.#items;
    items.push(value);
    let i = items.length - 1;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (cmp(items[parent] as string, items[i] as string) <= 0) break;
      [items[parent], items[i]] = [items[i] as string, items[parent] as string];
      i = parent;
    }
  }

  pop(): string | undefined {
    const items = this.#items;
    const top = items[0];
    const last = items.pop();
    if (items.length > 0 && last !== undefined) {
      items[0] = last;
      let i = 0;
      for (;;) {
        const l = 2 * i + 1;
        const r = l + 1;
        let m = i;
        if (l < items.length && cmp(items[l] as string, items[m] as string) < 0) m = l;
        if (r < items.length && cmp(items[r] as string, items[m] as string) < 0) m = r;
        if (m === i) break;
        [items[m], items[i]] = [items[i] as string, items[m] as string];
        i = m;
      }
    }
    return top;
  }
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

function diag(
  code: DiagnosticCode,
  message: string,
  nodes: readonly string[] = [],
  ports: readonly string[] = [],
): Diagnostic {
  return { code, severity: severityOf(code), message, nodes: [...nodes], ports: [...ports] };
}

const CODE_RANK = new Map<DiagnosticCode, number>(DIAGNOSTIC_CODES.map((c, i) => [c, i]));

/** Order diagnostics within a stage independently of input array order. */
function sortDiagnostics(list: Diagnostic[]): Diagnostic[] {
  return list.sort(
    (a, b) =>
      (CODE_RANK.get(a.code) ?? 0) - (CODE_RANK.get(b.code) ?? 0) ||
      cmp(a.nodes.join("\0"), b.nodes.join("\0")) ||
      cmp(a.ports.join("\0"), b.ports.join("\0")) ||
      cmp(a.message, b.message),
  );
}

function failed(diagnostics: readonly Diagnostic[]): CompileResult {
  return { ok: false, plan: null, diagnostics };
}

function formatPath(path: readonly PropertyKey[]): string {
  let out = "";
  for (const key of path) {
    if (typeof key === "number") out += `[${key}]`;
    else out += out === "" ? String(key) : `.${String(key)}`;
  }
  return out;
}

interface Issue {
  readonly path: readonly PropertyKey[];
  readonly message: string;
}

// ---------------------------------------------------------------------------
// Internal graph model
// ---------------------------------------------------------------------------

interface ResolvedNode {
  readonly id: string;
  readonly type: string;
  readonly def: NodeDef;
  /** Params after schema validation (defaults applied). */
  readonly params: ResolvedParams;
}

interface ResolvedEdge {
  readonly from: Endpoint;
  readonly to: Endpoint;
  readonly fromRef: string;
  readonly toRef: string;
  readonly type: PortType;
}

function compareEdges(a: ResolvedEdge, b: ResolvedEdge): number {
  return cmp(a.to.node, b.to.node) || cmp(a.to.port, b.to.port) || cmp(a.from.node, b.from.node) || cmp(a.from.port, b.from.port);
}

// ---------------------------------------------------------------------------
// compileGraph
// ---------------------------------------------------------------------------

/**
 * Compile a graph document into an execution plan.
 *
 * `input` may be the parsed document or its JSON text. Invalid input never
 * throws: every problem is returned as a structured {@link Diagnostic}.
 *
 * Call forms (all equivalent when the defaults are used):
 *
 *     compileGraph(input)
 *     compileGraph(input, registry)
 *     compileGraph(input, registry, { tileSize })
 *     compileGraph(input, { registry, tileSize })
 *
 * An invalid `tileSize` (not a positive integer) is a programmer error and
 * throws a `RangeError`.
 */
export function compileGraph(
  input: unknown,
  registryOrOptions?: NodeRegistry | CompileOptions,
  maybeOptions: CompileOptions = {},
): CompileResult {
  const options: CompileOptions =
    registryOrOptions === undefined
      ? maybeOptions
      : isRegistry(registryOrOptions)
        ? { ...maybeOptions, registry: registryOrOptions }
        : registryOrOptions;
  const registry = options.registry ?? NODE_REGISTRY;
  const tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
  assertTileSize(tileSize);

  // --- A. Parse and validate schema ---------------------------------------
  let raw: unknown = input;
  if (typeof input === "string") {
    try {
      raw = JSON.parse(input);
    } catch (error) {
      const reason = error instanceof Error ? error.message : String(error);
      return failed([diag("E_SCHEMA", `document is not valid JSON: ${reason}`)]);
    }
  }
  const parsed = GraphDocumentSchema.safeParse(raw);
  if (!parsed.success) {
    return failed(parsed.error.issues.map((issue) => schemaDiagnostic(issue, raw)));
  }
  const doc = parsed.data;

  // --- B. Resolve nodes ---------------------------------------------------
  const nodeStage = resolveNodes(doc.nodes, registry);
  if (!nodeStage.ok) return failed(sortDiagnostics(nodeStage.errors));
  const { nodes, outputId } = nodeStage;
  const ids = [...nodes.keys()].sort(cmp);

  // --- C. Resolve edges ---------------------------------------------------
  const edgeStage = resolveEdges(doc.edges, nodes, ids);
  if (edgeStage.errors.length > 0) return failed(sortDiagnostics(edgeStage.errors));
  const { inEdges, outEdges } = edgeStage;

  // --- D. Kahn on the full graph -----------------------------------------
  const order = kahn(ids, inEdges, outEdges);

  // --- E. Cycles ----------------------------------------------------------
  if (order.length < ids.length) {
    const ordered = new Set(order);
    const residual = ids.filter((id) => !ordered.has(id));
    return failed(sortDiagnostics(cycleDiagnostics(residual, outEdges)));
  }

  // --- F. Prune unreachable ----------------------------------------------
  const live = reverseReachable(outputId, inEdges);
  const diagnostics: Diagnostic[] = [];
  for (const id of ids) {
    if (live.has(id)) continue;
    const node = nodes.get(id) as ResolvedNode;
    diagnostics.push(
      diag("W_UNREACHABLE", `node ${id} (${node.type}) does not contribute to OUTPUT and was pruned`, [id]),
    );
  }
  const liveOrder = order.filter((id) => live.has(id));

  // --- G. Evaluate value nodes, fold value inputs -------------------------
  const evaluation = evaluate(liveOrder, nodes, inEdges);
  if (evaluation.errors.length > 0) {
    return failed([...diagnostics, ...sortDiagnostics(evaluation.errors)]);
  }

  // --- H. Content keys and tile margins -----------------------------------
  const canvas = { width: doc.canvas.width, height: doc.canvas.height };
  const keys = computePassKeys(evaluation.passes, canvas, tileSize);
  const margins = computeRequiredMargins(evaluation.passes);
  const passes = evaluation.passes.map((pass): ExecutionPass => {
    const margin = margins.get(pass.node);
    return {
      ...pass,
      key: keys.get(pass.node) ?? null,
      margin: margin?.margin ?? null,
      fullFrame: margin?.fullFrame ?? true,
    };
  });

  // --- I. Emit plan ---------------------------------------------------------
  const plan: ExecutionPlan = {
    format: PLAN_FORMAT,
    version: PLAN_VERSION,
    canvas,
    passes,
  };
  return { ok: true, plan, diagnostics };
}

// ---------------------------------------------------------------------------
// A. Schema diagnostics
// ---------------------------------------------------------------------------

function schemaDiagnostic(issue: Issue, raw: unknown): Diagnostic {
  const where = issue.path.length === 0 ? "document" : formatPath(issue.path);
  const nodes: string[] = [];
  // Attribute node-level issues to the node's id when it has a usable one.
  if (issue.path[0] === "nodes" && typeof issue.path[1] === "number" && isRecord(raw) && Array.isArray(raw["nodes"])) {
    const candidate: unknown = raw["nodes"][issue.path[1]];
    if (isRecord(candidate) && typeof candidate["id"] === "string") nodes.push(candidate["id"]);
  }
  return diag("E_SCHEMA", `${where}: ${issue.message}`, nodes);
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

// ---------------------------------------------------------------------------
// B. Node resolution
// ---------------------------------------------------------------------------

type NodeStage =
  | { readonly ok: true; readonly nodes: Map<string, ResolvedNode>; readonly outputId: string }
  | { readonly ok: false; readonly errors: Diagnostic[] };

function resolveNodes(docNodes: readonly GraphNode[], registry: NodeRegistry): NodeStage {
  const errors: Diagnostic[] = [];

  const counts = new Map<string, number>();
  for (const node of docNodes) counts.set(node.id, (counts.get(node.id) ?? 0) + 1);
  for (const [id, count] of counts) {
    if (count > 1) errors.push(diag("E_DUPLICATE_NODE_ID", `node id ${id} is used by ${count} nodes`, [id]));
  }

  const nodes = new Map<string, ResolvedNode>();
  const outputs: string[] = [];
  for (const node of docNodes) {
    if (node.type === OUTPUT_NODE_TYPE) outputs.push(node.id);
    const def = registry.get(node.type);
    if (def === undefined) {
      errors.push(diag("E_UNKNOWN_NODE_TYPE", `node ${node.id} has unknown type ${JSON.stringify(node.type)}`, [node.id]));
      continue;
    }
    const result = def.params.safeParse(node.params);
    if (!result.success) {
      for (const issue of result.error.issues) {
        errors.push(paramDiagnostic(node.id, node.type, issue));
      }
      continue;
    }
    nodes.set(node.id, { id: node.id, type: node.type, def, params: result.data });
  }

  if (outputs.length === 0) {
    errors.push(diag("E_NO_OUTPUT", `graph has no ${OUTPUT_NODE_TYPE} node`));
  } else if (outputs.length > 1) {
    const sorted = uniqueSorted(outputs);
    errors.push(
      diag("E_MULTIPLE_OUTPUT", `graph has ${outputs.length} ${OUTPUT_NODE_TYPE} nodes (${sorted.join(", ")}); exactly one is required`, sorted),
    );
  }

  const [outputId] = outputs;
  if (errors.length > 0 || outputId === undefined) return { ok: false, errors };
  return { ok: true, nodes, outputId };
}

function paramDiagnostic(id: string, type: string, issue: Issue, extra?: { nodes: string[]; ports: string[]; note: string }): Diagnostic {
  const where = issue.path.length === 0 ? "params" : `params.${formatPath(issue.path)}`;
  const note = extra === undefined ? "" : ` (${extra.note})`;
  return diag(
    "E_PARAM",
    `node ${id} (${type}): ${where}${note}: ${issue.message}`,
    extra === undefined ? [id] : uniqueSorted([id, ...extra.nodes]),
    extra?.ports ?? [],
  );
}

// ---------------------------------------------------------------------------
// C. Edge resolution
// ---------------------------------------------------------------------------

interface EdgeStage {
  readonly errors: Diagnostic[];
  readonly inEdges: Map<string, ResolvedEdge[]>;
  readonly outEdges: Map<string, ResolvedEdge[]>;
}

function resolveEdges(
  docEdges: readonly { readonly from: string; readonly to: string }[],
  nodes: ReadonlyMap<string, ResolvedNode>,
  ids: readonly string[],
): EdgeStage {
  const errors: Diagnostic[] = [];
  const valid: ResolvedEdge[] = [];
  /** Every edge whose target is a real input port, keyed by `"node.port"`: for fan-in and required checks. */
  const drivers = new Map<string, string[]>();

  const sortedEdges = [...docEdges].sort((a, b) => cmp(a.to, b.to) || cmp(a.from, b.from));
  for (const edge of sortedEdges) {
    const from = parseEndpoint(edge.from);
    const to = parseEndpoint(edge.to);
    // The schema already enforces the endpoint pattern; this guards the types.
    if (from === null || to === null) {
      errors.push(diag("E_SCHEMA", `edge ${edge.from} -> ${edge.to}: endpoints must be "<node>.<port>"`));
      continue;
    }
    const label = `edge ${edge.from} -> ${edge.to}`;
    const source = resolvePort(from, "output", nodes, label, errors);
    const target = resolvePort(to, "input", nodes, label, errors);
    if (target !== null) {
      const list = drivers.get(edge.to) ?? [];
      list.push(edge.from);
      drivers.set(edge.to, list);
    }
    if (source === null || target === null) continue;
    if (source !== target) {
      errors.push(
        diag(
          "E_PORT_TYPE_MISMATCH",
          `${label}: cannot connect ${source} output ${edge.from} to ${target} input ${edge.to} (port types must match exactly)`,
          uniqueSorted([from.node, to.node]),
          [edge.from, edge.to],
        ),
      );
      continue;
    }
    valid.push({ from, to, fromRef: edge.from, toRef: edge.to, type: source });
  }

  for (const [toRef, sources] of drivers) {
    if (sources.length < 2) continue;
    const to = parseEndpoint(toRef) as Endpoint;
    const sortedSources = [...sources].sort(cmp);
    errors.push(
      diag(
        "E_INPUT_MULTIPLY_DRIVEN",
        `input ${toRef} is driven by ${sources.length} edges (${sortedSources.join(", ")}); an input takes at most one`,
        uniqueSorted([to.node, ...sortedSources.map((s) => (parseEndpoint(s) as Endpoint).node)]),
        [toRef, ...sortedSources],
      ),
    );
  }

  for (const id of ids) {
    const node = nodes.get(id) as ResolvedNode;
    for (const port of sortedKeys(node.def.inputs)) {
      const def = node.def.inputs[port];
      if (def?.required !== true) continue;
      const ref = formatEndpoint(id, port);
      if (drivers.has(ref)) continue;
      errors.push(
        diag(
          "E_REQUIRED_INPUT_UNCONNECTED",
          `required ${def.type} input ${ref} of node ${id} (${node.type}) is not connected`,
          [id],
          [ref],
        ),
      );
    }
  }

  const inEdges = new Map<string, ResolvedEdge[]>(ids.map((id) => [id, []]));
  const outEdges = new Map<string, ResolvedEdge[]>(ids.map((id) => [id, []]));
  for (const edge of valid) {
    inEdges.get(edge.to.node)?.push(edge);
    outEdges.get(edge.from.node)?.push(edge);
  }
  for (const list of [...inEdges.values(), ...outEdges.values()]) list.sort(compareEdges);

  return { errors, inEdges, outEdges };
}

/** Resolve one endpoint to its port type, reporting E_UNKNOWN_PORT on failure. */
function resolvePort(
  endpoint: Endpoint,
  direction: "input" | "output",
  nodes: ReadonlyMap<string, ResolvedNode>,
  label: string,
  errors: Diagnostic[],
): PortType | null {
  const ref = formatEndpoint(endpoint.node, endpoint.port);
  const role = direction === "output" ? "source" : "target";
  const node = nodes.get(endpoint.node);
  if (node === undefined) {
    errors.push(diag("E_UNKNOWN_PORT", `${label}: ${role} ${ref} refers to unknown node ${endpoint.node}`, [], [ref]));
    return null;
  }
  const wanted = direction === "output" ? node.def.outputs : node.def.inputs;
  const other = direction === "output" ? node.def.inputs : node.def.outputs;
  const port = wanted[endpoint.port];
  if (port !== undefined) return port.type;

  const otherDirection = direction === "output" ? "input" : "output";
  const message = Object.hasOwn(other, endpoint.port)
    ? `${label}: ${ref} is an ${otherDirection} port and cannot be an edge ${role}`
    : `${label}: node ${endpoint.node} (${node.type}) has no ${direction} port ${endpoint.port}` +
      ` (${direction}s: ${sortedKeys(wanted).join(", ") || "none"})`;
  errors.push(diag("E_UNKNOWN_PORT", message, [endpoint.node], [ref]));
  return null;
}

// ---------------------------------------------------------------------------
// D. Kahn's algorithm with deterministic ties (section 3.1)
// ---------------------------------------------------------------------------

function kahn(
  ids: readonly string[],
  inEdges: ReadonlyMap<string, readonly ResolvedEdge[]>,
  outEdges: ReadonlyMap<string, readonly ResolvedEdge[]>,
): string[] {
  // Indegree counts edges, not distinct predecessors.
  const indegree = new Map<string, number>();
  const ready = new MinHeap();
  for (const id of ids) {
    const degree = inEdges.get(id)?.length ?? 0;
    indegree.set(id, degree);
    if (degree === 0) ready.push(id);
  }
  const order: string[] = [];
  for (let v = ready.pop(); v !== undefined; v = ready.pop()) {
    order.push(v);
    // outEdges are sorted by target id, so successors are visited in id order.
    for (const edge of outEdges.get(v) ?? []) {
      const w = edge.to.node;
      const remaining = (indegree.get(w) ?? 0) - 1;
      indegree.set(w, remaining);
      if (remaining === 0) ready.push(w);
    }
  }
  return order;
}

// ---------------------------------------------------------------------------
// E. Cycle extraction (section 3.3)
// ---------------------------------------------------------------------------

/** Tarjan's SCC algorithm, iterative, visiting roots and successors in id order. */
function tarjan(vertices: readonly string[], successors: (v: string) => readonly string[]): string[][] {
  let counter = 0;
  const index = new Map<string, number>();
  const low = new Map<string, number>();
  const onStack = new Set<string>();
  const stack: string[] = [];
  const sccs: string[][] = [];

  const visit = (v: string): void => {
    index.set(v, counter);
    low.set(v, counter);
    counter += 1;
    stack.push(v);
    onStack.add(v);
  };

  for (const root of vertices) {
    if (index.has(root)) continue;
    visit(root);
    const work: { v: string; next: number }[] = [{ v: root, next: 0 }];
    while (work.length > 0) {
      const frame = work[work.length - 1] as { v: string; next: number };
      const succ = successors(frame.v);
      if (frame.next < succ.length) {
        const w = succ[frame.next] as string;
        frame.next += 1;
        if (!index.has(w)) {
          visit(w);
          work.push({ v: w, next: 0 });
        } else if (onStack.has(w)) {
          low.set(frame.v, Math.min(low.get(frame.v) as number, index.get(w) as number));
        }
        continue;
      }
      work.pop();
      const parent = work[work.length - 1];
      if (parent !== undefined) {
        low.set(parent.v, Math.min(low.get(parent.v) as number, low.get(frame.v) as number));
      }
      if (low.get(frame.v) === index.get(frame.v)) {
        const scc: string[] = [];
        for (;;) {
          const w = stack.pop() as string;
          onStack.delete(w);
          scc.push(w);
          if (w === frame.v) break;
        }
        sccs.push(scc.sort(cmp));
      }
    }
  }
  return sccs;
}

function cycleDiagnostics(residual: readonly string[], outEdges: ReadonlyMap<string, readonly ResolvedEdge[]>): Diagnostic[] {
  const inResidual = new Set(residual);
  const successors = new Map<string, string[]>();
  for (const id of residual) {
    const targets = (outEdges.get(id) ?? []).map((e) => e.to.node).filter((w) => inResidual.has(w));
    successors.set(id, uniqueSorted(targets));
  }

  const out: Diagnostic[] = [];
  for (const scc of tarjan(residual, (v) => successors.get(v) ?? [])) {
    const start = scc[0] as string;
    const selfLoop = (outEdges.get(start) ?? []).some((e) => e.to.node === start);
    // Singletons without a self-edge are only downstream of a cycle: skip them.
    if (scc.length === 1 && !selfLoop) continue;
    const path = findCycle(start, new Set(scc), outEdges);
    const ports = path.flatMap((e) => [e.fromRef, e.toRef]);
    out.push(diag("E_CYCLE", `graph contains a cycle: ${ports.join(" -> ")}`, path.map((e) => e.from.node), ports));
  }
  return out;
}

/**
 * DFS from `start` (the SCC's smallest id), staying inside the SCC and taking
 * edges in id order, until an edge returns to `start`. Returns that edge path.
 */
function findCycle(
  start: string,
  scc: ReadonlySet<string>,
  outEdges: ReadonlyMap<string, readonly ResolvedEdge[]>,
): ResolvedEdge[] {
  const inside = (v: string): readonly ResolvedEdge[] => (outEdges.get(v) ?? []).filter((e) => scc.has(e.to.node));
  const visited = new Set<string>([start]);
  const path: ResolvedEdge[] = [];
  const frames: { edges: readonly ResolvedEdge[]; next: number }[] = [{ edges: inside(start), next: 0 }];
  while (frames.length > 0) {
    const frame = frames[frames.length - 1] as { edges: readonly ResolvedEdge[]; next: number };
    if (frame.next >= frame.edges.length) {
      frames.pop();
      path.pop();
      continue;
    }
    const edge = frame.edges[frame.next] as ResolvedEdge;
    frame.next += 1;
    if (edge.to.node === start) {
      path.push(edge);
      return path;
    }
    if (visited.has(edge.to.node)) continue;
    visited.add(edge.to.node);
    path.push(edge);
    frames.push({ edges: inside(edge.to.node), next: 0 });
  }
  // Unreachable: every node of a cyclic SCC lies on a cycle through `start`.
  throw new Error(`internal error: no cycle through ${start} in its strongly connected component`);
}

// ---------------------------------------------------------------------------
// F. Reachability (section 3.2)
// ---------------------------------------------------------------------------

function reverseReachable(outputId: string, inEdges: ReadonlyMap<string, readonly ResolvedEdge[]>): Set<string> {
  const live = new Set<string>([outputId]);
  const queue: string[] = [outputId];
  for (let head = 0; head < queue.length; head += 1) {
    const v = queue[head] as string;
    for (const edge of inEdges.get(v) ?? []) {
      const u = edge.from.node;
      if (live.has(u)) continue;
      live.add(u);
      queue.push(u);
    }
  }
  return live;
}

// ---------------------------------------------------------------------------
// G + H. Value-node evaluation and pass emission
// ---------------------------------------------------------------------------

interface Evaluation {
  readonly errors: Diagnostic[];
  readonly passes: ExecutionPass[];
}

function evaluate(
  liveOrder: readonly string[],
  nodes: ReadonlyMap<string, ResolvedNode>,
  inEdges: ReadonlyMap<string, readonly ResolvedEdge[]>,
): Evaluation {
  const errors: Diagnostic[] = [];
  const passes: ExecutionPass[] = [];
  const values = new Map<string, Readonly<Record<string, PortValue>>>();
  /** Nodes that could not be resolved; dependents are skipped without extra noise. */
  const broken = new Set<string>();

  for (const id of liveOrder) {
    const node = nodes.get(id) as ResolvedNode;
    const incoming = inEdges.get(id) ?? [];

    // Collect value inputs from upstream value nodes.
    const valueInputs: Record<string, PortValue> = {};
    const valueEdges: ResolvedEdge[] = [];
    let upstreamBroken = false;
    for (const edge of incoming) {
      if (!isValueType(edge.type)) continue;
      const value = values.get(edge.from.node)?.[edge.from.port];
      if (value === undefined) {
        upstreamBroken = true;
        continue;
      }
      valueInputs[edge.to.port] = value;
      valueEdges.push(edge);
    }
    if (upstreamBroken || incoming.some((e) => broken.has(e.from.node))) {
      broken.add(id);
      continue;
    }

    // Fold connected scalar/vec2 inputs over the param of the same name, then re-validate.
    let params = node.params;
    const folded = valueEdges.filter((e) => node.def.paramNames.includes(e.to.port));
    if (folded.length > 0) {
      const candidate: Record<string, unknown> = { ...node.params };
      for (const edge of folded) candidate[edge.to.port] = valueInputs[edge.to.port];
      const result = node.def.params.safeParse(candidate);
      if (!result.success) {
        for (const issue of result.error.issues) {
          const driver = folded.find((e) => e.to.port === issue.path[0]);
          errors.push(
            paramDiagnostic(
              id,
              node.type,
              issue,
              driver === undefined
                ? undefined
                : { nodes: [driver.from.node], ports: [driver.toRef, driver.fromRef], note: `driven by ${driver.fromRef}` },
            ),
          );
        }
        broken.add(id);
        continue;
      }
      params = result.data;
    }

    const problems = node.def.validate?.(params, valueInputs) ?? [];
    if (problems.length > 0) {
      const sources = valueEdges.map((e) => e.from.node);
      for (const problem of problems) {
        errors.push(diag("E_PARAM", `node ${id} (${node.type}): ${problem}`, uniqueSorted([id, ...sources])));
      }
      broken.add(id);
      continue;
    }

    if (node.def.evaluate !== undefined) {
      values.set(id, node.def.evaluate(params, valueInputs));
      continue;
    }
    passes.push(emitPass(node, params, valueInputs, incoming));
  }
  return { errors, passes };
}

function emitPass(
  node: ResolvedNode,
  params: ResolvedParams,
  valueInputs: ValueInputs,
  incoming: readonly ResolvedEdge[],
): ExecutionPass {
  const { def } = node;
  if (def.kernel === null) throw new Error(`internal error: value node ${node.id} reached pass emission`);

  const inputs: Record<string, string> = {};
  for (const edge of incoming) {
    if (isTextureType(edge.type)) inputs[edge.to.port] = edge.from.node;
  }

  const uniforms: Record<string, UniformValue> = sortRecord(def.uniforms(params, valueInputs));

  const outputPort = node.type === OUTPUT_NODE_TYPE ? def.inputs["in"] : Object.values(def.outputs)[0];
  if (outputPort === undefined || !isTextureType(outputPort.type)) {
    throw new Error(`internal error: node type ${node.type} has no texture output`);
  }

  const r = def.radius(params);
  if (Number.isFinite(r) && !(Number.isInteger(r) && r >= 0)) {
    throw new Error(`node type ${node.type}: radius() must return a non-negative integer or Infinity, got ${r}`);
  }

  const resources = def.resources?.(params) ?? {};
  const pass: ExecutionPass = {
    node: node.id,
    kernel: def.kernel,
    inputs: sortRecord(inputs),
    ...(Object.keys(resources).length > 0 ? { resources: sortRecord(resources) } : {}),
    uniforms,
    output: { type: outputPort.type, format: TEXTURE_FORMATS[outputPort.type] },
    radius: Number.isFinite(r) ? r : null,
    // Filled in by stage H once every pass exists.
    key: null,
  };
  return pass;
}
