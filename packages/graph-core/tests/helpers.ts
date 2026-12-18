import { readFileSync } from "node:fs";
import { z } from "zod";
import {
  BUILTIN_NODES,
  createRegistry,
  defineNode,
  type CompileResult,
  type Diagnostic,
  type DiagnosticCode,
  type ExecutionPass,
  type ExecutionPlan,
} from "../src/index.js";

export interface NodeSpec {
  readonly id: string;
  readonly type: string;
  readonly params?: Record<string, unknown>;
}

/** Build a graph document. Edges are `[from, to]` pairs. */
export function graph(
  nodes: readonly NodeSpec[],
  edges: readonly (readonly [string, string])[],
  canvas: { width: number; height: number } = { width: 256, height: 256 },
): {
  format: "inkgraph";
  version: 1;
  canvas: { width: number; height: number };
  nodes: { id: string; type: string; params: Record<string, unknown> }[];
  edges: { from: string; to: string }[];
} {
  return {
    format: "inkgraph",
    version: 1,
    canvas,
    nodes: nodes.map((n) => ({ id: n.id, type: n.type, params: n.params ?? {} })),
    edges: edges.map(([from, to]) => ({ from, to })),
  };
}

export const FIXTURE_URL = new URL("./fixtures/two-color-riso.inkgraph.json", import.meta.url);

/** The worked two-color Riso example from docs/architecture.md section 1, as JSON text. */
export function twoColorRisoText(): string {
  return readFileSync(FIXTURE_URL, "utf8");
}

export function twoColorRiso(): ReturnType<typeof graph> {
  return JSON.parse(twoColorRisoText()) as ReturnType<typeof graph>;
}

export function codes(result: CompileResult): DiagnosticCode[] {
  return result.diagnostics.map((d) => d.code);
}

export function errorsOf(result: CompileResult): Diagnostic[] {
  return result.diagnostics.filter((d) => d.severity === "error");
}

export function expectOk(result: CompileResult): ExecutionPlan {
  if (!result.ok) {
    throw new Error(`expected compile to succeed, got:\n${JSON.stringify(result.diagnostics, null, 2)}`);
  }
  return result.plan;
}

export function passOf(plan: ExecutionPlan, node: string): ExecutionPass {
  const pass = plan.passes.find((p) => p.node === node);
  if (pass === undefined) throw new Error(`no pass for node ${node}`);
  return pass;
}

/**
 * A test-only node with two inputs of the same type, so one source can drive
 * two ports of the same consumer (`src.out -> mix.a`, `src.out -> mix.b`).
 */
export const Mix = defineNode({
  type: "Mix",
  kernel: "test_mix@1",
  inputs: {
    a: { type: "mask", required: true },
    b: { type: "mask", required: true },
  },
  outputs: { out: { type: "mask" } },
  params: z.strictObject({
    t: z.number().min(0).max(1).default(0.5),
  }),
});

export const TEST_REGISTRY = createRegistry([...BUILTIN_NODES, Mix]);

/** Deterministic permutation (LCG-driven Fisher-Yates). */
export function shuffle<T>(items: readonly T[], seed: number): T[] {
  const out = [...items];
  let state = seed >>> 0;
  for (let i = out.length - 1; i > 0; i -= 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const j = state % (i + 1);
    [out[i], out[j]] = [out[j] as T, out[i] as T];
  }
  return out;
}
