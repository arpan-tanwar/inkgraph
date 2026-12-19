import { readFileSync } from "node:fs";
import { compileGraph, type ExecutionPass, type ExecutionPlan } from "@inkgraph/graph-core";

/** The worked two-color Riso example (architecture.md section 1), shared with graph-core's tests. */
export const TWO_COLOR_RISO_URL = new URL("../../graph-core/tests/fixtures/two-color-riso.inkgraph.json", import.meta.url);

export function compileTwoColorRiso(): ExecutionPlan {
  const result = compileGraph(JSON.parse(readFileSync(TWO_COLOR_RISO_URL, "utf8")));
  if (!result.ok) throw new Error(`fixture failed to compile:\n${JSON.stringify(result.diagnostics, null, 2)}`);
  return result.plan;
}

export interface PassSpec {
  readonly node: string;
  readonly kernel?: string;
  readonly inputs?: Record<string, string>;
  readonly type?: "rgba" | "mask";
}

/** Build a hand-written plan; passes must be listed in topological order. */
export function plan(passes: readonly PassSpec[], canvas = { width: 512, height: 512 }): ExecutionPlan {
  return {
    format: "inkplan",
    version: 1,
    canvas,
    passes: passes.map(
      (p): ExecutionPass => ({
        node: p.node,
        kernel: p.kernel ?? "test_kernel@1",
        inputs: p.inputs ?? {},
        uniforms: {},
        output: p.type === "mask" ? { type: "mask", format: "R8" } : { type: "rgba", format: "RGBA16F" },
        radius: 0,
        key: null,
      }),
    ),
  };
}

/** a -> b -> c -> d -> out, all rgba. */
export function linearPlan(length = 4): ExecutionPlan {
  const nodes = Array.from({ length }, (_, i) => `n${i}`);
  return plan([
    ...nodes.map((node, i) => (i === 0 ? { node } : { node, inputs: { in: nodes[i - 1] as string } })),
    { node: "out", kernel: "output@1", inputs: { in: nodes[length - 1] as string } },
  ]);
}

/**
 * Diamond:   src -> left  -> mix -> out
 *            src -> right -> mix
 */
export function diamondPlan(): ExecutionPlan {
  return plan([
    { node: "src" },
    { node: "left", inputs: { in: "src" } },
    { node: "right", inputs: { in: "src" } },
    { node: "mix", inputs: { a: "left", b: "right" } },
    { node: "out", kernel: "output@1", inputs: { in: "mix" } },
  ]);
}
