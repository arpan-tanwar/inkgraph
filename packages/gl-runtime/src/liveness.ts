/**
 * Pass liveness and checkpoint selection (docs/architecture.md, sections 5.2
 * and 5.4).
 *
 * A pass output is live from the pass that writes it to the last pass that
 * reads it. Intervals come straight from the plan's pass order: the runtime
 * never re-derives graph structure (design invariant 2).
 *
 * Browser-safe: no DOM, no Node APIs.
 */
import type { ExecutionPass, ExecutionPlan } from "@inkgraph/graph-core";
import { getKernelMeta as defaultGetKernelMeta } from "@inkgraph/shader-lib";

/** Liveness of one pass output, in pass indices (inclusive on both ends). */
export interface LivenessInterval {
  /** Node id of the pass that writes this output. */
  readonly node: string;
  /** Index of the pass that writes the output. */
  readonly startPass: number;
  /**
   * Index of the last pass that reads the output. Equal to `startPass` for
   * a pass nobody reads; the final `OUTPUT` pass stays live through
   * `passes.length - 1`.
   */
  readonly endPass: number;
  /** Distinct consumer node ids, in pass order. */
  readonly consumers: readonly string[];
  /** Number of distinct consumers (`consumers.length`). */
  readonly fanOut: number;
}

/** The part of a kernel's metadata checkpoint selection needs. Any `KernelMeta` satisfies it. */
export interface CheckpointKernelMeta {
  readonly checkpointHint: boolean;
}

/** Kernel metadata lookup; returns `undefined` for unknown kernels. */
export type KernelMetaLookup = (kernelId: string) => CheckpointKernelMeta | undefined;

/** Kernel id of the `OUTPUT` node's pass (graph-core registry, shader-lib manifest). */
export const OUTPUT_KERNEL_ID = "output@1";

/**
 * Index of the plan's `OUTPUT` pass. graph-core guarantees exactly one
 * `OUTPUT` and prunes everything that does not reach it, so `OUTPUT` is the
 * unique sink and therefore the last pass of any topological order. A pass
 * with the `output@1` kernel is preferred if present; otherwise the last pass
 * is used. Returns `-1` for an empty plan.
 */
export function outputPassIndex(plan: Pick<ExecutionPlan, "passes">): number {
  const { passes } = plan;
  for (let i = passes.length - 1; i >= 0; i -= 1) {
    if ((passes[i] as ExecutionPass).kernel === OUTPUT_KERNEL_ID) return i;
  }
  return passes.length - 1;
}

/**
 * Exact liveness interval of every pass output, in pass order.
 *
 * Throws if the plan is not in topological order (a pass reads a node that is
 * not an earlier pass) or lists a node twice; both are programmer errors, a
 * compiled plan never does either.
 */
export function computeLivenessIntervals(plan: Pick<ExecutionPlan, "passes">): readonly LivenessInterval[] {
  const { passes } = plan;
  const indexOf = new Map<string, number>();
  const consumers: string[][] = passes.map(() => []);
  const ends: number[] = passes.map((_, i) => i);

  passes.forEach((pass, i) => {
    if (indexOf.has(pass.node)) throw new Error(`pass ${pass.node} appears more than once`);
    // Sorted port order keeps the scan deterministic; consumers stay in pass order regardless.
    for (const port of Object.keys(pass.inputs).sort()) {
      const producer = pass.inputs[port] as string;
      const p = indexOf.get(producer);
      if (p === undefined) {
        throw new Error(
          `pass ${pass.node} reads ${producer} (port ${port}), which is not an earlier pass (passes must be in topological order)`,
        );
      }
      const list = consumers[p] as string[];
      if (list[list.length - 1] !== pass.node) list.push(pass.node);
      ends[p] = i;
    }
    indexOf.set(pass.node, i);
  });

  const out = outputPassIndex(plan);
  if (out >= 0) ends[out] = Math.max(ends[out] as number, passes.length - 1);

  return passes.map((pass, i) => {
    const list = consumers[i] as string[];
    return Object.freeze({
      node: pass.node,
      startPass: i,
      endPass: ends[i] as number,
      consumers: Object.freeze([...list]),
      fanOut: list.length,
    });
  });
}

/**
 * Passes whose outputs the tile cache should keep (section 5.4):
 *
 * - the `OUTPUT` pass,
 * - any pass whose kernel declares `checkpointHint: true` (expensive kernels),
 * - any pass whose output fans out to more than one distinct consumer.
 *
 * Kernels unknown to `getKernelMeta` are treated as not hinted. The result
 * iterates in pass order.
 */
export function selectCheckpoints(
  plan: Pick<ExecutionPlan, "passes">,
  getKernelMeta: KernelMetaLookup = defaultGetKernelMeta,
): ReadonlySet<string> {
  const intervals = computeLivenessIntervals(plan);
  const out = outputPassIndex(plan);
  const result = new Set<string>();
  plan.passes.forEach((pass, i) => {
    const interval = intervals[i] as LivenessInterval;
    if (i === out || getKernelMeta(pass.kernel)?.checkpointHint === true || interval.fanOut > 1) {
      result.add(pass.node);
    }
  });
  return result;
}
