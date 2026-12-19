import { describe, expect, it } from "vitest";
import { getKernelMeta } from "@inkgraph/shader-lib";
import { computeLivenessIntervals, outputPassIndex, selectCheckpoints, type LivenessInterval } from "../src/index.js";
import { compileTwoColorRiso, diamondPlan, linearPlan, plan } from "./helpers.js";

function byNode(intervals: readonly LivenessInterval[]): Map<string, LivenessInterval> {
  return new Map(intervals.map((i) => [i.node, i]));
}

describe("computeLivenessIntervals", () => {
  it("gives a linear chain intervals that end at the next pass", () => {
    const intervals = computeLivenessIntervals(linearPlan(4));
    expect(intervals.map((i) => [i.node, i.startPass, i.endPass, i.fanOut])).toEqual([
      ["n0", 0, 1, 1],
      ["n1", 1, 2, 1],
      ["n2", 2, 3, 1],
      ["n3", 3, 4, 1],
      ["out", 4, 4, 0],
    ]);
    expect(intervals[0]?.consumers).toEqual(["n1"]);
  });

  it("extends a fan-out source to its last reader in a diamond", () => {
    const m = byNode(computeLivenessIntervals(diamondPlan()));
    expect(m.get("src")).toMatchObject({ startPass: 0, endPass: 2, consumers: ["left", "right"], fanOut: 2 });
    expect(m.get("left")).toMatchObject({ startPass: 1, endPass: 3, fanOut: 1 });
    expect(m.get("right")).toMatchObject({ startPass: 2, endPass: 3, fanOut: 1 });
    expect(m.get("mix")).toMatchObject({ startPass: 3, endPass: 4, consumers: ["out"] });
    expect(m.get("out")).toMatchObject({ startPass: 4, endPass: 4, consumers: [], fanOut: 0 });
  });

  it("counts a consumer reading one producer on two ports once", () => {
    const p = plan([{ node: "src" }, { node: "mix", inputs: { a: "src", b: "src" } }, { node: "out", kernel: "output@1", inputs: { in: "mix" } }]);
    const m = byNode(computeLivenessIntervals(p));
    expect(m.get("src")).toMatchObject({ consumers: ["mix"], fanOut: 1, endPass: 1 });
  });

  it("computes exact intervals for the two-color-riso fixture", () => {
    const riso = compileTwoColorRiso();
    const intervals = computeLivenessIntervals(riso);
    const index = new Map(riso.passes.map((p, i) => [p.node, i]));
    const m = byNode(intervals);
    expect(intervals).toHaveLength(riso.passes.length);
    // Every interval runs from its writer to its last reader.
    for (const pass of riso.passes) {
      for (const producer of Object.values(pass.inputs)) {
        const interval = m.get(producer) as LivenessInterval;
        expect(interval.startPass).toBeLessThan(index.get(pass.node) as number);
        expect(interval.endPass).toBeGreaterThanOrEqual(index.get(pass.node) as number);
        expect(interval.consumers).toContain(pass.node);
      }
    }
    expect(m.get("src")?.consumers).toEqual(["sep_blue", "sep_red"].sort((a, b) => (index.get(a) as number) - (index.get(b) as number)));
    expect(m.get("src")?.endPass).toBe(Math.max(index.get("sep_red") as number, index.get("sep_blue") as number));
    expect(m.get("blue_layer")?.endPass).toBe(index.get("out"));
    expect(m.get("out")).toMatchObject({ startPass: riso.passes.length - 1, endPass: riso.passes.length - 1, fanOut: 0 });
    expect(m.has("pal")).toBe(false); // value node: folded into uniforms, never a pass
  });

  it("rejects plans that are not in topological order", () => {
    const p = plan([{ node: "b", inputs: { in: "a" } }, { node: "a" }]);
    expect(() => computeLivenessIntervals(p)).toThrow(/not an earlier pass/);
  });

  it("rejects duplicate passes", () => {
    expect(() => computeLivenessIntervals(plan([{ node: "a" }, { node: "a" }]))).toThrow(/more than once/);
  });

  it("handles an empty plan", () => {
    expect(computeLivenessIntervals(plan([]))).toEqual([]);
    expect(outputPassIndex(plan([]))).toBe(-1);
  });
});

describe("selectCheckpoints", () => {
  it("always checkpoints OUTPUT", () => {
    expect([...selectCheckpoints(linearPlan(3))]).toEqual(["out"]);
  });

  it("treats the last pass as OUTPUT when no pass uses output@1", () => {
    const p = plan([{ node: "a" }, { node: "b", inputs: { in: "a" } }]);
    expect(outputPassIndex(p)).toBe(1);
    expect([...selectCheckpoints(p, () => undefined)]).toEqual(["b"]);
  });

  it("checkpoints fan-out nodes in a diamond", () => {
    expect([...selectCheckpoints(diamondPlan())]).toEqual(["src", "out"]);
  });

  it("checkpoints kernels that declare checkpointHint", () => {
    const p = plan([
      { node: "sep", type: "mask" },
      { node: "gain", kernel: "dot_gain@1", type: "mask", inputs: { in: "sep" } },
      { node: "gray", kernel: "mask_to_gray@1", inputs: { in: "gain" } },
      { node: "out", kernel: "output@1", inputs: { in: "gray" } },
    ]);
    expect(getKernelMeta("dot_gain@1")?.checkpointHint).toBe(true);
    expect([...selectCheckpoints(p)]).toEqual(["gain", "out"]);
    // A custom lookup overrides the manifest.
    expect([...selectCheckpoints(p, (id) => ({ checkpointHint: id === "mask_to_gray@1" }))]).toEqual(["gray", "out"]);
  });

  it("does not checkpoint a node read twice by the same consumer", () => {
    const p = plan([{ node: "src" }, { node: "mix", inputs: { a: "src", b: "src" } }, { node: "out", kernel: "output@1", inputs: { in: "mix" } }]);
    expect([...selectCheckpoints(p, () => undefined)]).toEqual(["out"]);
  });

  it("picks src (fan-out) and out for the two-color-riso fixture", () => {
    expect([...selectCheckpoints(compileTwoColorRiso())].sort()).toEqual(["out", "src"]);
  });
});
