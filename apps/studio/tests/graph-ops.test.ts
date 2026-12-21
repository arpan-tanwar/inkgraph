import {
  NODE_ID_PATTERN,
  NODE_REGISTRY,
  OUTPUT_NODE_TYPE,
  compileGraph,
  type ExecutionPlan,
  type GraphDocument,
} from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import {
  NODE_CATALOG,
  PORT_COLORS,
  PORT_LABELS,
  SIGNAL_BAR_COUNT,
  addNode,
  applyBypassedNodes,
  canBypassNode,
  canConnectPorts,
  computeCablePath,
  computeNodeSignalBars,
  connectPorts,
  disconnectEdge,
  getCatalogEntry,
  makeNodeId,
  removeNode,
  resetNodeParams,
  updateNodeParam,
} from "../src/lib/graph-ops";
import { getPreset, PRESETS } from "../src/lib/presets";

function compileOk(doc: GraphDocument): ExecutionPlan {
  const result = compileGraph(doc);
  if (!result.ok) throw new Error(result.diagnostics.map((d) => `${d.code}: ${d.message}`).join("\n"));
  return result.plan;
}

const zine = (): GraphDocument => getPreset("riso_zine").document;
const dotGain = (): GraphDocument => getPreset("riso_dot_gain").document;

function nodeIds(doc: GraphDocument): string[] {
  return doc.nodes.map((n) => n.id);
}

describe("port styling", () => {
  it("covers every port type with the RISO-HW palette", () => {
    expect(PORT_COLORS).toEqual({
      rgba: "#FF3B1D",
      mask: "#1E40FF",
      palette: "#111111",
      scalar: "#B8FF00",
      vec2: "#6E685D",
    });
    expect(PORT_LABELS).toEqual({ rgba: "RGBA", mask: "MASK", palette: "PAL", scalar: "VAL", vec2: "VEC2" });
  });
});

describe("NODE_CATALOG", () => {
  it("lists every registry node except OUTPUT, once each", () => {
    const registryTypes = [...NODE_REGISTRY.keys()].filter((t) => t !== OUTPUT_NODE_TYPE).sort();
    expect(NODE_CATALOG.map((e) => e.type).sort()).toEqual(registryTypes);
    expect(getCatalogEntry(OUTPUT_NODE_TYPE)).toBeUndefined();
  });

  it("has print-technique titles", () => {
    expect(NODE_CATALOG.map((e) => e.title)).toEqual([
      "Paper Stock",
      "Image Source",
      "Spot Palette",
      "Spot Separation",
      "AM Halftone",
      "Riso Misregister",
      "Ink Layer",
      "Mask → Gray",
      "Dot Gain",
      "Scalar Value",
      "Vec2 Value",
    ]);
    for (const e of NODE_CATALOG) expect(e.description.length).toBeGreaterThan(10);
  });

  it("default param factories are schema-valid and fresh each call", () => {
    for (const entry of NODE_CATALOG) {
      const def = NODE_REGISTRY.get(entry.type);
      expect(def, entry.type).toBeDefined();
      expect(def?.params.safeParse(entry.defaultParams()).success, entry.type).toBe(true);
      expect(entry.defaultParams()).not.toBe(entry.defaultParams());
    }
  });
});

describe("makeNodeId", () => {
  it("snake-cases the type and picks the smallest free suffix", () => {
    const doc = zine();
    expect(makeNodeId(doc, "AMHalftone")).toBe("am_halftone_1");
    expect(makeNodeId(doc, "DotGain")).toBe("dot_gain_1");
    expect(makeNodeId(doc, "Vec2Value")).toBe("vec2_value_1");
    expect(makeNodeId(doc, "MaskToGray")).toBe("mask_to_gray_1");
    const withOne = { ...doc, nodes: [...doc.nodes, { id: "dot_gain_1", type: "DotGain", params: {} }] };
    expect(makeNodeId(withOne, "DotGain")).toBe("dot_gain_2");
  });

  it("always yields unique, regex-compliant ids", () => {
    let doc = zine();
    for (const type of [...NODE_REGISTRY.keys(), "weird-Type!", "9Lives", "x"]) {
      for (let i = 0; i < 3; i++) {
        const id = makeNodeId(doc, type);
        expect(id).toMatch(NODE_ID_PATTERN);
        expect(nodeIds(doc)).not.toContain(id);
        doc = { ...doc, nodes: [...doc.nodes, { id, type, params: {} }] };
      }
    }
  });
});

describe("addNode / removeNode", () => {
  it("adds a node with catalog defaults without mutating the input", () => {
    const doc = zine();
    const before = JSON.stringify(doc);
    const { doc: next, nodeId } = addNode(doc, "DotGain");
    expect(nodeId).toBe("dot_gain_1");
    expect(next.nodes).toHaveLength(doc.nodes.length + 1);
    expect(next.nodes.at(-1)).toEqual({ id: "dot_gain_1", type: "DotGain", params: { amount: 0.15, iterations: 2 } });
    expect(JSON.stringify(doc)).toBe(before);
    // Its required input is still unpatched.
    expect(compileGraph(next).diagnostics.map((d) => d.code)).toContain("E_REQUIRED_INPUT_UNCONNECTED");
  });

  it("a dangling input-less node is only an unreachable warning", () => {
    const { doc: next, nodeId } = addNode(zine(), "PaperStock");
    expect(nodeId).toBe("paper_stock_1");
    const result = compileGraph(next);
    expect(result.ok).toBe(true);
    expect(result.diagnostics.map((d) => d.code)).toContain("W_UNREACHABLE");
  });

  it("rejects unknown types and a second OUTPUT", () => {
    expect(() => addNode(zine(), "Nope")).toThrow(/unknown node type/);
    expect(() => addNode(zine(), OUTPUT_NODE_TYPE)).toThrow(/already has an OUTPUT/);
  });

  it("removes a node and all incident edges", () => {
    const doc = zine();
    const next = removeNode(doc, "misreg_blue");
    expect(nodeIds(next)).not.toContain("misreg_blue");
    expect(next.edges.some((e) => e.from.startsWith("misreg_blue.") || e.to.startsWith("misreg_blue."))).toBe(false);
    expect(next.edges).toHaveLength(doc.edges.length - 2);
    expect(nodeIds(doc)).toContain("misreg_blue");
  });

  it("protects OUTPUT and ignores missing nodes", () => {
    const doc = zine();
    expect(removeNode(doc, "out")).toBe(doc);
    expect(removeNode(doc, "ghost")).toBe(doc);
  });
});

describe("canConnectPorts", () => {
  const doc = zine();

  it("accepts a matching output → input", () => {
    expect(canConnectPorts(doc, "sep_red.out", "misreg_blue.in")).toEqual({ ok: true });
  });

  it("rejects malformed endpoints and missing nodes/ports", () => {
    expect(canConnectPorts(doc, "bad", "out.in").ok).toBe(false);
    expect(canConnectPorts(doc, "src.out", "Out.in").ok).toBe(false);
    expect(canConnectPorts(doc, "ghost.out", "out.in")).toMatchObject({ ok: false, reason: "no node ghost" });
    expect(canConnectPorts(doc, "src.nope", "out.in")).toMatchObject({ ok: false, reason: expect.stringMatching(/no output nope/) });
    expect(canConnectPorts(doc, "paper.out", "red_layer.nope")).toMatchObject({ ok: false, reason: expect.stringMatching(/no input nope/) });
  });

  it("enforces direction", () => {
    expect(canConnectPorts(doc, "red_layer.base", "out.in")).toMatchObject({ ok: false, reason: expect.stringMatching(/is an input/) });
    expect(canConnectPorts(doc, "paper.out", "src.out")).toMatchObject({ ok: false, reason: expect.stringMatching(/is an output/) });
  });

  it("rejects self-loops", () => {
    expect(canConnectPorts(doc, "screen_red.out", "screen_red.in")).toMatchObject({ ok: false, reason: expect.stringMatching(/itself/) });
  });

  it("requires an exact port type match", () => {
    expect(canConnectPorts(doc, "paper.out", "screen_red.in")).toMatchObject({ ok: false, reason: "RGBA cannot drive MASK" });
    expect(canConnectPorts(doc, "pal.out", "red_layer.base")).toMatchObject({ ok: false, reason: "PAL cannot drive RGBA" });
  });

  it("rejects cables that would close a loop", () => {
    // screen_blue → gain_blue → misreg_blue: feeding misreg back upstream closes a loop.
    const g = dotGain();
    expect(canConnectPorts(g, "misreg_blue.out", "red_layer.coverage")).toEqual({ ok: true });
    expect(canConnectPorts(g, "misreg_blue.out", "gain_blue.in")).toMatchObject({ ok: false, reason: expect.stringMatching(/loop/) });
    expect(canConnectPorts(g, "misreg_blue.out", "screen_blue.in")).toMatchObject({ ok: false, reason: expect.stringMatching(/loop/) });
    // Re-patching the edge that already drives the input is not a loop.
    expect(canConnectPorts(g, "gain_blue.out", "misreg_blue.in")).toEqual({ ok: true });
  });
});

describe("connectPorts / disconnectEdge", () => {
  it("replaces the existing driver (single-driver rule)", () => {
    const doc = zine();
    const result = connectPorts(doc, "sep_red.out", "misreg_blue.in");
    expect(result.ok).toBe(true);
    if (!result.ok) return;
    const into = result.doc.edges.filter((e) => e.to === "misreg_blue.in");
    expect(into).toEqual([{ from: "sep_red.out", to: "misreg_blue.in" }]);
    expect(result.replaced).toEqual({ from: "screen_blue.out", to: "misreg_blue.in" });
    expect(result.doc.edges).toHaveLength(doc.edges.length);
    expect(doc.edges).toContainEqual({ from: "screen_blue.out", to: "misreg_blue.in" });
    compileOk(result.doc);
  });

  it("adds a new edge to a free input and returns doc for a duplicate", () => {
    const base = disconnectEdge(zine(), "misreg_blue.in");
    const added = connectPorts(base, "screen_blue.out", "misreg_blue.in");
    expect(added).toMatchObject({ ok: true, replaced: null });
    if (!added.ok) return;
    expect(added.doc.edges).toHaveLength(base.edges.length + 1);
    const again = connectPorts(added.doc, "screen_blue.out", "misreg_blue.in");
    expect(again.ok && again.doc).toBe(added.doc);
  });

  it("returns the failure reason for invalid connections", () => {
    expect(connectPorts(zine(), "paper.out", "screen_red.in")).toEqual({ ok: false, reason: "RGBA cannot drive MASK" });
  });

  it("disconnects by target endpoint", () => {
    const doc = zine();
    const next = disconnectEdge(doc, "blue_layer.coverage");
    expect(next.edges).toHaveLength(doc.edges.length - 1);
    expect(next.edges.some((e) => e.to === "blue_layer.coverage")).toBe(false);
    expect(disconnectEdge(doc, "nobody.in")).toBe(doc);
    const result = compileGraph(next);
    expect(result.ok).toBe(false);
    expect(result.diagnostics.map((d) => d.code)).toContain("E_REQUIRED_INPUT_UNCONNECTED");
  });
});

describe("updateNodeParam / resetNodeParams", () => {
  it("updates immutably and short-circuits unchanged values", () => {
    const doc = zine();
    const next = updateNodeParam(doc, "screen_red", "lpi", 100);
    expect(next.nodes.find((n) => n.id === "screen_red")?.params["lpi"]).toBe(100);
    expect(doc.nodes.find((n) => n.id === "screen_red")?.params["lpi"]).toBe(85);
    // Untouched nodes are shared.
    expect(next.nodes.find((n) => n.id === "paper")).toBe(doc.nodes.find((n) => n.id === "paper"));
    expect(updateNodeParam(doc, "screen_red", "lpi", 85)).toBe(doc);
    expect(updateNodeParam(doc, "ghost", "lpi", 1)).toBe(doc);
  });

  it("resets to schema defaults", () => {
    let doc = updateNodeParam(zine(), "screen_red", "lpi", 133);
    doc = updateNodeParam(doc, "screen_red", "angleDeg", 7);
    const reset = resetNodeParams(doc, "screen_red");
    expect(reset.nodes.find((n) => n.id === "screen_red")?.params).toEqual({ lpi: 85, angleDeg: 45, dpi: 600 });
    const paper = resetNodeParams(zine(), "paper");
    expect(paper.nodes.find((n) => n.id === "paper")?.params).toEqual({ tone: "#F3EFE6", grain: 0.25 });
  });

  it("preserves params that have no default", () => {
    const doc = zine();
    const src = resetNodeParams(doc, "src");
    expect(src).toBe(doc); // uri has no default and nothing else to reset
    const pal = resetNodeParams(doc, "pal");
    expect(pal.nodes.find((n) => n.id === "pal")?.params).toEqual({ inks: ["#FF3B1D", "#1E40FF"] });
    const sep = resetNodeParams(updateNodeParam(doc, "sep_blue", "inkIndex", 1), "sep_blue");
    expect(sep.nodes.find((n) => n.id === "sep_blue")?.params).toEqual({ inkIndex: 1 });
    const misreg = resetNodeParams(doc, "misreg_blue");
    expect(misreg.nodes.find((n) => n.id === "misreg_blue")?.params).toEqual({ offsetPx: [0, 0] });
    expect(resetNodeParams(doc, "ghost")).toBe(doc);
  });

  it("falls back to catalog defaults when a required param is missing", () => {
    const doc = { ...zine(), nodes: [...zine().nodes, { id: "v", type: "ScalarValue", params: {} }] };
    const reset = resetNodeParams(doc, "v");
    expect(reset.nodes.find((n) => n.id === "v")?.params).toEqual({ value: 0.5 });
  });
});

describe("bypass", () => {
  it("finds pass-through pairs", () => {
    const g = dotGain();
    expect(canBypassNode(g, "screen_red")).toEqual({ fromPort: "in", toPort: "out" });
    expect(canBypassNode(g, "misreg_blue")).toEqual({ fromPort: "in", toPort: "out" });
    expect(canBypassNode(g, "gain_red")).toEqual({ fromPort: "in", toPort: "out" });
    expect(canBypassNode(g, "red_layer")).toEqual({ fromPort: "base", toPort: "out" });
    for (const id of ["paper", "src", "pal", "sep_red", "out", "ghost"]) expect(canBypassNode(g, id), id).toBeNull();
  });

  it("returns the editor doc untouched when nothing is bypassable", () => {
    const doc = zine();
    expect(applyBypassedNodes(doc, [])).toBe(doc);
    expect(applyBypassedNodes(doc, ["pal", "out", "ghost"])).toBe(doc);
  });

  it("splices a single bypassed node and compiles", () => {
    const doc = dotGain();
    const before = JSON.stringify(doc);
    const compiled = applyBypassedNodes(doc, new Set(["gain_red"]));
    expect(JSON.stringify(doc)).toBe(before);
    expect(nodeIds(compiled)).not.toContain("gain_red");
    expect(compiled.edges).toContainEqual({ from: "screen_red.out", to: "red_layer.coverage" });
    expect(compiled.edges.some((e) => e.from.startsWith("gain_red.") || e.to.startsWith("gain_red."))).toBe(false);
    const plan = compileOk(compiled);
    expect(plan.passes.map((p) => p.node)).not.toContain("gain_red");
  });

  it("splices a chain of bypassed nodes", () => {
    const doc = dotGain();
    // screen_blue → gain_blue → misreg_blue → blue_layer.coverage
    const compiled = applyBypassedNodes(doc, ["gain_blue", "misreg_blue", "screen_blue"]);
    expect(compiled.edges).toContainEqual({ from: "sep_blue.out", to: "blue_layer.coverage" });
    const plan = compileOk(compiled);
    const passNodes = plan.passes.map((p) => p.node);
    for (const id of ["gain_blue", "misreg_blue", "screen_blue"]) expect(passNodes).not.toContain(id);
    expect(passNodes).toContain("sep_blue");
  });

  it("bypasses an ink layer by passing its base through", () => {
    const compiled = applyBypassedNodes(zine(), ["red_layer", "blue_layer"]);
    expect(compiled.edges).toContainEqual({ from: "paper.out", to: "out.in" });
    const plan = compileOk(compiled);
    expect(plan.passes.map((p) => p.node)).toEqual(["paper", "out"]);
  });

  it("leaves consumers unconnected when the bypassed node has no driver", () => {
    const doc = disconnectEdge(zine(), "misreg_blue.in");
    const compiled = applyBypassedNodes(doc, ["misreg_blue"]);
    expect(compiled.edges.some((e) => e.to === "blue_layer.coverage")).toBe(false);
    expect(compileGraph(compiled).ok).toBe(false);
  });

  it("bypassed nodes compile on every preset", () => {
    for (const preset of PRESETS) {
      const bypassable = preset.document.nodes.map((n) => n.id).filter((id) => canBypassNode(preset.document, id) !== null);
      compileOk(applyBypassedNodes(preset.document, bypassable));
    }
  });
});

describe("computeCablePath", () => {
  const PATH = /^M -?[\d.]+ -?[\d.]+ C -?[\d.]+ -?[\d.]+, -?[\d.]+ -?[\d.]+, -?[\d.]+ -?[\d.]+$/;

  it("returns a valid cubic SVG path anchored at both jacks", () => {
    const { d } = computeCablePath(10, 20, 310, 120);
    expect(d).toMatch(PATH);
    expect(d.startsWith("M 10 20 C")).toBe(true);
    expect(d.endsWith(", 310 120")).toBe(true);
  });

  it("sags under gravity, more for longer spans", () => {
    const short = computeCablePath(0, 100, 120, 100);
    const long = computeCablePath(0, 100, 600, 100);
    expect(short.midY).toBeGreaterThan(100);
    expect(long.midY).toBeGreaterThan(short.midY);
    expect(long.midX).toBeCloseTo(300, 5);
  });

  it("caps the sag", () => {
    const huge = computeCablePath(0, 0, 100_000, 0);
    expect(huge.midY).toBeLessThanOrEqual(72);
  });

  it("routes backward edges with outward handles and a deeper loop", () => {
    const back = computeCablePath(400, 100, 100, 100);
    expect(back.d).toMatch(PATH);
    const nums = back.d.match(/-?[\d.]+/g)?.map(Number) ?? [];
    const [, , c1x, , c2x] = nums;
    expect(c1x).toBeGreaterThan(400); // leaves the output jack to the right
    expect(c2x).toBeLessThan(100); // enters the input jack from the left
    const forward = computeCablePath(100, 100, 400, 100);
    expect(back.midY).toBeGreaterThan(forward.midY);
  });

  it("never emits NaN for degenerate input", () => {
    const p = computeCablePath(5, 5, 5, 5);
    expect(p.d).not.toContain("NaN");
    expect(Number.isFinite(p.midX) && Number.isFinite(p.midY)).toBe(true);
  });
});

describe("computeNodeSignalBars", () => {
  it("returns 16 bars in [0, 1] for every preset node and every catalog default", () => {
    const nodes = [
      ...PRESETS.flatMap((p) => p.document.nodes),
      ...NODE_CATALOG.map((e) => ({ type: e.type, params: e.defaultParams() })),
      { type: "Unknown", params: {} },
      { type: "AMHalftone", params: { lpi: "x", dpi: null } },
      { type: "ScalarValue", params: { value: 1e9 } },
      { type: "Vec2Value", params: { value: [-50, 3] } },
      { type: "RisoMisregister", params: { offsetPx: [99, -99] } },
    ];
    for (const node of nodes) {
      const bars = computeNodeSignalBars(node);
      expect(bars, node.type).toHaveLength(SIGNAL_BAR_COUNT);
      for (const b of bars) {
        expect(Number.isFinite(b), node.type).toBe(true);
        expect(b).toBeGreaterThanOrEqual(0);
        expect(b).toBeLessThanOrEqual(1);
      }
    }
  });

  it("is deterministic and responds to params", () => {
    const a = { type: "DotGain", params: { amount: 0.1, iterations: 2 } };
    expect(computeNodeSignalBars(a)).toEqual(computeNodeSignalBars({ ...a }));
    const more = computeNodeSignalBars({ type: "DotGain", params: { amount: 0.6, iterations: 4 } });
    const less = computeNodeSignalBars(a);
    expect(more[8] as number).toBeGreaterThan(less[8] as number);
    // Halftone and ink curves are monotonic transfer functions.
    for (const type of ["AMHalftone", "InkLayer", "DotGain", "MaskToGray"]) {
      const bars = computeNodeSignalBars({ type, params: getCatalogEntry(type)?.defaultParams() ?? {} });
      for (let i = 1; i < bars.length; i++) expect(bars[i] as number, type).toBeGreaterThanOrEqual(bars[i - 1] as number);
    }
    // Misregister impulse moves with the offset.
    const peak = (bars: readonly number[]): number => bars.indexOf(Math.max(...bars));
    const left = computeNodeSignalBars({ type: "RisoMisregister", params: { offsetPx: [-5, 0] } });
    const right = computeNodeSignalBars({ type: "RisoMisregister", params: { offsetPx: [5, 0] } });
    expect(peak(left)).toBeLessThan(peak(right));
  });
});
