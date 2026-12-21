import { compileGraph, type Diagnostic, type GraphDocument } from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import { NODE_ESTIMATED_HEIGHT, NODE_WIDTH, autoLayoutGraph } from "../src/lib/graph-layout";
import { NODE_CATALOG, applyBypassedNodes, disconnectEdge } from "../src/lib/graph-ops";
import {
  CATALOG_GROUPS,
  IDENTITY_VIEW,
  NODE_SNAP,
  PATCHBAY_MAX_ZOOM as MAX_VIEWPORT_ZOOM,
  PATCHBAY_MIN_ZOOM as MIN_VIEWPORT_ZOOM,
  clampZoom,
  compatibleInputs,
  cycleEdgeKeys,
  diagnosticsByNode,
  dirtyEdgeKeys,
  drivenInputs,
  edgeKey,
  fitViewToBoxes,
  groupCatalog,
  nodeBoxes,
  paletteInkCount,
  placementAtViewportCenter,
  screenToWorld,
  zoomAround,
} from "../src/lib/patchbay";
import { getPreset } from "../src/lib/presets";

const zine = (): GraphDocument => getPreset("riso_zine").document;

function diag(partial: Partial<Diagnostic> & Pick<Diagnostic, "code">): Diagnostic {
  return { severity: partial.code.startsWith("W_") ? "warning" : "error", message: "", nodes: [], ports: [], ...partial };
}

describe("view transform", () => {
  it("clamps zoom to the viewport limits and maps non-finite input to 1", () => {
    expect(clampZoom(10)).toBe(MAX_VIEWPORT_ZOOM);
    expect(clampZoom(0.01)).toBe(MIN_VIEWPORT_ZOOM);
    expect(clampZoom(Number.NaN)).toBe(1);
    expect(clampZoom(0.8)).toBe(0.8);
  });

  it("converts screen to world as (screen - pan) / zoom", () => {
    expect(screenToWorld({ panX: 100, panY: 50, zoom: 0.5 }, 200, 150)).toEqual({ x: 200, y: 200 });
  });

  it("zooms around the cursor, keeping the world point under it fixed", () => {
    const view = { panX: 40, panY: -20, zoom: 0.8 };
    const before = screenToWorld(view, 300, 220);
    const next = zoomAround(view, 1.2, 300, 220);
    expect(next.zoom).toBe(1.2);
    const after = screenToWorld(next, 300, 220);
    expect(after.x).toBeCloseTo(before.x, 9);
    expect(after.y).toBeCloseTo(before.y, 9);
  });

  it("returns the same view object when the clamped zoom does not change", () => {
    const view = { panX: 0, panY: 0, zoom: MAX_VIEWPORT_ZOOM };
    expect(zoomAround(view, 99, 10, 10)).toBe(view);
  });
});

describe("fitViewToBoxes", () => {
  it("returns the identity view for an empty board or a zero-size viewport", () => {
    expect(fitViewToBoxes([], 800, 600)).toBe(IDENTITY_VIEW);
    expect(fitViewToBoxes([{ x: 0, y: 0, width: 10, height: 10 }], 0, 600)).toBe(IDENTITY_VIEW);
  });

  it("frames every measured card inside the padded viewport, centered", () => {
    const layout = autoLayoutGraph(zine());
    const heights = Object.fromEntries(Object.keys(layout).map((id, i) => [id, 150 + (i % 3) * 40]));
    const boxes = nodeBoxes(layout, heights);
    const w = 1400;
    const h = 420;
    const pad = 36;
    const v = fitViewToBoxes(boxes, w, h, pad);
    expect(v.zoom).toBeGreaterThanOrEqual(MIN_VIEWPORT_ZOOM);
    expect(v.zoom).toBeLessThanOrEqual(MAX_VIEWPORT_ZOOM);
    const sx = (x: number): number => x * v.zoom + v.panX;
    const sy = (y: number): number => y * v.zoom + v.panY;
    const left = Math.min(...boxes.map((b) => sx(b.x)));
    const right = Math.max(...boxes.map((b) => sx(b.x + b.width)));
    const top = Math.min(...boxes.map((b) => sy(b.y)));
    const bottom = Math.max(...boxes.map((b) => sy(b.y + b.height)));
    expect((left + right) / 2).toBeCloseTo(w / 2, 6);
    expect((top + bottom) / 2).toBeCloseTo(h / 2, 6);
    if (v.zoom > MIN_VIEWPORT_ZOOM) {
      expect(left).toBeGreaterThanOrEqual(pad - 1e-6);
      expect(top).toBeGreaterThanOrEqual(pad - 1e-6);
      expect(right).toBeLessThanOrEqual(w - pad + 1e-6);
      expect(bottom).toBeLessThanOrEqual(h - pad + 1e-6);
    }
  });

  it("uses measured heights in node boxes, falling back to the estimate", () => {
    const boxes = nodeBoxes({ a: { x: 0, y: 0 }, b: { x: 10, y: 20 } }, { a: 240 });
    expect(boxes).toEqual([
      { x: 0, y: 0, width: NODE_WIDTH, height: 240 },
      { x: 10, y: 20, width: NODE_WIDTH, height: NODE_ESTIMATED_HEIGHT },
    ]);
  });
});

describe("placementAtViewportCenter", () => {
  it("centers the card in the visible viewport, snapped to the node grid", () => {
    const p = placementAtViewportCenter({ panX: 0, panY: 0, zoom: 1 }, 1000, 600, {});
    expect(p.x % NODE_SNAP).toBe(0);
    expect(p.y % NODE_SNAP).toBe(0);
    expect(Math.abs(p.x + NODE_WIDTH / 2 - 500)).toBeLessThanOrEqual(NODE_SNAP / 2);
    expect(Math.abs(p.y + NODE_ESTIMATED_HEIGHT / 2 - 300)).toBeLessThanOrEqual(NODE_SNAP / 2);
  });

  it("fans repeated adds out diagonally instead of stacking them", () => {
    const view = { panX: -120, panY: 30, zoom: 0.6 };
    const first = placementAtViewportCenter(view, 900, 500, {});
    const second = placementAtViewportCenter(view, 900, 500, { a: first });
    const third = placementAtViewportCenter(view, 900, 500, { a: first, b: second });
    expect(second).not.toEqual(first);
    expect(third).not.toEqual(second);
    expect(second.x - first.x).toBe(second.y - first.y);
  });
});

describe("catalog groups", () => {
  it("puts every catalog entry in exactly one group", () => {
    const groups = groupCatalog();
    const types = groups.flatMap((g) => g.entries.map((e) => e.type));
    expect(types.sort()).toEqual(NODE_CATALOG.map((e) => e.type).sort());
    expect(groups.map((g) => g.group.id)).toEqual(CATALOG_GROUPS.map((g) => g.id));
  });

  it("files halftone, misregister and dot gain under PRINT FX", () => {
    const printFx = groupCatalog().find((g) => g.group.id === "printfx");
    expect(printFx?.entries.map((e) => e.type)).toEqual(expect.arrayContaining(["AMHalftone", "RisoMisregister", "DotGain", "SpotSeparation"]));
  });
});

describe("edge and node facts", () => {
  it("groups diagnostics by every node they reference", () => {
    const a = diag({ code: "E_PARAM", nodes: ["x"] });
    const b = diag({ code: "E_CYCLE", nodes: ["x", "y", "x"] });
    const map = diagnosticsByNode([a, b]);
    expect(map.get("x")).toEqual([a, b]);
    expect(map.get("y")).toEqual([b]);
    expect(map.has("z")).toBe(false);
  });

  it("reads cycle edges from E_CYCLE port pairs", () => {
    const keys = cycleEdgeKeys([
      diag({ code: "E_CYCLE", ports: ["a.out", "b.in", "b.out", "a.in"] }),
      diag({ code: "E_PARAM", ports: ["c.out", "d.in"] }),
    ]);
    expect([...keys].sort()).toEqual([edgeKey({ from: "a.out", to: "b.in" }), edgeKey({ from: "b.out", to: "a.in" })].sort());
  });

  it("marks the edges the compiler reports on a real cycle", () => {
    const doc: GraphDocument = {
      ...zine(),
      nodes: [
        ...zine().nodes,
        { id: "g1", type: "DotGain", params: { amount: 0.1, iterations: 1 } },
        { id: "g2", type: "DotGain", params: { amount: 0.1, iterations: 1 } },
      ],
      edges: [...zine().edges, { from: "g1.out", to: "g2.in" }, { from: "g2.out", to: "g1.in" }],
    };
    const result = compileGraph(doc);
    expect(result.ok).toBe(false);
    const keys = cycleEdgeKeys(result.diagnostics);
    expect(keys.has("g1.out->g2.in")).toBe(true);
    expect(keys.has("g2.out->g1.in")).toBe(true);
    expect(keys.has("src.out->sep_red.image")).toBe(false);
  });

  it("finds the cables feeding dirty nodes", () => {
    const keys = dirtyEdgeKeys(zine(), new Set(["blue_layer"]));
    expect([...keys].sort()).toEqual(["misreg_blue.out->blue_layer.coverage", "pal.out->blue_layer.palette", "red_layer.out->blue_layer.base"].sort());
    expect(dirtyEdgeKeys(zine(), new Set()).size).toBe(0);
  });

  it("lists exactly the legal targets for a cable", () => {
    const doc = zine();
    const ok = compatibleInputs(doc, "screen_red.out");
    // mask → mask inputs only, never upstream of screen_red (that would loop).
    expect(ok.has("misreg_blue.in")).toBe(true);
    expect(ok.has("blue_layer.coverage")).toBe(true);
    expect(ok.has("red_layer.base")).toBe(false); // rgba input
    expect(ok.has("screen_red.in")).toBe(false); // self
    expect(ok.has("out.in")).toBe(false);
    for (const to of ok) expect(to.endsWith(".in") || to.endsWith(".coverage")).toBe(true);
  });

  it("reports driven inputs and palette ink counts", () => {
    const doc = zine();
    expect(drivenInputs(doc).has("screen_red.in")).toBe(true);
    expect(drivenInputs(disconnectEdge(doc, "screen_red.in")).has("screen_red.in")).toBe(false);
    expect(paletteInkCount(doc, "sep_red")).toBe(2);
    expect(paletteInkCount(getPreset("mono_halftone").document, "black_layer")).toBe(1);
    expect(paletteInkCount(disconnectEdge(doc, "sep_red.palette"), "sep_red")).toBeNull();
    expect(paletteInkCount(doc, "screen_red")).toBeNull();
  });

  it("drops exactly one pass when a node is bypassed and restores it when un-bypassed", () => {
    const doc = zine();
    const full = compileGraph(doc);
    const spliced = compileGraph(applyBypassedNodes(doc, ["misreg_blue"]));
    expect(full.ok && spliced.ok).toBe(true);
    if (!full.ok || !spliced.ok) return;
    expect(spliced.plan.passes.length).toBe(full.plan.passes.length - 1);
    expect(spliced.plan.passes.some((p) => p.node === "misreg_blue")).toBe(false);
    const restored = compileGraph(applyBypassedNodes(doc, []));
    expect(restored.ok && restored.plan.passes.length).toBe(full.plan.passes.length);
  });
});
