import { parseEndpoint, type GraphDocument } from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import {
  COL_GAP,
  MAX_VIEWPORT_ZOOM,
  MIN_VIEWPORT_ZOOM,
  NODE_ESTIMATED_HEIGHT,
  NODE_WIDTH,
  ROW_GAP,
  autoLayoutGraph,
  fitGraphViewport,
  snapToGrid,
  type LayoutMap,
} from "../src/lib/graph-layout";
import { PRESETS } from "../src/lib/presets";

function overlaps(layout: LayoutMap, w = NODE_WIDTH, h = NODE_ESTIMATED_HEIGHT): string[] {
  const entries = Object.entries(layout);
  const hits: string[] = [];
  for (let i = 0; i < entries.length; i++) {
    for (let j = i + 1; j < entries.length; j++) {
      const [a, pa] = entries[i] as [string, { x: number; y: number }];
      const [b, pb] = entries[j] as [string, { x: number; y: number }];
      if (pa.x < pb.x + w && pb.x < pa.x + w && pa.y < pb.y + h && pb.y < pa.y + h) hits.push(`${a}/${b}`);
    }
  }
  return hits;
}

/** Deterministic Fisher–Yates with a seeded LCG. */
function shuffle<T>(items: readonly T[], seed: number): T[] {
  const out = [...items];
  let s = seed >>> 0;
  for (let i = out.length - 1; i > 0; i--) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const j = s % (i + 1);
    [out[i], out[j]] = [out[j] as T, out[i] as T];
  }
  return out;
}

function doc(nodes: readonly string[], edges: ReadonlyArray<readonly [string, string]>): GraphDocument {
  return {
    format: "inkgraph",
    version: 1,
    canvas: { width: 64, height: 64 },
    nodes: nodes.map((id) => ({ id, type: "AMHalftone", params: {} })),
    edges: edges.map(([from, to]) => ({ from, to })),
  };
}

describe("autoLayoutGraph on presets", () => {
  for (const preset of PRESETS) {
    describe(preset.id, () => {
      const layout = autoLayoutGraph(preset.document);

      it("places every node", () => {
        expect(Object.keys(layout).sort()).toEqual(preset.document.nodes.map((n) => n.id).sort());
      });

      it("orders every edge strictly left to right", () => {
        for (const edge of preset.document.edges) {
          const a = parseEndpoint(edge.from)?.node ?? "";
          const b = parseEndpoint(edge.to)?.node ?? "";
          expect(layout[a]?.x, `${edge.from} -> ${edge.to}`).toBeLessThan(layout[b]?.x ?? Number.NEGATIVE_INFINITY);
        }
      });

      it("has zero bounding-box overlaps", () => {
        expect(overlaps(layout)).toEqual([]);
      });

      it("puts OUTPUT in the rightmost column", () => {
        const xs = Object.values(layout).map((p) => p.x);
        expect(layout["out"]?.x).toBe(Math.max(...xs));
      });

      it("uses the column grid", () => {
        for (const p of Object.values(layout)) {
          expect(p.x % (NODE_WIDTH + COL_GAP)).toBe(0);
          expect(Number.isInteger(p.y)).toBe(true);
        }
      });

      it("is deterministic regardless of node/edge order", () => {
        for (let seed = 1; seed <= 6; seed++) {
          const shuffled: GraphDocument = {
            ...preset.document,
            nodes: shuffle(preset.document.nodes, seed),
            edges: shuffle(preset.document.edges, seed * 7919),
          };
          expect(autoLayoutGraph(shuffled)).toEqual(layout);
        }
      });
    });
  }
});

describe("autoLayoutGraph edge cases", () => {
  it("returns an empty map for an empty graph", () => {
    expect(autoLayoutGraph(doc([], []))).toEqual({});
  });

  it("terminates on cycles and still lays out every node without overlaps", () => {
    const cyclic = doc(
      ["a", "b", "c", "d"],
      [
        ["a.out", "b.in"],
        ["b.out", "c.in"],
        ["c.out", "a.in"],
        ["c.out", "d.in"],
      ],
    );
    const layout = autoLayoutGraph(cyclic);
    expect(Object.keys(layout).sort()).toEqual(["a", "b", "c", "d"]);
    expect(overlaps(layout)).toEqual([]);
    // Non-back edges still flow left to right.
    expect(layout["a"]?.x).toBeLessThan(layout["b"]?.x ?? 0);
    expect(layout["b"]?.x).toBeLessThan(layout["c"]?.x ?? 0);
    expect(layout["c"]?.x).toBeLessThan(layout["d"]?.x ?? 0);
    const reversed = { ...cyclic, nodes: [...cyclic.nodes].reverse(), edges: [...cyclic.edges].reverse() };
    expect(autoLayoutGraph(reversed)).toEqual(layout);
  });

  it("handles self-loops, duplicate edges, dangling and malformed edges", () => {
    const messy = doc(
      ["a", "b"],
      [
        ["a.out", "a.in"],
        ["a.out", "b.in"],
        ["a.out", "b.in"],
        ["a.out", "ghost.in"],
        ["nonsense", "b.in"],
      ],
    );
    const layout = autoLayoutGraph(messy);
    expect(layout["a"]?.x).toBe(0);
    expect(layout["b"]?.x).toBe(NODE_WIDTH + COL_GAP);
  });

  it("stacks disconnected nodes in column 0 without overlap", () => {
    const loose = doc(["z", "m", "a", "q"], []);
    const layout = autoLayoutGraph(loose);
    expect(Object.values(layout).every((p) => p.x === 0)).toBe(true);
    expect(overlaps(layout)).toEqual([]);
    expect(layout["a"]?.y).toBe(0);
    expect(layout["m"]?.y).toBe(NODE_ESTIMATED_HEIGHT + ROW_GAP);
  });

  it("centers shorter columns vertically", () => {
    const fan = doc(
      ["a", "b", "c", "sink"],
      [
        ["a.out", "sink.a"],
        ["b.out", "sink.b"],
        ["c.out", "sink.c"],
      ],
    );
    const layout = autoLayoutGraph(fan);
    const column0 = 3 * NODE_ESTIMATED_HEIGHT + 2 * ROW_GAP;
    expect(layout["sink"]?.y).toBe(Math.round((column0 - NODE_ESTIMATED_HEIGHT) / 2));
  });

  it("honours custom sizes and measured heights", () => {
    const chain = doc(["a", "b", "c"], [["a.out", "c.in"], ["b.out", "c.in2"]]);
    const layout = autoLayoutGraph(chain, { nodeWidth: 100, colGap: 20, rowGap: 10, originX: 5, originY: 7, heights: { a: 300 } });
    expect(layout["c"]?.x).toBe(125);
    expect(layout["a"]?.x).toBe(5);
    expect(layout["b"]?.y).toBe(7 + 300 + 10);
  });
});

describe("fitGraphViewport", () => {
  it("returns identity for an empty layout", () => {
    expect(fitGraphViewport({}, 800, 600)).toEqual({ panX: 0, panY: 0, zoom: 1 });
  });

  it("centers the graph in the viewport", () => {
    const layout = autoLayoutGraph(PRESETS[0]?.document ?? doc([], []));
    const fit = fitGraphViewport(layout, 1600, 900, 40);
    const xs = Object.values(layout).map((p) => p.x);
    const ys = Object.values(layout).map((p) => p.y);
    const cx = (Math.min(...xs) + Math.max(...xs) + NODE_WIDTH) / 2;
    const cy = (Math.min(...ys) + Math.max(...ys) + NODE_ESTIMATED_HEIGHT) / 2;
    expect(cx * fit.zoom + fit.panX).toBeCloseTo(800, 6);
    expect(cy * fit.zoom + fit.panY).toBeCloseTo(450, 6);
    expect(fit.zoom).toBeGreaterThanOrEqual(MIN_VIEWPORT_ZOOM);
    expect(fit.zoom).toBeLessThanOrEqual(MAX_VIEWPORT_ZOOM);
  });

  it("clamps zoom to [0.45, 1.35]", () => {
    const single = { a: { x: 0, y: 0 } };
    expect(fitGraphViewport(single, 10_000, 10_000).zoom).toBe(1.35);
    const wide = autoLayoutGraph(PRESETS[1]?.document ?? doc([], []));
    expect(fitGraphViewport(wide, 120, 80).zoom).toBe(0.45);
    expect(fitGraphViewport(single, 0, 0).zoom).toBe(0.45);
    expect(fitGraphViewport(single, Number.NaN, Number.POSITIVE_INFINITY).zoom).toBe(0.45);
    expect(MIN_VIEWPORT_ZOOM).toBe(0.45);
    expect(MAX_VIEWPORT_ZOOM).toBe(1.35);
  });

  it("fits a mid-size graph exactly when unclamped", () => {
    const pair = { a: { x: 0, y: 0 }, b: { x: 1000, y: 0 } };
    const fit = fitGraphViewport(pair, 1000, 1000, 0);
    expect(fit.zoom).toBeCloseTo(1000 / (1000 + NODE_WIDTH), 9);
  });
});

describe("snapToGrid", () => {
  it("rounds to the nearest multiple", () => {
    expect(snapToGrid(0)).toBe(0);
    expect(snapToGrid(5)).toBe(0);
    expect(snapToGrid(6)).toBe(12);
    expect(snapToGrid(17)).toBe(12);
    expect(snapToGrid(-7)).toBe(-12);
    expect(Object.is(snapToGrid(-1), 0)).toBe(true);
    expect(snapToGrid(37, 24)).toBe(48);
    expect(snapToGrid(13.3, 0)).toBe(13.3);
  });
});
