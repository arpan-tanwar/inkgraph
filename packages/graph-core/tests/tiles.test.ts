import { describe, expect, it } from "vitest";
import { z } from "zod";
import {
  BUILTIN_NODES,
  DEFAULT_TILE_SIZE,
  EMPTY_RECT,
  ExecutionPlanSchema,
  canvasRect,
  clampRect,
  compileGraph,
  computeRequiredMargins,
  createRegistry,
  defineNode,
  dilateRect,
  propagateDirtyRegions,
  tileGrid,
  tileGridSize,
  tileRequest,
  tilesIntersecting,
  unionRect,
  type Rect,
  type RequiredMargin,
  type TilePass,
  type TileRequest,
} from "../src/index.js";
import { Mix, expectOk, graph, passOf, twoColorRiso } from "./helpers.js";

/** Build a lightweight pass list: `[node, radius, inputs]`, already in topological order. */
function passes(spec: readonly (readonly [string, number | null, Record<string, string>?])[]): TilePass[] {
  return spec.map(([node, radius, inputs]) => ({ node, radius, inputs: inputs ?? {} }));
}

function marginsObject(map: ReadonlyMap<string, RequiredMargin>): Record<string, number | null> {
  return Object.fromEntries([...map].map(([node, m]) => [node, m.margin]));
}

function rect(x: number, y: number, width: number, height: number): Rect {
  return { x, y, width, height };
}

/** A test kernel that reads a global histogram: unbounded radius. */
const AutoLevels = defineNode({
  type: "AutoLevels",
  kernel: "test_auto_levels@1",
  inputs: { in: { type: "mask", required: true } },
  outputs: { out: { type: "mask" } },
  params: z.strictObject({}),
  radius: () => Infinity,
});

const REGISTRY = createRegistry([...BUILTIN_NODES, Mix, AutoLevels]);

// ---------------------------------------------------------------------------
// Required margins (backward pass)
// ---------------------------------------------------------------------------

describe("computeRequiredMargins", () => {
  describe("worked example: two-color Riso (architecture.md section 4.2)", () => {
    const plan = expectOk(compileGraph(twoColorRiso()));
    const margins = computeRequiredMargins(plan.passes);

    it("gives the blue path upstream of misreg_blue (r = 2) a 2 px margin and everything else 0", () => {
      expect(marginsObject(margins)).toEqual({
        paper: 0,
        src: 2,
        sep_blue: 2,
        screen_blue: 2,
        misreg_blue: 0,
        sep_red: 0,
        screen_red: 0,
        red_layer: 0,
        blue_layer: 0,
        out: 0,
      });
      expect([...margins.values()].every((m) => !m.fullFrame)).toBe(true);
    });

    it("reports in plan order", () => {
      expect([...margins.keys()]).toEqual(plan.passes.map((p) => p.node));
    });

    it("is written into the compiled plan", () => {
      for (const pass of plan.passes) {
        expect(pass.margin, pass.node).toBe(margins.get(pass.node)?.margin);
        expect(pass.fullFrame, pass.node).toBe(false);
      }
      // 256 + 2 * 2 = 260 px render tiles on the blue path (section 4.2).
      const screenBlue = passOf(plan, "screen_blue");
      const tile = tileRequest({ tileX: 1, tileY: 1 }, plan.canvas, DEFAULT_TILE_SIZE, screenBlue.margin ?? 0);
      expect(tile.render).toEqual(rect(254, 254, 260, 260));
    });
  });

  it("takes the max over converging branches of a diamond", () => {
    //        +-> b (r 3) -+
    //  a ----+            +--> d (r 1) --> out
    //        +-> c (r 5) -+
    const m = computeRequiredMargins(
      passes([
        ["a", 0],
        ["b", 3, { in: "a" }],
        ["c", 5, { in: "a" }],
        ["d", 1, { x: "b", y: "c" }],
        ["out", 0, { in: "d" }],
      ]),
    );
    expect(marginsObject(m)).toEqual({ a: 6, b: 1, c: 1, d: 0, out: 0 });
  });

  it("takes the max across a compiled diamond with different DotGain radii", () => {
    const doc = graph(
      [
        { id: "img", type: "ImageSource", params: { uri: "a.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#000000"] } },
        { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "dg_small", type: "DotGain", params: { iterations: 3 } },
        { id: "dg_big", type: "DotGain", params: { iterations: 5 } },
        { id: "mix", type: "Mix" },
        { id: "spread", type: "DotGain", params: { iterations: 1 } },
        { id: "gray", type: "MaskToGray" },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img.out", "sep.image"],
        ["pal.out", "sep.palette"],
        ["sep.out", "dg_small.in"],
        ["sep.out", "dg_big.in"],
        ["dg_small.out", "mix.a"],
        ["dg_big.out", "mix.b"],
        ["mix.out", "spread.in"],
        ["spread.out", "gray.in"],
        ["gray.out", "out.in"],
      ],
    );
    const plan = expectOk(compileGraph(doc, REGISTRY));
    const got = Object.fromEntries(plan.passes.map((p) => [p.node, p.margin]));
    expect(got).toEqual({ img: 6, sep: 6, dg_big: 1, dg_small: 1, mix: 1, spread: 0, gray: 0, out: 0 });
  });

  it("counts a pass that reads the same producer on two ports once per path", () => {
    const m = computeRequiredMargins(
      passes([
        ["a", 0],
        ["b", 2, { x: "a", y: "a" }],
        ["out", 0, { in: "b" }],
      ]),
    );
    expect(marginsObject(m)).toEqual({ a: 2, b: 0, out: 0 });
  });

  it("treats every pass nobody reads as a sink with margin 0", () => {
    const m = computeRequiredMargins(passes([["a", 4], ["b", 1, { in: "a" }], ["c", 0]]));
    expect(marginsObject(m)).toEqual({ a: 1, b: 0, c: 0 });
  });

  describe("unbounded radius (radius: null) is a full-frame barrier", () => {
    //  src --> pre (r 1) --> lv (r null) --> post (r 2) --> join (r 0) --> out
    //   |                                                    ^
    //   +----------------------------------------------------+
    //  other (r 3) --> post2 (r 0) -------------------------> join
    const m = computeRequiredMargins(
      passes([
        ["other", 3],
        ["post2", 0, { in: "other" }],
        ["src", 0],
        ["pre", 1, { in: "src" }],
        ["lv", null, { in: "pre" }],
        ["post", 2, { in: "lv" }],
        ["join", 0, { a: "post", b: "src", c: "post2" }],
        ["out", 0, { in: "join" }],
      ]),
    );

    it("evaluates the unbounded node full-frame", () => {
      expect(m.get("lv")).toEqual({ margin: null, fullFrame: true });
    });

    it("makes everything upstream of it full-frame, even when it also feeds a tiled branch", () => {
      expect(m.get("pre")).toEqual({ margin: null, fullFrame: true });
      expect(m.get("src")).toEqual({ margin: null, fullFrame: true });
    });

    it("lets downstream consumers keep tiling: its output is their tile source", () => {
      expect(m.get("post")).toEqual({ margin: 0, fullFrame: false });
      expect(m.get("join")).toEqual({ margin: 0, fullFrame: false });
      expect(m.get("out")).toEqual({ margin: 0, fullFrame: false });
    });

    it("leaves unrelated branches alone", () => {
      expect(m.get("other")).toEqual({ margin: 0, fullFrame: false });
      expect(m.get("post2")).toEqual({ margin: 0, fullFrame: false });
    });

    it("flows through the compiler into a schema-valid plan", () => {
      const doc = graph(
        [
          { id: "img", type: "ImageSource", params: { uri: "a.png" } },
          { id: "pal", type: "SpotPalette", params: { inks: ["#000000"] } },
          { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
          { id: "levels", type: "AutoLevels" },
          { id: "spread", type: "DotGain", params: { iterations: 4 } },
          { id: "gray", type: "MaskToGray" },
          { id: "out", type: "OUTPUT" },
        ],
        [
          ["img.out", "sep.image"],
          ["pal.out", "sep.palette"],
          ["sep.out", "levels.in"],
          ["levels.out", "spread.in"],
          ["spread.out", "gray.in"],
          ["gray.out", "out.in"],
        ],
      );
      const plan = expectOk(compileGraph(doc, REGISTRY));
      expect(ExecutionPlanSchema.parse(plan)).toEqual(plan);
      const got = Object.fromEntries(plan.passes.map((p) => [p.node, [p.radius, p.margin, p.fullFrame]]));
      expect(got).toEqual({
        img: [0, null, true],
        sep: [0, null, true],
        levels: [null, null, true],
        spread: [4, 0, false],
        gray: [0, 0, false],
        out: [0, 0, false],
      });
    });
  });

  it("rejects passes that are not in topological order", () => {
    expect(() => computeRequiredMargins(passes([["b", 0, { in: "a" }], ["a", 0]]))).toThrow(/not an earlier pass/);
    expect(() => computeRequiredMargins(passes([["a", 0], ["a", 0]]))).toThrow(/more than once/);
    expect(() => computeRequiredMargins(passes([["a", -1]]))).toThrow(RangeError);
  });
});

// ---------------------------------------------------------------------------
// Rectangle algebra
// ---------------------------------------------------------------------------

describe("dilateRect", () => {
  const canvas = { width: 100, height: 80 };

  it("grows a rectangle by the radius on all four sides (Minkowski sum with a square)", () => {
    expect(dilateRect(rect(10, 20, 5, 6), 3, canvas)).toEqual(rect(7, 17, 11, 12));
  });

  it("is the identity for radius 0", () => {
    expect(dilateRect(rect(10, 20, 5, 6), 0, canvas)).toEqual(rect(10, 20, 5, 6));
  });

  it("clamps to the canvas on every edge", () => {
    expect(dilateRect(rect(1, 2, 3, 3), 5, canvas)).toEqual(rect(0, 0, 9, 10));
    expect(dilateRect(rect(95, 75, 5, 5), 4, canvas)).toEqual(rect(91, 71, 9, 9));
    expect(dilateRect(rect(0, 0, 100, 80), 10, canvas)).toEqual(canvasRect(canvas));
  });

  it("returns the full canvas for an unbounded radius", () => {
    expect(dilateRect(rect(50, 50, 1, 1), null, canvas)).toEqual(rect(0, 0, 100, 80));
  });

  it("keeps the empty rectangle empty, even for an unbounded radius", () => {
    expect(dilateRect(EMPTY_RECT, 10, canvas)).toEqual(EMPTY_RECT);
    expect(dilateRect(rect(40, 40, 0, 5), null, canvas)).toEqual(EMPTY_RECT);
  });

  it("returns empty for a rectangle entirely off the canvas", () => {
    expect(dilateRect(rect(200, 200, 5, 5), 3, canvas)).toEqual(EMPTY_RECT);
    expect(dilateRect(rect(-20, 0, 5, 5), 3, canvas)).toEqual(EMPTY_RECT);
  });

  it("rejects non-integer or negative inputs", () => {
    expect(() => dilateRect(rect(0, 0, 1, 1), 1.5, canvas)).toThrow(RangeError);
    expect(() => dilateRect(rect(0, 0, 1, 1), -1, canvas)).toThrow(RangeError);
    expect(() => dilateRect(rect(0.5, 0, 1, 1), 1, canvas)).toThrow(RangeError);
    expect(() => dilateRect(rect(0, 0, -1, 1), 1, canvas)).toThrow(RangeError);
    expect(() => dilateRect(rect(0, 0, 1, 1), 1, { width: 0, height: 10 })).toThrow(RangeError);
  });
});

describe("unionRect / clampRect", () => {
  it("unions to the bounding box with the empty rectangle as identity", () => {
    expect(unionRect(rect(0, 0, 2, 2), rect(5, 6, 1, 1))).toEqual(rect(0, 0, 6, 7));
    expect(unionRect(EMPTY_RECT, rect(5, 6, 1, 1))).toEqual(rect(5, 6, 1, 1));
    expect(unionRect(rect(5, 6, 1, 1), EMPTY_RECT)).toEqual(rect(5, 6, 1, 1));
    expect(unionRect(EMPTY_RECT, EMPTY_RECT)).toEqual(EMPTY_RECT);
  });

  it("clamps to the canvas and normalizes empty results", () => {
    expect(clampRect(rect(-5, -5, 10, 10), { width: 8, height: 8 })).toEqual(rect(0, 0, 5, 5));
    expect(clampRect(rect(8, 0, 10, 10), { width: 8, height: 8 })).toEqual(EMPTY_RECT);
  });
});

// ---------------------------------------------------------------------------
// Dirty regions (forward pass)
// ---------------------------------------------------------------------------

describe("propagateDirtyRegions", () => {
  const canvas = { width: 100, height: 100 };
  const chain = passes([
    ["src", 0],
    ["a", 2, { in: "src" }],
    ["b", 3, { in: "a" }],
    ["out", 0, { in: "b" }],
  ]);

  it("dilates the edited region by each node's radius along the chain", () => {
    const dirty = propagateDirtyRegions(chain, new Map([["src", rect(10, 10, 5, 5)]]), canvas);
    expect(Object.fromEntries(dirty)).toEqual({
      src: rect(10, 10, 5, 5),
      a: rect(8, 8, 9, 9),
      b: rect(5, 5, 15, 15),
      out: rect(5, 5, 15, 15),
    });
  });

  it("clamps at the canvas edges", () => {
    const dirty = propagateDirtyRegions(chain, { src: rect(0, 98, 2, 2) }, canvas);
    expect(dirty.get("a")).toEqual(rect(0, 96, 4, 4));
    expect(dirty.get("out")).toEqual(rect(0, 93, 7, 7));
  });

  it("unions converging dirty regions, then dilates", () => {
    const diamond = passes([
      ["a", 0],
      ["b", 1, { in: "a" }],
      ["c", 0],
      ["d", 2, { x: "b", y: "c" }],
    ]);
    const dirty = propagateDirtyRegions(diamond, { a: rect(10, 10, 2, 2), c: rect(50, 60, 1, 1) }, canvas);
    expect(dirty.get("b")).toEqual(rect(9, 9, 4, 4));
    // union(b = [9,13)x[9,13), c = [50,51)x[60,61)) = [9,51)x[9,61), grown by 2.
    expect(dirty.get("d")).toEqual(rect(7, 7, 46, 56));
  });

  it("dilates a node's local edit with its own radius, together with incoming regions", () => {
    const dirty = propagateDirtyRegions(chain, { src: rect(10, 10, 1, 1), b: rect(80, 80, 1, 1) }, canvas);
    // R_in(b) = union(a = [8,13), local = [80,81)) = [8,81); grown by 3 = [5,84).
    expect(dirty.get("b")).toEqual(rect(5, 5, 79, 79));
  });

  it("leaves clean passes empty and ignores edits to nodes without a pass", () => {
    const dirty = propagateDirtyRegions(chain, { b: rect(50, 50, 1, 1), pal: rect(0, 0, 100, 100) }, canvas);
    expect(dirty.get("src")).toEqual(EMPTY_RECT);
    expect(dirty.get("a")).toEqual(EMPTY_RECT);
    expect(dirty.get("b")).toEqual(rect(47, 47, 7, 7));
    expect([...dirty.keys()]).toEqual(["src", "a", "b", "out"]);
    expect([...propagateDirtyRegions(chain, {}, canvas).values()].every((r) => r === EMPTY_RECT)).toBe(true);
  });

  it("makes everything downstream of a dirty unbounded node dirty everywhere", () => {
    const withLevels = passes([
      ["src", 0],
      ["side", 0],
      ["lv", null, { in: "src" }],
      ["post", 1, { in: "lv" }],
      ["sidepost", 0, { in: "side" }],
    ]);
    const dirty = propagateDirtyRegions(withLevels, { src: rect(1, 1, 1, 1) }, canvas);
    expect(dirty.get("lv")).toEqual(canvasRect(canvas));
    expect(dirty.get("post")).toEqual(canvasRect(canvas));
    expect(dirty.get("sidepost")).toEqual(EMPTY_RECT);
    // A clean unbounded node stays clean.
    expect(propagateDirtyRegions(withLevels, { side: rect(1, 1, 1, 1) }, canvas).get("lv")).toEqual(EMPTY_RECT);
  });

  it("propagates through the worked example: misregistration widens the blue path by 2 px", () => {
    const plan = expectOk(compileGraph(twoColorRiso()));
    const dirty = propagateDirtyRegions(plan.passes, { src: rect(100, 100, 10, 10) }, plan.canvas);
    expect(Object.fromEntries(dirty)).toEqual({
      paper: EMPTY_RECT,
      src: rect(100, 100, 10, 10),
      sep_blue: rect(100, 100, 10, 10),
      screen_blue: rect(100, 100, 10, 10),
      misreg_blue: rect(98, 98, 14, 14),
      sep_red: rect(100, 100, 10, 10),
      screen_red: rect(100, 100, 10, 10),
      red_layer: rect(100, 100, 10, 10),
      blue_layer: rect(98, 98, 14, 14),
      out: rect(98, 98, 14, 14),
    });
  });
});

// ---------------------------------------------------------------------------
// Tile grid
// ---------------------------------------------------------------------------

/** Count how many tile interiors cover each pixel. */
function coverage(tiles: readonly TileRequest[], canvas: { width: number; height: number }): Uint8Array {
  const counts = new Uint8Array(canvas.width * canvas.height);
  for (const { interior } of tiles) {
    for (let y = interior.y; y < interior.y + interior.height; y += 1) {
      for (let x = interior.x; x < interior.x + interior.width; x += 1) counts[y * canvas.width + x] = (counts[y * canvas.width + x] ?? 0) + 1;
    }
  }
  return counts;
}

describe("tileGrid", () => {
  it("defaults to 256 px tiles", () => {
    expect(DEFAULT_TILE_SIZE).toBe(256);
    expect(tileGrid({ width: 2048, height: 2048 })).toHaveLength(64);
  });

  it("enumerates tiles row-major (y, then x)", () => {
    const tiles = tileGrid({ width: 600, height: 300 }, 256);
    expect(tileGridSize({ width: 600, height: 300 }, 256)).toEqual({ columns: 3, rows: 2 });
    expect(tiles.map((t) => [t.tileX, t.tileY])).toEqual([
      [0, 0],
      [1, 0],
      [2, 0],
      [0, 1],
      [1, 1],
      [2, 1],
    ]);
  });

  it.each([
    [{ width: 600, height: 300 }, 256],
    [{ width: 512, height: 512 }, 256],
    [{ width: 1, height: 1 }, 256],
    [{ width: 257, height: 255 }, 64],
    [{ width: 97, height: 41 }, 7],
  ])("tiles %o with size %i: interiors cover every pixel exactly once", (canvas, tileSize) => {
    const tiles = tileGrid(canvas, tileSize, 3);
    expect(coverage(tiles, canvas).every((c) => c === 1)).toBe(true);
    const area = tiles.reduce((sum, t) => sum + t.interior.width * t.interior.height, 0);
    expect(area).toBe(canvas.width * canvas.height);
  });

  it("clips the last column and row and clamps render rectangles to the canvas", () => {
    const canvas = { width: 600, height: 300 };
    const tiles = tileGrid(canvas, 256, 2);
    const at = (x: number, y: number): TileRequest => tiles.find((t) => t.tileX === x && t.tileY === y) as TileRequest;
    expect(at(0, 0)).toEqual({ tileX: 0, tileY: 0, interior: rect(0, 0, 256, 256), render: rect(0, 0, 258, 258), margin: 2 });
    expect(at(1, 0).render).toEqual(rect(254, 0, 260, 258));
    expect(at(2, 1)).toEqual({ tileX: 2, tileY: 1, interior: rect(512, 256, 88, 44), render: rect(510, 254, 90, 46), margin: 2 });
    for (const t of tiles) {
      expect(t.render.x).toBeGreaterThanOrEqual(0);
      expect(t.render.y).toBeGreaterThanOrEqual(0);
      expect(t.render.x + t.render.width).toBeLessThanOrEqual(canvas.width);
      expect(t.render.y + t.render.height).toBeLessThanOrEqual(canvas.height);
      // The render rectangle always contains the interior.
      expect(unionRect(t.render, t.interior)).toEqual(t.render);
    }
  });

  it("uses render === interior with no margin", () => {
    for (const t of tileGrid({ width: 300, height: 300 }, 128)) expect(t.render).toEqual(t.interior);
  });

  it("rejects invalid sizes and coordinates", () => {
    expect(() => tileGrid({ width: 10, height: 10 }, 0)).toThrow(RangeError);
    expect(() => tileGrid({ width: 10, height: 10 }, 2.5)).toThrow(RangeError);
    expect(() => tileGrid({ width: 10, height: 10 }, 4, -1)).toThrow(RangeError);
    expect(() => tileRequest({ tileX: 3, tileY: 0 }, { width: 10, height: 10 }, 4)).toThrow(/outside/);
  });
});

describe("tilesIntersecting", () => {
  const canvas = { width: 600, height: 300 };
  const coords = (tiles: readonly TileRequest[]): [number, number][] => tiles.map((t) => [t.tileX, t.tileY]);

  it("returns the tiles whose interior meets the rectangle, row-major", () => {
    expect(coords(tilesIntersecting(rect(250, 10, 20, 5), canvas, 256))).toEqual([
      [0, 0],
      [1, 0],
    ]);
    expect(coords(tilesIntersecting(rect(250, 250, 300, 10), canvas, 256))).toEqual([
      [0, 0],
      [1, 0],
      [2, 0],
      [0, 1],
      [1, 1],
      [2, 1],
    ]);
  });

  it("treats rectangles as half-open, so touching a tile edge does not select the neighbor", () => {
    expect(coords(tilesIntersecting(rect(256, 0, 256, 256), canvas, 256))).toEqual([[1, 0]]);
    expect(coords(tilesIntersecting(rect(255, 255, 2, 2), canvas, 256))).toEqual([
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
  });

  it("clamps to the canvas and returns nothing for empty or off-canvas rectangles", () => {
    expect(tilesIntersecting(EMPTY_RECT, canvas, 256)).toEqual([]);
    expect(tilesIntersecting(rect(700, 0, 10, 10), canvas, 256)).toEqual([]);
    expect(coords(tilesIntersecting(rect(-50, -50, 60, 60), canvas, 256))).toEqual([[0, 0]]);
  });

  it("equals the full grid for the whole canvas, with the same margins", () => {
    expect(tilesIntersecting(canvasRect(canvas), canvas, 256, 2)).toEqual(tileGrid(canvas, 256, 2));
  });

  it("turns a propagated dirty region into the tiles to re-render (worked example)", () => {
    const plan = expectOk(compileGraph(twoColorRiso()));
    // An edit just inside tile (0, 0), touching the tile corner at (256, 256).
    const dirty = propagateDirtyRegions(plan.passes, { src: rect(252, 252, 4, 4) }, plan.canvas);
    const screenBlue = passOf(plan, "screen_blue");
    const outTiles = tilesIntersecting(dirty.get("out") ?? EMPTY_RECT, plan.canvas, DEFAULT_TILE_SIZE, passOf(plan, "out").margin ?? 0);
    const blueTiles = tilesIntersecting(dirty.get("screen_blue") ?? EMPTY_RECT, plan.canvas, DEFAULT_TILE_SIZE, screenBlue.margin ?? 0);
    // screen_blue changes only in [252, 256)^2, inside tile (0, 0)...
    expect(dirty.get("screen_blue")).toEqual(rect(252, 252, 4, 4));
    expect(coords(blueTiles)).toEqual([[0, 0]]);
    expect(blueTiles[0]?.render).toEqual(rect(0, 0, 258, 258));
    // ...but the 2 px misregistration widens out's region to [250, 258)^2, across the corner.
    expect(dirty.get("out")).toEqual(rect(250, 250, 8, 8));
    expect(coords(outTiles)).toEqual([
      [0, 0],
      [1, 0],
      [0, 1],
      [1, 1],
    ]);
    // out has margin 0, so each tile renders exactly its interior.
    for (const t of outTiles) expect(t.render).toEqual(t.interior);
  });
});
