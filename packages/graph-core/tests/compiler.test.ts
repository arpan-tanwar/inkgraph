import { describe, expect, it } from "vitest";
import {
  DIAGNOSTIC_CODES,
  DiagnosticSchema,
  ExecutionPlanSchema,
  NODE_REGISTRY,
  compileGraph,
  serializePlan,
  type DiagnosticCode,
} from "../src/index.js";
import {
  TEST_REGISTRY,
  codes,
  errorsOf,
  expectOk,
  graph,
  passOf,
  shuffle,
  twoColorRiso,
  twoColorRisoText,
  type NodeSpec,
} from "./helpers.js";

/**
 * A minimal valid mask pipeline: img -> sep (with pal) -> [mask] -> gray -> out.
 * `maskRef` is the mask that feeds `gray.in` (defaults to `sep.out`).
 */
function maskPipeline(
  extraNodes: readonly NodeSpec[] = [],
  extraEdges: readonly (readonly [string, string])[] = [],
  maskRef = "sep.out",
): ReturnType<typeof graph> {
  return graph(
    [
      { id: "img", type: "ImageSource", params: { uri: "a.png" } },
      { id: "pal", type: "SpotPalette", params: { inks: ["#FF3B1D", "#1E40FF"] } },
      { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
      { id: "gray", type: "MaskToGray" },
      { id: "out", type: "OUTPUT" },
      ...extraNodes,
    ],
    [
      ["img.out", "sep.image"],
      ["pal.out", "sep.palette"],
      [maskRef, "gray.in"],
      ["gray.out", "out.in"],
      ...extraEdges,
    ],
  );
}

// ---------------------------------------------------------------------------
// Worked example
// ---------------------------------------------------------------------------

describe("worked example: two-color Riso print (architecture.md section 1)", () => {
  const result = compileGraph(twoColorRiso());
  const plan = expectOk(result);

  it("compiles with no diagnostics", () => {
    expect(result.diagnostics).toEqual([]);
    expect(ExecutionPlanSchema.parse(plan)).toEqual(plan);
    expect(plan.format).toBe("inkplan");
    expect(plan.version).toBe(1);
    expect(plan.canvas).toEqual({ width: 2048, height: 2048 });
  });

  it("orders passes by Kahn with id tie-breaking and keeps value nodes off the GPU", () => {
    expect(plan.passes.map((p) => p.node)).toEqual([
      "paper",
      "src",
      "sep_blue",
      "screen_blue",
      "misreg_blue",
      "sep_red",
      "screen_red",
      "red_layer",
      "blue_layer",
      "out",
    ]);
    expect(plan.passes.some((p) => p.node === "pal")).toBe(false);
  });

  it("binds texture inputs to earlier passes by node id", () => {
    const position = new Map(plan.passes.map((p, i) => [p.node, i]));
    for (const pass of plan.passes) {
      for (const source of Object.values(pass.inputs)) {
        expect(position.get(source), `${pass.node} <- ${source}`).toBeLessThan(position.get(pass.node) ?? -1);
      }
    }
    expect(passOf(plan, "sep_red").inputs).toEqual({ image: "src" });
    expect(passOf(plan, "red_layer").inputs).toEqual({ base: "paper", coverage: "screen_red" });
    expect(passOf(plan, "blue_layer").inputs).toEqual({ base: "red_layer", coverage: "misreg_blue" });
    expect(passOf(plan, "out").inputs).toEqual({ in: "blue_layer" });
  });

  it("matches the documented sep_red pass, with the palette folded into linear-light uniforms", () => {
    const pass = passOf(plan, "sep_red");
    expect(pass.kernel).toBe("spot_separation@1");
    expect(pass.output).toEqual({ type: "mask", format: "R8" });
    expect(pass.radius).toBe(0);
    expect(pass.key).toMatch(/^[0-9a-f]{16}$/);
    expect(pass.margin).toBe(0);
    expect(pass.fullFrame).toBe(false);
    expect(Object.keys(pass.uniforms)).toEqual(["u_inkIndex", "u_palette", "u_paletteCount"]);
    expect(pass.uniforms["u_inkIndex"]).toBe(0);
    expect(pass.uniforms["u_paletteCount"]).toBe(2);
    const palette = pass.uniforms["u_palette"] as number[][];
    const expected = [
      [1.0, 0.044, 0.012, 1.0],
      [0.013, 0.051, 1.0, 1.0],
    ];
    expect(palette).toHaveLength(2);
    palette.forEach((ink, i) => ink.forEach((c, j) => expect(c).toBeCloseTo(expected[i]?.[j] ?? NaN, 3)));
  });

  it("emits per-node kernels, uniforms, resources and radii", () => {
    expect(passOf(plan, "screen_red")).toMatchObject({
      kernel: "am_halftone@1",
      uniforms: { u_angleDeg: 15, u_dpi: 600, u_lpi: 85 },
      output: { type: "mask", format: "R8" },
      radius: 0,
    });
    expect(passOf(plan, "screen_blue").uniforms).toEqual({ u_angleDeg: 75, u_dpi: 600, u_lpi: 85 });
    expect(passOf(plan, "misreg_blue")).toMatchObject({
      kernel: "riso_misregister@1",
      uniforms: { u_offsetPx: [2, -1] },
      radius: 2,
    });
    // misreg_blue is the only node in the example with a non-zero radius (section 4.2).
    expect(plan.passes.filter((p) => p.radius !== 0).map((p) => p.node)).toEqual(["misreg_blue"]);
    expect(passOf(plan, "src")).toMatchObject({ kernel: "image_source@1", resources: { image: "assets/portrait.png" } });
    expect(passOf(plan, "paper").uniforms["u_grain"]).toBe(0.35);
    expect(passOf(plan, "blue_layer")).toMatchObject({ kernel: "ink_layer@1", output: { type: "rgba", format: "RGBA16F" } });
    expect(passOf(plan, "out")).toMatchObject({ kernel: "output@1", output: { type: "rgba", format: "RGBA16F" } });
    // Only passes with resources carry the field.
    expect(plan.passes.filter((p) => "resources" in p).map((p) => p.node)).toEqual(["src"]);
  });

  it("accepts the document as JSON text and produces identical bytes", () => {
    expect(serializePlan(expectOk(compileGraph(twoColorRisoText())))).toBe(serializePlan(plan));
  });
});

// ---------------------------------------------------------------------------
// Determinism
// ---------------------------------------------------------------------------

describe("determinism", () => {
  const doc = twoColorRiso();
  const baseline = serializePlan(expectOk(compileGraph(doc)));

  it("is byte-identical across repeated compiles", () => {
    expect(serializePlan(expectOk(compileGraph(twoColorRiso())))).toBe(baseline);
  });

  it.each([1, 2, 3, 7, 42, 1337, 2026, 65535])("is byte-identical when nodes and edges are permuted (seed %i)", (seed) => {
    const permuted = { ...doc, nodes: shuffle(doc.nodes, seed), edges: shuffle(doc.edges, seed * 31 + 1) };
    expect(serializePlan(expectOk(compileGraph(permuted)))).toBe(baseline);
  });

  it("is byte-identical when nodes and edges are reversed", () => {
    const reversed = { ...doc, nodes: [...doc.nodes].reverse(), edges: [...doc.edges].reverse() };
    expect(serializePlan(expectOk(compileGraph(reversed)))).toBe(baseline);
  });

  it("is byte-identical when param and document keys are reordered", () => {
    const reordered = {
      edges: doc.edges.map((e) => ({ to: e.to, from: e.from })),
      nodes: doc.nodes.map((n) => ({
        params: Object.fromEntries(Object.entries(n.params).reverse()),
        type: n.type,
        id: n.id,
      })),
      canvas: { height: doc.canvas.height, width: doc.canvas.width },
      version: doc.version,
      format: doc.format,
    };
    expect(serializePlan(expectOk(compileGraph(reordered)))).toBe(baseline);
  });

  it("reports diagnostics in the same order regardless of input order", () => {
    const broken = maskPipeline(
      [
        { id: "a", type: "DotGain" },
        { id: "b", type: "DotGain" },
        { id: "z", type: "DotGain" },
        { id: "y", type: "DotGain" },
      ],
      [
        ["a.out", "b.in"],
        ["b.out", "a.in"],
        ["z.out", "y.in"],
        ["y.out", "z.in"],
      ],
    );
    const expected = JSON.stringify(compileGraph(broken).diagnostics);
    for (const seed of [5, 9, 11]) {
      const permuted = { ...broken, nodes: shuffle(broken.nodes, seed), edges: shuffle(broken.edges, seed + 100) };
      expect(JSON.stringify(compileGraph(permuted).diagnostics)).toBe(expected);
    }
  });
});

// ---------------------------------------------------------------------------
// Fan-in from one source and edge-count indegree
// ---------------------------------------------------------------------------

describe("multi-edge fan-in from the same source node", () => {
  it("lets one output drive two inputs of the same consumer (src.out -> mix.a, src.out -> mix.b)", () => {
    const doc = maskPipeline([{ id: "mix", type: "Mix" }], [["sep.out", "mix.a"], ["sep.out", "mix.b"]], "mix.out");
    const plan = expectOk(compileGraph(doc, TEST_REGISTRY));
    expect(plan.passes.map((p) => p.node)).toEqual(["img", "sep", "mix", "gray", "out"]);
    expect(passOf(plan, "mix").inputs).toEqual({ a: "sep", b: "sep" });
    expect(passOf(plan, "mix").uniforms).toEqual({ u_t: 0.5 });
  });

  it("counts indegree per edge, so the consumer waits for every driver", () => {
    // `aa` drives both mix.a and mix.b, so `mix` starts at indegree 2 and is
    // decremented once per edge when `aa` runs. If counting and decrementing
    // disagreed (distinct predecessors vs edges), `mix` would either never
    // become ready (a false E_CYCLE) or be scheduled twice. `mix2` waits on
    // both `mix` and `zz`; after `aa`, the ready set is {mix, zz}, and the id
    // tie-break runs `mix` first.
    const doc = graph(
      [
        { id: "img", type: "ImageSource", params: { uri: "a.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#000000"] } },
        { id: "aa", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "zz", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "mix", type: "Mix" },
        { id: "mix2", type: "Mix" },
        { id: "gray", type: "MaskToGray" },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img.out", "aa.image"],
        ["img.out", "zz.image"],
        ["pal.out", "aa.palette"],
        ["pal.out", "zz.palette"],
        ["aa.out", "mix.a"],
        ["aa.out", "mix.b"],
        ["mix.out", "mix2.a"],
        ["zz.out", "mix2.b"],
        ["mix2.out", "gray.in"],
        ["gray.out", "out.in"],
      ],
    );
    const order = expectOk(compileGraph(doc, TEST_REGISTRY)).passes.map((p) => p.node);
    expect(order).toEqual(["img", "aa", "mix", "zz", "mix2", "gray", "out"]);
  });

  it("lets an output fan out to many consumers", () => {
    const plan = expectOk(compileGraph(twoColorRiso()));
    const consumersOfSrc = plan.passes.filter((p) => Object.values(p.inputs).includes("src")).map((p) => p.node);
    expect(consumersOfSrc).toEqual(["sep_blue", "sep_red"]);
  });
});

// ---------------------------------------------------------------------------
// Diagnostics: one block per code
// ---------------------------------------------------------------------------

describe("diagnostics", () => {
  it("every diagnostic has the documented shape", () => {
    const samples = [
      compileGraph(null),
      compileGraph(graph([], [])),
      compileGraph(maskPipeline([{ id: "a", type: "DotGain" }, { id: "b", type: "DotGain" }], [["a.out", "b.in"], ["b.out", "a.in"]])),
      compileGraph(maskPipeline([{ id: "dead", type: "MaskToGray" }], [["sep.out", "dead.in"]])),
    ];
    for (const result of samples) {
      expect(result.diagnostics.length).toBeGreaterThan(0);
      for (const d of result.diagnostics) expect(DiagnosticSchema.parse(d)).toEqual(d);
    }
  });

  describe("E_SCHEMA", () => {
    it.each<[string, unknown]>([
      ["null", null],
      ["undefined", undefined],
      ["a number", 42],
      ["an array", []],
      ["an empty object", {}],
      ["the wrong format tag", { ...graph([], []), format: "inkplan" }],
      ["a newer version", { ...graph([], []), version: 2 }],
      ["a fractional version", { ...graph([], []), version: 1.5 }],
      ["a zero-width canvas", graph([], [], { width: 0, height: 10 })],
      ["an oversized canvas", graph([], [], { width: 16385, height: 10 })],
      ["an unknown top-level key", { ...graph([], []), layout: {} }],
      ["a bad node id", graph([{ id: "Bad.Id", type: "OUTPUT" }], [])],
      ["non-object params", { ...graph([], []), nodes: [{ id: "a", type: "OUTPUT", params: null }] }],
      ["missing params", { ...graph([], []), nodes: [{ id: "a", type: "OUTPUT" }] }],
      ["a malformed endpoint", graph([{ id: "out", type: "OUTPUT" }], [["nodot", "out.in"]])],
      ["an endpoint with two dots", graph([{ id: "out", type: "OUTPUT" }], [["a.b.c", "out.in"]])],
    ])("is reported for %s", (_label, input) => {
      const result = compileGraph(input);
      expect(result.ok).toBe(false);
      expect(result.plan).toBeNull();
      expect(new Set(codes(result))).toEqual(new Set(["E_SCHEMA"]));
    });

    it("is reported for invalid JSON text", () => {
      const result = compileGraph("{ not json");
      expect(codes(result)).toEqual(["E_SCHEMA"]);
      expect(result.diagnostics[0]?.message).toMatch(/not valid JSON/);
    });

    it("names the path and attributes node issues to the node id", () => {
      const result = compileGraph({ ...graph([], []), nodes: [{ id: "paper", type: "PaperStock", params: [] }] });
      expect(result.diagnostics[0]?.message).toMatch(/^nodes\[0\]\.params: /);
      expect(result.diagnostics[0]?.nodes).toEqual(["paper"]);
    });

    it("stops before any later stage", () => {
      const doc = { ...graph([{ id: "x", type: "NoSuchType" }], []), version: 3 };
      expect(codes(compileGraph(doc))).toEqual(["E_SCHEMA"]);
    });
  });

  it("E_DUPLICATE_NODE_ID", () => {
    const doc = maskPipeline([{ id: "sep", type: "SpotSeparation", params: { inkIndex: 1 } }]);
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_DUPLICATE_NODE_ID"]);
    expect(result.diagnostics[0]).toMatchObject({ severity: "error", nodes: ["sep"], ports: [] });
    expect(result.diagnostics[0]?.message).toMatch(/2 nodes/);
  });

  it("E_UNKNOWN_NODE_TYPE", () => {
    const result = compileGraph(maskPipeline([{ id: "blur", type: "GaussianBlur" }]));
    expect(codes(result)).toEqual(["E_UNKNOWN_NODE_TYPE"]);
    expect(result.diagnostics[0]?.nodes).toEqual(["blur"]);
    expect(result.diagnostics[0]?.message).toContain('"GaussianBlur"');
  });

  describe("E_UNKNOWN_PORT", () => {
    it("is reported for a port the node type does not declare", () => {
      // gray.in still has an edge (with a bad source), so it is not also reported as unconnected.
      const result = compileGraph(maskPipeline([], [], "sep.mask"));
      expect(codes(result)).toEqual(["E_UNKNOWN_PORT"]);
      expect(result.diagnostics[0]).toMatchObject({ nodes: ["sep"], ports: ["sep.mask"] });
      expect(result.diagnostics[0]?.message).toMatch(/no output port mask \(outputs: out\)/);
    });

    it("is reported for a misspelled target port, alongside the input it left unconnected", () => {
      const doc = maskPipeline();
      doc.edges = doc.edges.map((e) => (e.to === "sep.image" ? { from: e.from, to: "sep.imag" } : e));
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_UNKNOWN_PORT", "E_REQUIRED_INPUT_UNCONNECTED"]);
      expect(result.diagnostics[0]?.message).toMatch(/no input port imag \(inputs: image, palette\)/);
      expect(result.diagnostics[1]?.ports).toEqual(["sep.image"]);
    });

    it("is reported when an input is used as a source", () => {
      const doc = maskPipeline([{ id: "dg", type: "DotGain" }], [["sep.image", "dg.in"]]);
      const result = compileGraph(doc);
      expect(codes(result)).toContain("E_UNKNOWN_PORT");
      const d = result.diagnostics.find((x) => x.code === "E_UNKNOWN_PORT");
      expect(d?.message).toMatch(/sep\.image is an input port and cannot be an edge source/);
    });

    it("is reported when an output is used as a target", () => {
      const doc = maskPipeline([{ id: "dg", type: "DotGain" }], [["sep.out", "dg.in"], ["sep.out", "dg.out"]]);
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_UNKNOWN_PORT"]);
      expect(result.diagnostics[0]?.message).toMatch(/dg\.out is an output port and cannot be an edge target/);
    });

    it("is reported for an edge to a node that does not exist", () => {
      const result = compileGraph(maskPipeline([], [["ghost.out", "sep.image"]]));
      const unknown = result.diagnostics.filter((d) => d.code === "E_UNKNOWN_PORT");
      expect(unknown).toHaveLength(1);
      expect(unknown[0]).toMatchObject({ nodes: [], ports: ["ghost.out"] });
      expect(unknown[0]?.message).toMatch(/unknown node ghost/);
    });
  });

  it("E_PORT_TYPE_MISMATCH names both types", () => {
    // A mask cannot feed an rgba input without an explicit conversion node.
    const doc = graph(
      [
        { id: "img", type: "ImageSource", params: { uri: "a.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#FF3B1D"] } },
        { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img.out", "sep.image"],
        ["pal.out", "sep.palette"],
        ["sep.out", "out.in"],
      ],
    );
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_PORT_TYPE_MISMATCH"]);
    expect(result.diagnostics[0]).toMatchObject({ nodes: ["out", "sep"], ports: ["sep.out", "out.in"] });
    expect(result.diagnostics[0]?.message).toMatch(/mask output sep\.out to rgba input out\.in/);
  });

  it("E_PORT_TYPE_MISMATCH for a texture wired into a value port", () => {
    const doc = maskPipeline([{ id: "dg", type: "DotGain" }], [["sep.out", "dg.in"], ["sep.out", "dg.amount"]], "dg.out");
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_PORT_TYPE_MISMATCH"]);
    expect(result.diagnostics[0]?.message).toMatch(/mask output sep\.out to scalar input dg\.amount/);
  });

  it("E_INPUT_MULTIPLY_DRIVEN", () => {
    const doc = maskPipeline(
      [
        { id: "img2", type: "ImageSource", params: { uri: "b.png" } },
      ],
      [["img2.out", "sep.image"]],
    );
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_INPUT_MULTIPLY_DRIVEN"]);
    expect(result.diagnostics[0]).toMatchObject({
      nodes: ["img", "img2", "sep"],
      ports: ["sep.image", "img.out", "img2.out"],
    });
  });

  it("E_INPUT_MULTIPLY_DRIVEN for a duplicated edge", () => {
    const result = compileGraph(maskPipeline([], [["img.out", "sep.image"]]));
    expect(codes(result)).toEqual(["E_INPUT_MULTIPLY_DRIVEN"]);
  });

  describe("E_REQUIRED_INPUT_UNCONNECTED", () => {
    it("is reported for an unconnected texture input", () => {
      const doc = maskPipeline([{ id: "layer", type: "InkLayer", params: { inkIndex: 0 } }], [["pal.out", "layer.palette"], ["sep.out", "layer.coverage"]]);
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_REQUIRED_INPUT_UNCONNECTED"]);
      expect(result.diagnostics[0]).toMatchObject({ nodes: ["layer"], ports: ["layer.base"] });
      expect(result.diagnostics[0]?.message).toMatch(/required rgba input layer\.base/);
    });

    it("is reported for an unconnected palette input", () => {
      const doc = graph(
        [
          { id: "img", type: "ImageSource", params: { uri: "a.png" } },
          { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
          { id: "gray", type: "MaskToGray" },
          { id: "out", type: "OUTPUT" },
        ],
        [
          ["img.out", "sep.image"],
          ["sep.out", "gray.in"],
          ["gray.out", "out.in"],
        ],
      );
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_REQUIRED_INPUT_UNCONNECTED"]);
      expect(result.diagnostics[0]?.ports).toEqual(["sep.palette"]);
    });

    it("is reported for every unconnected input, including on OUTPUT", () => {
      const result = compileGraph(graph([{ id: "out", type: "OUTPUT" }, { id: "ink", type: "InkLayer", params: { inkIndex: 0 } }], []));
      expect(result.diagnostics.map((d) => d.ports[0])).toEqual(["ink.base", "ink.coverage", "ink.palette", "out.in"]);
    });

    it("is not reported for optional scalar/vec2 inputs (they fall back to params)", () => {
      const doc = maskPipeline([{ id: "dg", type: "DotGain" }, { id: "mis", type: "RisoMisregister" }], [["sep.out", "dg.in"], ["dg.out", "mis.in"]], "mis.out");
      expectOk(compileGraph(doc));
    });
  });

  describe("E_PARAM", () => {
    it.each<[string, NodeSpec, RegExp]>([
      ["an unknown key", { id: "x", type: "AMHalftone", params: { lpi: 85, angle: 45 } }, /params: .*angle/],
      ["a wrong type", { id: "x", type: "AMHalftone", params: { lpi: "85" } }, /params\.lpi: /],
      ["an out-of-range value", { id: "x", type: "DotGain", params: { amount: 1.5 } }, /params\.amount: /],
      ["a non-integer where an integer is required", { id: "x", type: "DotGain", params: { iterations: 2.5 } }, /params\.iterations: /],
      ["a missing required param", { id: "x", type: "SpotSeparation", params: {} }, /params\.inkIndex: /],
      ["a malformed color", { id: "x", type: "PaperStock", params: { tone: "beige" } }, /params\.tone: .*#RRGGBB/],
      ["too many inks", { id: "x", type: "SpotPalette", params: { inks: Array(9).fill("#000000") } }, /params\.inks: /],
      ["lpi above dpi / 2", { id: "x", type: "AMHalftone", params: { lpi: 400, dpi: 600 } }, /params\.lpi: lpi must be at most dpi \/ 2/],
      ["a vec2 with the wrong arity", { id: "x", type: "RisoMisregister", params: { offsetPx: [1, 2, 3] } }, /params\.offsetPx: /],
    ])("is reported for %s", (_label, node, message) => {
      const result = compileGraph(maskPipeline([node]));
      expect(codes(result)).toEqual(["E_PARAM"]);
      expect(result.diagnostics[0]?.nodes).toEqual(["x"]);
      expect(result.diagnostics[0]?.message).toMatch(message);
    });

    it("is reported for an ink index beyond the connected palette", () => {
      const doc = maskPipeline();
      const sep = doc.nodes.find((n) => n.id === "sep");
      if (sep !== undefined) sep.params = { inkIndex: 5 };
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_PARAM"]);
      expect(result.diagnostics[0]?.nodes).toEqual(["pal", "sep"]);
      expect(result.diagnostics[0]?.message).toMatch(/inkIndex 5 is out of range for a palette of 2 ink/);
    });

    it("is reported when a value node drives a param out of range", () => {
      const doc = maskPipeline(
        [
          { id: "dg", type: "DotGain" },
          { id: "amt", type: "ScalarValue", params: { value: 4 } },
        ],
        [["sep.out", "dg.in"], ["amt.out", "dg.amount"]],
        "dg.out",
      );
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_PARAM"]);
      expect(result.diagnostics[0]).toMatchObject({ nodes: ["amt", "dg"], ports: ["dg.amount", "amt.out"] });
      expect(result.diagnostics[0]?.message).toMatch(/params\.amount \(driven by amt\.out\)/);
    });

    it("reports every param error in the stage together", () => {
      const doc = maskPipeline([
        { id: "x", type: "DotGain", params: { amount: 2, iterations: 0 } },
        { id: "y", type: "MaskToGray", params: { invert: true } },
      ]);
      const result = compileGraph(doc);
      expect(codes(result)).toEqual(["E_PARAM", "E_PARAM", "E_PARAM"]);
      expect(result.diagnostics.map((d) => d.nodes[0])).toEqual(["x", "x", "y"]);
    });
  });

  it("E_NO_OUTPUT", () => {
    const result = compileGraph(graph([{ id: "img", type: "ImageSource", params: { uri: "a.png" } }], []));
    expect(codes(result)).toEqual(["E_NO_OUTPUT"]);
    expect(result.diagnostics[0]).toMatchObject({ nodes: [], ports: [] });
    expect(codes(compileGraph(graph([], [])))).toEqual(["E_NO_OUTPUT"]);
  });

  it("E_MULTIPLE_OUTPUT", () => {
    const doc = maskPipeline([{ id: "out2", type: "OUTPUT" }], [["gray.out", "out2.in"]]);
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_MULTIPLE_OUTPUT"]);
    expect(result.diagnostics[0]?.nodes).toEqual(["out", "out2"]);
  });

  it("reports node-stage errors together and stops before edge checks", () => {
    const doc = graph(
      [
        { id: "a", type: "Nope" },
        { id: "b", type: "DotGain", params: { amount: -1 } },
        { id: "b", type: "MaskToGray" },
      ],
      [["a.out", "zzz.in"]],
    );
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_DUPLICATE_NODE_ID", "E_UNKNOWN_NODE_TYPE", "E_PARAM", "E_NO_OUTPUT"]);
  });

  it("reports edge-stage errors together", () => {
    const doc = maskPipeline(
      [
        { id: "img2", type: "ImageSource", params: { uri: "b.png" } },
        { id: "dg", type: "DotGain" },
      ],
      [
        ["img2.out", "sep.image"],
        ["img.out", "dg.in"],
        ["sep.out", "dg.nope"],
      ],
    );
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_UNKNOWN_PORT", "E_PORT_TYPE_MISMATCH", "E_INPUT_MULTIPLY_DRIVEN"]);
  });

  describe("W_UNREACHABLE", () => {
    it("warns about and prunes nodes that do not contribute to OUTPUT", () => {
      const doc = maskPipeline(
        [
          { id: "dead_gray", type: "MaskToGray" },
          { id: "dead_paper", type: "PaperStock" },
          { id: "dead_amt", type: "ScalarValue", params: { value: 0.3 } },
        ],
        [["sep.out", "dead_gray.in"]],
      );
      const result = compileGraph(doc);
      const plan = expectOk(result);
      expect(result.diagnostics.map((d) => [d.code, d.severity, d.nodes])).toEqual([
        ["W_UNREACHABLE", "warning", ["dead_amt"]],
        ["W_UNREACHABLE", "warning", ["dead_gray"]],
        ["W_UNREACHABLE", "warning", ["dead_paper"]],
      ]);
      expect(plan.passes.map((p) => p.node)).toEqual(["img", "sep", "gray", "out"]);
    });

    it("still validates pruned nodes before pruning them", () => {
      const doc = maskPipeline([{ id: "dead", type: "DotGain", params: { amount: 9 } }], [["sep.out", "dead.in"]]);
      expect(codes(compileGraph(doc))).toEqual(["E_PARAM"]);
    });
  });

  it("covers every diagnostic code", () => {
    // Guard: if a code is added to the schema, this suite must grow with it.
    const exercised: DiagnosticCode[] = [
      "E_SCHEMA",
      "E_DUPLICATE_NODE_ID",
      "E_UNKNOWN_NODE_TYPE",
      "E_UNKNOWN_PORT",
      "E_PORT_TYPE_MISMATCH",
      "E_INPUT_MULTIPLY_DRIVEN",
      "E_REQUIRED_INPUT_UNCONNECTED",
      "E_PARAM",
      "E_NO_OUTPUT",
      "E_MULTIPLE_OUTPUT",
      "E_CYCLE",
      "W_UNREACHABLE",
    ];
    expect([...exercised].sort()).toEqual([...DIAGNOSTIC_CODES].sort());
  });
});

// ---------------------------------------------------------------------------
// Cycles
// ---------------------------------------------------------------------------

describe("E_CYCLE", () => {
  it("reports a 2-node cycle with a port-level path", () => {
    const doc = maskPipeline(
      [
        { id: "a", type: "DotGain" },
        { id: "b", type: "DotGain" },
      ],
      [
        ["a.out", "b.in"],
        ["b.out", "a.in"],
      ],
    );
    const result = compileGraph(doc);
    expect(result.ok).toBe(false);
    expect(result.diagnostics).toEqual([
      {
        code: "E_CYCLE",
        severity: "error",
        message: "graph contains a cycle: a.out -> b.in -> b.out -> a.in",
        nodes: ["a", "b"],
        ports: ["a.out", "b.in", "b.out", "a.in"],
      },
    ]);
  });

  it("reports a 3+ node cycle starting at the smallest id, and excludes downstream residual nodes", () => {
    // dot_gain -> halftone -> mix -> dot_gain is the cycle. mix also feeds
    // gray -> out, which Kahn leaves in the residual but which are not cyclic.
    const doc = graph(
      [
        { id: "img", type: "ImageSource", params: { uri: "a.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#FF3B1D"] } },
        { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "mix", type: "Mix" },
        { id: "halftone", type: "AMHalftone" },
        { id: "dot_gain", type: "DotGain" },
        { id: "gray", type: "MaskToGray" },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img.out", "sep.image"],
        ["pal.out", "sep.palette"],
        ["sep.out", "mix.b"],
        ["dot_gain.out", "halftone.in"],
        ["halftone.out", "mix.a"],
        ["mix.out", "dot_gain.in"],
        ["mix.out", "gray.in"],
        ["gray.out", "out.in"],
      ],
    );
    const result = compileGraph(doc, TEST_REGISTRY);
    expect(codes(result)).toEqual(["E_CYCLE"]);
    expect(result.diagnostics[0]?.message).toBe(
      "graph contains a cycle: dot_gain.out -> halftone.in -> halftone.out -> mix.a -> mix.out -> dot_gain.in",
    );
    expect(result.diagnostics[0]?.nodes).toEqual(["dot_gain", "halftone", "mix"]);
    expect(result.diagnostics[0]?.nodes).not.toContain("gray");
    expect(result.diagnostics[0]?.nodes).not.toContain("out");
  });

  it("reports a self-loop", () => {
    const doc = maskPipeline([{ id: "m", type: "Mix" }], [["m.out", "m.a"], ["sep.out", "m.b"]], "m.out");
    const result = compileGraph(doc, TEST_REGISTRY);
    expect(result.diagnostics).toEqual([
      {
        code: "E_CYCLE",
        severity: "error",
        message: "graph contains a cycle: m.out -> m.a",
        nodes: ["m"],
        ports: ["m.out", "m.a"],
      },
    ]);
  });

  it("catches a cycle in an unreachable dead branch before pruning", () => {
    // a <-> b never reaches OUTPUT, so pruning would drop it silently.
    const doc = maskPipeline(
      [
        { id: "a", type: "DotGain" },
        { id: "b", type: "DotGain" },
      ],
      [
        ["a.out", "b.in"],
        ["b.out", "a.in"],
      ],
    );
    const result = compileGraph(doc);
    expect(codes(result)).toEqual(["E_CYCLE"]);
    expect(codes(result)).not.toContain("W_UNREACHABLE");
    expect(result.plan).toBeNull();
  });

  it("reports one representative cycle per SCC, deterministically", () => {
    // x feeds both y and z, and both feed back into x: one SCC, two elementary cycles.
    const doc = maskPipeline(
      [
        { id: "x", type: "Mix" },
        { id: "y", type: "DotGain" },
        { id: "z", type: "DotGain" },
      ],
      [
        ["x.out", "z.in"],
        ["x.out", "y.in"],
        ["y.out", "x.a"],
        ["z.out", "x.b"],
      ],
    );
    const result = compileGraph(doc, TEST_REGISTRY);
    expect(codes(result)).toEqual(["E_CYCLE"]);
    expect(result.diagnostics[0]?.message).toBe("graph contains a cycle: x.out -> y.in -> y.out -> x.a");
  });

  it("reports each independent SCC, ordered by smallest id", () => {
    const doc = maskPipeline(
      [
        { id: "q", type: "DotGain" },
        { id: "r", type: "DotGain" },
        { id: "c", type: "DotGain" },
        { id: "d", type: "DotGain" },
        { id: "e", type: "DotGain" },
      ],
      [
        ["q.out", "r.in"],
        ["r.out", "q.in"],
        ["c.out", "d.in"],
        ["d.out", "e.in"],
        ["e.out", "c.in"],
      ],
    );
    const result = compileGraph(doc);
    expect(result.diagnostics.map((d) => d.message)).toEqual([
      "graph contains a cycle: c.out -> d.in -> d.out -> e.in -> e.out -> c.in",
      "graph contains a cycle: q.out -> r.in -> r.out -> q.in",
    ]);
  });
});

// ---------------------------------------------------------------------------
// CPU value-node evaluation
// ---------------------------------------------------------------------------

describe("CPU value-node evaluation", () => {
  it("converts SpotPalette hex inks to linear-light [r, g, b, 1.0] uniforms", () => {
    const doc = maskPipeline();
    const pal = doc.nodes.find((n) => n.id === "pal");
    if (pal !== undefined) pal.params = { inks: ["#FFFFFF", "#000000", "#808080", "#0A0A0A"] };
    const sep = passOf(expectOk(compileGraph(doc)), "sep");
    const palette = sep.uniforms["u_palette"] as number[][];
    expect(sep.uniforms["u_paletteCount"]).toBe(4);
    expect(palette[0]).toEqual([1, 1, 1, 1]);
    expect(palette[1]).toEqual([0, 0, 0, 1]);
    expect(palette[2]?.[0]).toBeCloseTo(0.2158605, 6);
    expect(palette[3]?.[0]).toBeCloseTo(10 / 255 / 12.92, 12);
    for (const ink of palette) expect(ink[3]).toBe(1);
  });

  it("uses the param for an unconnected scalar input", () => {
    const doc = maskPipeline([{ id: "dg", type: "DotGain", params: { amount: 0.2 } }], [["sep.out", "dg.in"]], "dg.out");
    expect(passOf(expectOk(compileGraph(doc)), "dg").uniforms).toEqual({ u_amount: 0.2, u_iterations: 2 });
  });

  it("lets a ScalarValue override the param of the same name", () => {
    const doc = maskPipeline(
      [
        { id: "dg", type: "DotGain", params: { amount: 0.2 } },
        { id: "amt", type: "ScalarValue", params: { value: 0.6 } },
      ],
      [["sep.out", "dg.in"], ["amt.out", "dg.amount"]],
      "dg.out",
    );
    const plan = expectOk(compileGraph(doc));
    expect(passOf(plan, "dg").uniforms).toEqual({ u_amount: 0.6, u_iterations: 2 });
    expect(passOf(plan, "dg").inputs).toEqual({ in: "sep" });
    expect(plan.passes.map((p) => p.node)).not.toContain("amt");
  });

  it("lets a Vec2Value drive a vec2 input, and computes radius from the driven value", () => {
    const doc = maskPipeline(
      [
        { id: "mis", type: "RisoMisregister", params: { offsetPx: [0, 0] } },
        { id: "off", type: "Vec2Value", params: { value: [1.5, -0.5] } },
      ],
      [["sep.out", "mis.in"], ["off.out", "mis.offsetPx"]],
      "mis.out",
    );
    const mis = passOf(expectOk(compileGraph(doc)), "mis");
    expect(mis.uniforms).toEqual({ u_offsetPx: [1.5, -0.5] });
    expect(mis.radius).toBe(3);
  });

  it("evaluates a shared value node once and fans it out to every consumer", () => {
    const plan = expectOk(compileGraph(twoColorRiso()));
    const palettes = ["sep_red", "sep_blue", "red_layer", "blue_layer"].map((id) => passOf(plan, id).uniforms["u_palette"]);
    for (const p of palettes) expect(p).toEqual(palettes[0]);
  });
});

// ---------------------------------------------------------------------------
// Robustness
// ---------------------------------------------------------------------------

describe("never throws on invalid input", () => {
  const nasty: unknown[] = [
    null,
    undefined,
    0,
    Number.NaN,
    "",
    "[]",
    "null",
    "{",
    true,
    Symbol("x"),
    () => 1,
    [],
    { format: "inkgraph" },
    { ...graph([], []), nodes: "nope" },
    { ...graph([], []), nodes: [null] },
    { ...graph([], []), edges: [{ from: 1, to: 2 }] },
    graph([{ id: "out", type: "OUTPUT", params: { __proto__: { x: 1 } } }], []),
    graph([{ id: "out", type: "OUTPUT" }], [["out.in", "out.in"]]),
    graph([{ id: "out", type: "OUTPUT" }], [["out.out", "out.in"]]),
    graph([{ id: "pal", type: "SpotPalette", params: { inks: [] } }], []),
  ];

  it.each(nasty.map((input, i) => [i, input] as const))("input #%i", (_i, input) => {
    let result: ReturnType<typeof compileGraph> | undefined;
    expect(() => {
      result = compileGraph(input);
    }).not.toThrow();
    expect(result?.ok).toBe(false);
    expect(errorsOf(result as ReturnType<typeof compileGraph>).length).toBeGreaterThan(0);
  });
});

// ---------------------------------------------------------------------------
// Compile options (Day 2: tile size)
// ---------------------------------------------------------------------------

describe("compile options", () => {
  const doc = twoColorRiso();
  const baseline = serializePlan(expectOk(compileGraph(doc)));

  it("accepts every call form, with identical output under the defaults", () => {
    expect(serializePlan(expectOk(compileGraph(doc, NODE_REGISTRY)))).toBe(baseline);
    expect(serializePlan(expectOk(compileGraph(doc, {})))).toBe(baseline);
    expect(serializePlan(expectOk(compileGraph(doc, { registry: NODE_REGISTRY, tileSize: 256 })))).toBe(baseline);
    expect(serializePlan(expectOk(compileGraph(doc, NODE_REGISTRY, { tileSize: 256 })))).toBe(baseline);
    expect(serializePlan(expectOk(compileGraph(doc, undefined, { tileSize: 256 })))).toBe(baseline);
  });

  it("takes the registry from the options object", () => {
    const mixed = graph(
      [
        { id: "img", type: "ImageSource", params: { uri: "a.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#000000"] } },
        { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "mix", type: "Mix" },
        { id: "gray", type: "MaskToGray" },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img.out", "sep.image"],
        ["pal.out", "sep.palette"],
        ["sep.out", "mix.a"],
        ["sep.out", "mix.b"],
        ["mix.out", "gray.in"],
        ["gray.out", "out.in"],
      ],
    );
    expect(codes(compileGraph(mixed))).toEqual(["E_UNKNOWN_NODE_TYPE"]);
    expect(compileGraph(mixed, { registry: TEST_REGISTRY }).ok).toBe(true);
    expect(serializePlan(expectOk(compileGraph(mixed, { registry: TEST_REGISTRY, tileSize: 64 })))).toBe(
      serializePlan(expectOk(compileGraph(mixed, TEST_REGISTRY, { tileSize: 64 }))),
    );
  });

  it("hashes the tile size into every key and changes nothing else", () => {
    const small = expectOk(compileGraph(doc, { tileSize: 128 }));
    const base = expectOk(compileGraph(doc));
    small.passes.forEach((pass, i) => {
      const { key, ...rest } = pass;
      const { key: baseKey, ...baseRest } = base.passes[i] ?? { key: null };
      expect(key).not.toBe(baseKey);
      expect(rest).toEqual(baseRest);
    });
  });

  it("emits key, margin and fullFrame on every pass", () => {
    for (const pass of expectOk(compileGraph(doc)).passes) {
      expect(pass.key).toMatch(/^[0-9a-f]{16}$/);
      expect(typeof pass.margin).toBe("number");
      expect(pass.fullFrame).toBe(false);
    }
  });

  it.each([0, -256, 1.5, NaN])("throws a RangeError for tileSize %s (a programmer error, not user input)", (tileSize) => {
    expect(() => compileGraph(doc, { tileSize })).toThrow(RangeError);
  });
});
