import { describe, expect, it } from "vitest";
import { z } from "zod";
import {
  BUILTIN_NODES,
  DIAGNOSTIC_CODES,
  DiagnosticCodeSchema,
  ExecutionPlanSchema,
  GraphDocumentSchema,
  NODE_REGISTRY,
  OUTPUT_NODE_TYPE,
  PortTypeSchema,
  createRegistry,
  defineNode,
  formatEndpoint,
  hexToLinearRgba,
  isTextureType,
  isValueNode,
  isValueType,
  offsetRadius,
  parseEndpoint,
  severityOf,
  srgbToLinear,
} from "../src/index.js";
import { graph, twoColorRiso } from "./helpers.js";

describe("parseEndpoint", () => {
  it("splits node.port", () => {
    expect(parseEndpoint("sep_red.image")).toEqual({ node: "sep_red", port: "image" });
    expect(parseEndpoint("misreg_blue.offsetPx")).toEqual({ node: "misreg_blue", port: "offsetPx" });
    expect(formatEndpoint("a", "out")).toBe("a.out");
  });

  it.each(["", "src", "src.", ".out", "a.b.c", "Src.out", "1src.out", "src.out ", "src-x.out", "src._x"])(
    "rejects %j",
    (ref) => {
      expect(parseEndpoint(ref)).toBeNull();
    },
  );
});

describe("GraphDocumentSchema", () => {
  it("accepts the worked two-color Riso example", () => {
    expect(GraphDocumentSchema.safeParse(twoColorRiso()).success).toBe(true);
  });

  it("enforces the node id pattern ^[a-z][a-z0-9_]*$", () => {
    for (const id of ["a", "sep_red", "x9", "a_b_c"]) {
      expect(GraphDocumentSchema.safeParse(graph([{ id, type: "OUTPUT" }], [])).success, id).toBe(true);
    }
    for (const id of ["", "A", "9a", "_a", "a.b", "a-b", "aB"]) {
      expect(GraphDocumentSchema.safeParse(graph([{ id, type: "OUTPUT" }], [])).success, id).toBe(false);
    }
  });

  it("bounds canvas dimensions to 1..16384 integers", () => {
    const ok = (width: number, height: number): boolean =>
      GraphDocumentSchema.safeParse(graph([], [], { width, height })).success;
    expect(ok(1, 1)).toBe(true);
    expect(ok(16384, 16384)).toBe(true);
    expect(ok(0, 10)).toBe(false);
    expect(ok(10, 16385)).toBe(false);
    expect(ok(10.5, 10)).toBe(false);
  });

  it("requires format, version 1 and rejects unknown keys", () => {
    expect(GraphDocumentSchema.safeParse({ ...graph([], []), format: "other" }).success).toBe(false);
    expect(GraphDocumentSchema.safeParse({ ...graph([], []), version: 2 }).success).toBe(false);
    expect(GraphDocumentSchema.safeParse({ ...graph([], []), extra: true }).success).toBe(false);
    const { edges: _edges, ...noEdges } = graph([], []);
    expect(GraphDocumentSchema.safeParse(noEdges).success).toBe(false);
  });
});

describe("port types and diagnostics", () => {
  it("has exactly the five port types", () => {
    expect(PortTypeSchema.options).toEqual(["rgba", "mask", "scalar", "vec2", "palette"]);
    expect(PortTypeSchema.options.filter(isTextureType)).toEqual(["rgba", "mask"]);
    expect(PortTypeSchema.options.filter(isValueType)).toEqual(["scalar", "vec2", "palette"]);
  });

  it("has exactly the documented diagnostic codes", () => {
    expect([...DIAGNOSTIC_CODES]).toEqual([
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
    ]);
    expect(DiagnosticCodeSchema.options).toEqual([...DIAGNOSTIC_CODES]);
    expect(severityOf("W_UNREACHABLE")).toBe("warning");
    expect(DIAGNOSTIC_CODES.filter((c) => c !== "W_UNREACHABLE").map(severityOf)).toEqual(
      Array(DIAGNOSTIC_CODES.length - 1).fill("error"),
    );
  });
});

describe("color conversion", () => {
  it("decodes sRGB to linear light with the piecewise transfer function", () => {
    expect(srgbToLinear(0)).toBe(0);
    expect(srgbToLinear(1)).toBe(1);
    expect(srgbToLinear(0.04045)).toBeCloseTo(0.04045 / 12.92, 12);
    expect(srgbToLinear(0.5)).toBeCloseTo(0.214041, 6);
  });

  it("converts #RRGGBB to linear [r, g, b, 1]", () => {
    const red = hexToLinearRgba("#FF3B1D");
    expect(red[0]).toBe(1);
    expect(red[1]).toBeCloseTo(0.044, 3);
    expect(red[2]).toBeCloseTo(0.012, 3);
    expect(red[3]).toBe(1);
    const blue = hexToLinearRgba("#1e40ff");
    expect(blue[0]).toBeCloseTo(0.013, 3);
    expect(blue[1]).toBeCloseTo(0.051, 3);
    expect(blue[2]).toBe(1);
    expect(hexToLinearRgba("#000000")).toEqual([0, 0, 0, 1]);
    expect(hexToLinearRgba("#FFFFFF")).toEqual([1, 1, 1, 1]);
    // 10/255 is below the 0.04045 knee, so it takes the linear segment.
    expect(hexToLinearRgba("#0A0A0A")[0]).toBeCloseTo(10 / 255 / 12.92, 12);
  });

  it("throws on malformed colors (programmer error, not user input)", () => {
    expect(() => hexToLinearRgba("red")).toThrow();
    expect(() => hexToLinearRgba("#FFF")).toThrow();
  });
});

describe("offsetRadius", () => {
  it("is max(|dx|, |dy|) for integer offsets", () => {
    expect(offsetRadius([2, -1])).toBe(2);
    expect(offsetRadius([0, 0])).toBe(0);
    expect(offsetRadius([-3, 1])).toBe(3);
  });

  it("rounds up and adds one for fractional offsets", () => {
    expect(offsetRadius([1.5, 0])).toBe(3);
    expect(offsetRadius([0.25, -0.5])).toBe(2);
  });
});

describe("NODE_REGISTRY", () => {
  it("contains every documented built-in node type", () => {
    expect([...NODE_REGISTRY.keys()].sort()).toEqual(
      [
        "AMHalftone",
        "DotGain",
        "ImageSource",
        "InkLayer",
        "MaskToGray",
        "OUTPUT",
        "PaperStock",
        "RisoMisregister",
        "ScalarValue",
        "SpotPalette",
        "SpotSeparation",
        "Vec2Value",
      ].sort(),
    );
    expect(BUILTIN_NODES).toHaveLength(NODE_REGISTRY.size);
  });

  it("puts exactly the value nodes on the CPU (kernel: null)", () => {
    const cpu = [...NODE_REGISTRY.values()].filter(isValueNode).map((d) => d.type).sort();
    expect(cpu).toEqual(["ScalarValue", "SpotPalette", "Vec2Value"]);
    for (const def of NODE_REGISTRY.values()) {
      const outputs = Object.values(def.outputs);
      if (isValueNode(def)) {
        expect(outputs.every((p) => isValueType(p.type))).toBe(true);
        expect(Object.values(def.inputs).every((p) => isValueType(p.type))).toBe(true);
      } else {
        expect(def.kernel).toMatch(/^[a-z_]+@\d+$/);
      }
    }
  });

  it("declares the ports used by the worked example", () => {
    const sep = NODE_REGISTRY.get("SpotSeparation");
    expect(sep?.inputs).toEqual({ image: { type: "rgba", required: true }, palette: { type: "palette", required: true } });
    expect(sep?.outputs).toEqual({ out: { type: "mask" } });
    expect(NODE_REGISTRY.get("InkLayer")?.inputs).toEqual({
      base: { type: "rgba", required: true },
      coverage: { type: "mask", required: true },
      palette: { type: "palette", required: true },
    });
    expect(NODE_REGISTRY.get(OUTPUT_NODE_TYPE)?.inputs).toEqual({ in: { type: "rgba", required: true } });
    expect(NODE_REGISTRY.get(OUTPUT_NODE_TYPE)?.outputs).toEqual({});
  });

  it("uses strict param schemas", () => {
    const halftone = NODE_REGISTRY.get("AMHalftone");
    expect(halftone?.params.safeParse({ lpi: 85, angleDeg: 15, dpi: 600 }).success).toBe(true);
    expect(halftone?.params.safeParse({ lpi: 85, angleDeg: 15, dpi: 600, extra: 1 }).success).toBe(false);
    expect(halftone?.params.safeParse({}).data).toEqual({ lpi: 85, angleDeg: 45, dpi: 600 });
  });

  it("computes radius from params", () => {
    expect(NODE_REGISTRY.get("RisoMisregister")?.radius({ offsetPx: [2, -1] })).toBe(2);
    expect(NODE_REGISTRY.get("DotGain")?.radius({ amount: 0.1, iterations: 3 })).toBe(3);
    expect(NODE_REGISTRY.get("AMHalftone")?.radius({ lpi: 85, angleDeg: 15, dpi: 600 })).toBe(0);
  });
});

describe("createRegistry invariants", () => {
  const mask = { type: "mask" } as const;

  it("rejects duplicate types", () => {
    const def = NODE_REGISTRY.get("MaskToGray");
    if (def === undefined) throw new Error("missing MaskToGray");
    expect(() => createRegistry([def, def])).toThrow(/duplicate node type/);
  });

  it("rejects value nodes with texture ports or no evaluate()", () => {
    const textureIn = defineNode({
      type: "BadValue",
      kernel: null,
      inputs: { in: mask },
      outputs: { out: { type: "scalar" } },
      params: z.strictObject({}),
      evaluate: () => ({ out: 1 }),
    });
    expect(() => createRegistry([textureIn])).toThrow(/texture type/);
    const noEval = defineNode({
      type: "NoEval",
      kernel: null,
      outputs: { out: { type: "scalar" } },
      params: z.strictObject({}),
    });
    expect(() => createRegistry([noEval])).toThrow(/evaluate/);
  });

  it("rejects kernel nodes without exactly one texture output", () => {
    const twoOut = defineNode({
      type: "TwoOut",
      kernel: "two_out@1",
      outputs: { a: mask, b: mask },
      params: z.strictObject({}),
    });
    expect(() => createRegistry([twoOut])).toThrow(/exactly one texture output/);
  });

  it("requires optional value inputs to fall back on a same-named param", () => {
    const orphan = defineNode({
      type: "Orphan",
      kernel: "orphan@1",
      inputs: { in: { type: "mask", required: true }, gain: { type: "scalar" } },
      outputs: { out: mask },
      params: z.strictObject({}),
    });
    expect(() => createRegistry([orphan])).toThrow(/same name/);
  });
});

describe("ExecutionPlanSchema", () => {
  it("accepts the documented pass shape", () => {
    const plan = {
      format: "inkplan",
      version: 1,
      canvas: { width: 2048, height: 2048 },
      passes: [
        {
          node: "sep_red",
          kernel: "spot_separation@1",
          inputs: { image: "src" },
          uniforms: {
            u_inkIndex: 0,
            u_palette: [
              [1.0, 0.044, 0.012, 1.0],
              [0.013, 0.051, 1.0, 1.0],
            ],
            u_paletteCount: 2,
          },
          output: { type: "mask", format: "R8" },
          radius: 0,
          key: "c41e9a07d2b35f18",
        },
      ],
    };
    expect(ExecutionPlanSchema.safeParse(plan).success).toBe(true);
    expect(ExecutionPlanSchema.safeParse({ ...plan, format: "inkgraph" }).success).toBe(false);
  });
});
