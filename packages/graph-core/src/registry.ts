/**
 * Node registry: the structural facts about every node type (ports, port
 * types, param schema, kernel id, sampling radius). The IR only stores
 * instance data (id, type, params); everything else comes from here, so a
 * graph file can never contradict the code that runs it (section 1.2).
 *
 * Kernel ids name GLSL sources that will live in `packages/shader-lib`
 * (Day 2). Until then this module is the single source of node metadata.
 */
import { z } from "zod";
import {
  MAX_PALETTE_INKS,
  PORT_NAME_PATTERN,
  isTextureType,
  isValueType,
  type PortType,
  type UniformValue,
} from "./schema.js";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

export interface PortDef {
  readonly type: PortType;
  /** Required inputs must be connected (E_REQUIRED_INPUT_UNCONNECTED). Ignored on outputs. */
  readonly required?: boolean;
}

export type Vec2 = readonly [number, number];
/** Linear-light RGB plus opacity. */
export type Rgba = readonly [number, number, number, number];
export type PaletteValue = readonly Rgba[];

/** A CPU-side value carried by a `scalar`, `vec2` or `palette` port. */
export type PortValue = number | Vec2 | PaletteValue;

/** Validated params, with any connected `scalar`/`vec2` inputs already folded in. */
export type ResolvedParams = Readonly<Record<string, unknown>>;

/** Values arriving on connected value-typed input ports, keyed by port name. */
export type ValueInputs = Readonly<Record<string, PortValue>>;

/** The registry's erased view of a node type. Build one with {@link defineNode}. */
export interface NodeDef {
  readonly type: string;
  /** Kernel id such as `"am_halftone@1"`; `null` for CPU-evaluated value nodes. */
  readonly kernel: string | null;
  readonly inputs: Readonly<Record<string, PortDef>>;
  readonly outputs: Readonly<Record<string, PortDef>>;
  /** Strict param schema: unknown keys, wrong types and out-of-range values are E_PARAM. */
  readonly params: z.ZodType<Record<string, unknown>>;
  /** Param names declared by `params` (used to fold unconnected scalar/vec2 inputs). */
  readonly paramNames: readonly string[];
  /** r_node: max distance in output pixels between an output pixel and any input pixel it reads. */
  readonly radius: (params: ResolvedParams) => number;
  /** Uniforms for the kernel. Keys are sorted by the compiler. */
  readonly uniforms: (params: ResolvedParams, values: ValueInputs) => Record<string, UniformValue>;
  /** External resources (e.g. an image URI) the runtime must load for this pass. */
  readonly resources?: (params: ResolvedParams) => Record<string, string>;
  /** Cross-checks that need value inputs (e.g. an ink index against the palette length). */
  readonly validate?: (params: ResolvedParams, values: ValueInputs) => readonly string[];
  /** Value nodes only: compute output port values on the CPU. */
  readonly evaluate?: (params: ResolvedParams, values: ValueInputs) => Readonly<Record<string, PortValue>>;
}

/** Types available to the per-node callbacks in {@link defineNode}. */
interface NodeSpec<S extends z.ZodObject> {
  readonly type: string;
  readonly kernel: string | null;
  readonly inputs?: Readonly<Record<string, PortDef>>;
  readonly outputs: Readonly<Record<string, PortDef>>;
  readonly params: S;
  readonly radius?: (params: z.output<S>) => number;
  readonly uniforms?: (params: z.output<S>, values: ValueInputs) => Record<string, UniformValue>;
  readonly resources?: (params: z.output<S>) => Record<string, string>;
  readonly validate?: (params: z.output<S>, values: ValueInputs) => readonly string[];
  readonly evaluate?: (params: z.output<S>, values: ValueInputs) => Readonly<Record<string, PortValue>>;
}

export type NodeRegistry = ReadonlyMap<string, NodeDef>;

/** The single sink node every graph must contain exactly once. */
export const OUTPUT_NODE_TYPE = "OUTPUT";

// ---------------------------------------------------------------------------
// Color helpers
// ---------------------------------------------------------------------------

export const HEX_COLOR_PATTERN = /^#[0-9A-Fa-f]{6}$/;

const HexColor = z.string().regex(HEX_COLOR_PATTERN, { message: "expected a color as #RRGGBB" });

/** sRGB transfer function, decoded: one 8-bit-derived channel in [0, 1] to linear light. */
export function srgbToLinear(c: number): number {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

/** `#RRGGBB` (sRGB) to linear-light `[r, g, b, 1.0]`. */
export function hexToLinearRgba(hex: string): Rgba {
  if (!HEX_COLOR_PATTERN.test(hex)) {
    throw new Error(`hexToLinearRgba: not a #RRGGBB color: ${JSON.stringify(hex)}`);
  }
  const channel = (offset: number): number => srgbToLinear(Number.parseInt(hex.slice(offset, offset + 2), 16) / 255);
  return [channel(1), channel(3), channel(5), 1.0];
}

// ---------------------------------------------------------------------------
// Uniform encoding
// ---------------------------------------------------------------------------

function isNumberArray(v: unknown): v is readonly number[] {
  return Array.isArray(v) && v.every((x) => typeof x === "number");
}

function isPalette(v: unknown): v is PaletteValue {
  return Array.isArray(v) && v.every(isNumberArray);
}

/**
 * Default uniform encoding: every numeric param becomes `u_<name>`, every
 * numeric-tuple param becomes a vector uniform, and every connected value
 * input that is not also a param is encoded the same way. A palette becomes
 * `u_<name>` (array of vec4) plus `u_<name>Count`. Non-numeric params (strings,
 * booleans) are not uniforms; nodes that need them supply their own encoder.
 */
export function defaultUniforms(params: ResolvedParams, values: ValueInputs): Record<string, UniformValue> {
  const out: Record<string, UniformValue> = {};
  const encode = (name: string, v: unknown): void => {
    if (typeof v === "number") out[`u_${name}`] = v;
    else if (isNumberArray(v)) out[`u_${name}`] = [...v];
    else if (isPalette(v)) {
      out[`u_${name}`] = v.map((ink) => [...ink]);
      out[`u_${name}Count`] = v.length;
    }
  };
  for (const [name, v] of Object.entries(params)) encode(name, v);
  for (const [name, v] of Object.entries(values)) {
    if (!Object.hasOwn(params, name)) encode(name, v);
  }
  return out;
}

// ---------------------------------------------------------------------------
// defineNode / createRegistry
// ---------------------------------------------------------------------------

/**
 * Declare a node type with param-typed callbacks, then erase it to a
 * {@link NodeDef}. The compiler only ever calls the callbacks with params that
 * passed `spec.params`, so the erasure is sound.
 */
export function defineNode<S extends z.ZodObject>(spec: NodeSpec<S>): NodeDef {
  type Erased<F> = F extends (p: z.output<S>, ...rest: infer R) => infer T ? (p: ResolvedParams, ...rest: R) => T : never;
  const erase = <F>(f: F): Erased<F> => f as unknown as Erased<F>;

  const def: {
    -readonly [K in keyof NodeDef]: NodeDef[K];
  } = {
    type: spec.type,
    kernel: spec.kernel,
    inputs: spec.inputs ?? {},
    outputs: spec.outputs,
    params: spec.params as unknown as z.ZodType<Record<string, unknown>>,
    paramNames: Object.keys(spec.params.shape).sort(),
    radius: spec.radius === undefined ? () => 0 : erase(spec.radius),
    uniforms: spec.uniforms === undefined ? defaultUniforms : erase(spec.uniforms),
  };
  if (spec.resources !== undefined) def.resources = erase(spec.resources);
  if (spec.validate !== undefined) def.validate = erase(spec.validate);
  if (spec.evaluate !== undefined) def.evaluate = erase(spec.evaluate);
  return def;
}

/** True for CPU-evaluated value nodes (section 2.1). */
export function isValueNode(def: NodeDef): boolean {
  return def.kernel === null;
}

/**
 * Check the registry invariants the compiler relies on. Violations are
 * programmer errors (the registry is code, not user input), so this throws.
 *
 * - Value nodes (`kernel: null`) have at least one output, only value-typed
 *   ports, and an `evaluate` function.
 * - Kernel nodes have exactly one texture-typed output, except `OUTPUT`,
 *   which has no outputs and a single required texture input `in`.
 * - A value-typed input is either required or has a param of the same name
 *   to fall back on when unconnected. Palette inputs must be required.
 */
export function validateNodeDef(def: NodeDef): void {
  const fail = (msg: string): never => {
    throw new Error(`node type ${def.type}: ${msg}`);
  };
  const inputs = Object.entries(def.inputs);
  const outputs = Object.entries(def.outputs);

  for (const [name] of [...inputs, ...outputs]) {
    if (!PORT_NAME_PATTERN.test(name)) fail(`invalid port name ${JSON.stringify(name)}`);
  }
  for (const [name] of inputs) {
    if (Object.hasOwn(def.outputs, name)) fail(`port ${name} is declared as both input and output`);
  }

  if (def.kernel === null) {
    if (outputs.length === 0) fail("value nodes must declare at least one output");
    for (const [name, port] of [...inputs, ...outputs]) {
      if (!isValueType(port.type)) fail(`value node port ${name} has texture type ${port.type}`);
    }
    if (def.evaluate === undefined) fail("value nodes must define evaluate()");
  } else {
    if (def.evaluate !== undefined) fail("kernel nodes must not define evaluate()");
    if (def.type === OUTPUT_NODE_TYPE) {
      if (outputs.length !== 0) fail("OUTPUT must not declare outputs");
      const sink = def.inputs["in"];
      if (inputs.length !== 1 || sink === undefined || !isTextureType(sink.type) || sink.required !== true) {
        fail("OUTPUT must declare exactly one required texture input named in");
      }
    } else {
      const [only] = outputs;
      if (outputs.length !== 1 || only === undefined || !isTextureType(only[1].type)) {
        fail("kernel nodes must declare exactly one texture output");
      }
    }
  }

  for (const [name, port] of inputs) {
    if (!isValueType(port.type) || port.required === true) continue;
    if (port.type === "palette") fail(`palette input ${name} must be required`);
    if (!def.paramNames.includes(name)) fail(`optional ${port.type} input ${name} needs a param of the same name`);
  }
}

/** Build a registry, validating every definition. Throws on invalid definitions. */
export function createRegistry(defs: readonly NodeDef[]): NodeRegistry {
  const map = new Map<string, NodeDef>();
  for (const def of defs) {
    if (map.has(def.type)) throw new Error(`duplicate node type ${def.type}`);
    validateNodeDef(def);
    map.set(def.type, def);
  }
  return map;
}

// ---------------------------------------------------------------------------
// Built-in nodes
// ---------------------------------------------------------------------------

const InkIndex = z.int().min(0).max(MAX_PALETTE_INKS - 1);
const Vec2Param = z.tuple([z.number(), z.number()]);

/** Ink-index-vs-palette check shared by SpotSeparation and InkLayer. */
function checkInkIndex(params: { inkIndex: number }, values: ValueInputs): string[] {
  const palette = values["palette"];
  if (!isPalette(palette)) return [];
  return params.inkIndex < palette.length
    ? []
    : [`inkIndex ${params.inkIndex} is out of range for a palette of ${palette.length} ink(s)`];
}

/**
 * Sampling radius of an offset read (section 4.2): `max(|dx|, |dy|)` for an
 * integer offset; a fractional offset is sampled bilinearly, so it rounds up
 * and adds one.
 */
export function offsetRadius([dx, dy]: Vec2): number {
  const m = Math.max(Math.abs(dx), Math.abs(dy));
  return Number.isInteger(dx) && Number.isInteger(dy) ? m : Math.ceil(m) + 1;
}

export const PaperStock = defineNode({
  type: "PaperStock",
  kernel: "paper_stock@1",
  outputs: { out: { type: "rgba" } },
  params: z.strictObject({
    tone: HexColor.default("#F3EFE6"),
    grain: z.number().min(0).max(1).default(0.25),
  }),
  uniforms: (p) => ({ u_grain: p.grain, u_tone: [...hexToLinearRgba(p.tone)] }),
});

export const ImageSource = defineNode({
  type: "ImageSource",
  kernel: "image_source@1",
  outputs: { out: { type: "rgba" } },
  params: z.strictObject({
    uri: z.string().min(1),
  }),
  uniforms: () => ({}),
  resources: (p) => ({ image: p.uri }),
});

export const SpotPalette = defineNode({
  type: "SpotPalette",
  kernel: null,
  outputs: { out: { type: "palette" } },
  params: z.strictObject({
    inks: z.array(HexColor).min(1).max(MAX_PALETTE_INKS),
  }),
  evaluate: (p) => ({ out: p.inks.map(hexToLinearRgba) }),
});

export const SpotSeparation = defineNode({
  type: "SpotSeparation",
  kernel: "spot_separation@1",
  inputs: {
    image: { type: "rgba", required: true },
    palette: { type: "palette", required: true },
  },
  outputs: { out: { type: "mask" } },
  params: z.strictObject({
    inkIndex: InkIndex,
  }),
  validate: checkInkIndex,
});

export const AMHalftone = defineNode({
  type: "AMHalftone",
  kernel: "am_halftone@1",
  inputs: { in: { type: "mask", required: true } },
  outputs: { out: { type: "mask" } },
  params: z
    .strictObject({
      lpi: z.number().gt(0).max(600).default(85),
      angleDeg: z.number().min(-360).max(360).default(45),
      dpi: z.int().min(72).max(4800).default(600),
    })
    .refine((p) => p.lpi * 2 <= p.dpi, {
      message: "lpi must be at most dpi / 2 (a halftone cell needs at least 2 device pixels)",
      path: ["lpi"],
    }),
});

export const RisoMisregister = defineNode({
  type: "RisoMisregister",
  kernel: "riso_misregister@1",
  inputs: {
    in: { type: "mask", required: true },
    offsetPx: { type: "vec2" },
  },
  outputs: { out: { type: "mask" } },
  params: z.strictObject({
    offsetPx: Vec2Param.default([0, 0]),
  }),
  radius: (p) => offsetRadius(p.offsetPx),
});

export const InkLayer = defineNode({
  type: "InkLayer",
  kernel: "ink_layer@1",
  inputs: {
    base: { type: "rgba", required: true },
    coverage: { type: "mask", required: true },
    palette: { type: "palette", required: true },
  },
  outputs: { out: { type: "rgba" } },
  params: z.strictObject({
    inkIndex: InkIndex,
  }),
  validate: checkInkIndex,
});

export const MaskToGray = defineNode({
  type: "MaskToGray",
  kernel: "mask_to_gray@1",
  inputs: { in: { type: "mask", required: true } },
  outputs: { out: { type: "rgba" } },
  params: z.strictObject({}),
});

export const DotGain = defineNode({
  type: "DotGain",
  kernel: "dot_gain@1",
  inputs: {
    in: { type: "mask", required: true },
    amount: { type: "scalar" },
  },
  outputs: { out: { type: "mask" } },
  params: z.strictObject({
    amount: z.number().min(0).max(1).default(0.15),
    /** Iterations of a 3x3 diffusion stencil (section 5.3); each reads 1px further. */
    iterations: z.int().min(1).max(16).default(2),
  }),
  radius: (p) => p.iterations,
});

export const ScalarValue = defineNode({
  type: "ScalarValue",
  kernel: null,
  outputs: { out: { type: "scalar" } },
  params: z.strictObject({
    value: z.number(),
  }),
  evaluate: (p) => ({ out: p.value }),
});

export const Vec2Value = defineNode({
  type: "Vec2Value",
  kernel: null,
  outputs: { out: { type: "vec2" } },
  params: z.strictObject({
    value: Vec2Param,
  }),
  evaluate: (p) => ({ out: [p.value[0], p.value[1]] }),
});

export const Output = defineNode({
  type: OUTPUT_NODE_TYPE,
  kernel: "output@1",
  inputs: { in: { type: "rgba", required: true } },
  outputs: {},
  params: z.strictObject({}),
});

export const BUILTIN_NODES: readonly NodeDef[] = [
  PaperStock,
  ImageSource,
  SpotPalette,
  SpotSeparation,
  AMHalftone,
  RisoMisregister,
  InkLayer,
  MaskToGray,
  DotGain,
  ScalarValue,
  Vec2Value,
  Output,
];

/** The default registry used by `compileGraph`. */
export const NODE_REGISTRY: NodeRegistry = createRegistry(BUILTIN_NODES);
