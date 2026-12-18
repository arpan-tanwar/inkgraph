/**
 * Kernel manifest: the metadata runtimes need to execute a kernel (which
 * file, which shared modules, how texture inputs bind to samplers, the GLSL
 * type of every uniform, and how the pass is scheduled).
 *
 * Kernel ids, port names and uniform names mirror
 * `packages/graph-core/src/registry.ts` exactly; graph-core decides *what*
 * uniforms a pass gets, this manifest says *how* to upload them (e.g.
 * `u_inkIndex` is an `int`, `u_dpi` is a `float`). This module is pure
 * TypeScript with no runtime APIs, so it is safe in browsers and in Node.
 *
 * File paths are relative to `packages/shader-lib/shaders/`.
 */

/** GLSL types a kernel uniform may have. */
export type GlslUniformType = "float" | "int" | "vec2" | "vec4";

/** Texture port types (architecture.md section 2). */
export type TexturePortType = "rgba" | "mask";

/**
 * What a kernel writes. `rgba` is RGBA16F premultiplied linear, `mask` is R8
 * coverage in `.r`, and `display` is the final RGBA8 sRGB-encoded image with
 * straight alpha (written only by `output@1`).
 */
export type KernelOutputType = TexturePortType | "display";

/** Names of the shared GLSL modules in `shaders/common/`. */
export type CommonModuleName = "preamble" | "color";

export interface CommonModuleMeta {
  readonly name: CommonModuleName;
  readonly file: string;
  /** Functions the module defines; used to check that kernels include what they call. */
  readonly provides: readonly string[];
}

export interface UniformMeta {
  /** Uniform name, e.g. `u_lpi`. Matches the key graph-core puts in the plan. */
  readonly name: string;
  readonly type: GlslUniformType;
  /** Set for array uniforms, e.g. `8` for `vec4 u_palette[8]`. */
  readonly arrayLength?: number;
}

/** A texture input port bound to a `sampler2D` uniform. */
export interface TextureInputMeta {
  /** Input port name in the node registry, e.g. `coverage`. */
  readonly port: string;
  /** Sampler uniform name, by convention `u_<port>`. */
  readonly sampler: string;
  readonly type: TexturePortType;
}

/** An external resource (from the plan's `resources`) bound to a sampler. */
export interface ResourceInputMeta {
  /** Resource key in the plan, e.g. `image`. */
  readonly resource: string;
  readonly sampler: string;
  /**
   * How the runtime uploads it: RGBA8, straight alpha, sRGB-encoded bytes,
   * top row first, no Y flip, no premultiply, no color-space conversion.
   */
  readonly encoding: "srgb8-straight";
}

export interface KernelMeta {
  /** `<name>@<version>`, as used in graph-core's registry and the plan. */
  readonly id: string;
  readonly name: string;
  readonly version: number;
  /** Kernel body path relative to `shaders/`. */
  readonly file: string;
  /** Shared modules prepended before the body, in assembly order. */
  readonly includes: readonly CommonModuleName[];
  /** Texture inputs, sorted by port name. */
  readonly inputs: readonly TextureInputMeta[];
  /** External resources, sorted by resource key. */
  readonly resources: readonly ResourceInputMeta[];
  /** Kernel-specific uniforms, sorted by name (runtime uniforms excluded). */
  readonly uniforms: readonly UniformMeta[];
  readonly outputType: KernelOutputType;
  /** True if one node executes as more than one draw. */
  readonly multiPass: boolean;
  /** True if the draws alternate between two textures (architecture.md 5.3). */
  readonly pingPong: boolean;
  /** For ping-pong kernels: the int uniform holding the iteration count. */
  readonly iterationsUniform?: string;
  /** True if the kernel is expensive enough that its output is worth caching (5.4). */
  readonly checkpointHint: boolean;
  /** True for kernels that graph-core's built-in registry references (Day 1). */
  readonly builtin: boolean;
  readonly description: string;
}

/** Uniforms the runtime sets on every pass (architecture.md 5.5). Declared in the preamble. */
export const RUNTIME_UNIFORMS: readonly UniformMeta[] = [
  { name: "u_canvasSize", type: "vec2" },
  { name: "u_tileOrigin", type: "vec2" },
  { name: "u_tileSize", type: "vec2" },
];

/** The single fragment output every kernel writes, declared in the preamble at location 0. */
export const FRAGMENT_OUTPUT = "fragColor";

/** Directory names under `shaders/`. */
export const SHADER_DIRS = { common: "common", kernels: "kernels" } as const;

/** The fullscreen-triangle vertex shader shared by every pass. */
export const FULLSCREEN_VERTEX_FILE = "common/fullscreen.vert.glsl";

/** Shared fragment modules, in the order the assembler emits them. */
export const COMMON_MODULES: readonly CommonModuleMeta[] = [
  {
    name: "preamble",
    file: "common/preamble.glsl",
    provides: [
      "inkCanvasCoord",
      "inkCanvasUv",
      "inkClampToCanvas",
      "inkHash01",
      "inkPixel",
      "inkValueNoise",
      "pcg2d",
      "pcgHash",
      "sampleCanvas",
      "sampleCanvasImage",
    ],
  },
  {
    name: "color",
    file: "common/color.glsl",
    provides: [
      "inkCbrt",
      "linearRgbToOklab",
      "linearToSrgb",
      "lumaRec709",
      "oklabToLinearRgb",
      "premultiply",
      "srgbToLinear",
      "unpremultiply",
    ],
  },
];

/** Max palette entries; mirrors `MAX_PALETTE_INKS` in graph-core and `vec4 u_palette[8]`. */
export const PALETTE_ARRAY_LENGTH = 8;

const PALETTE_UNIFORMS: readonly UniformMeta[] = [
  { name: "u_palette", type: "vec4", arrayLength: PALETTE_ARRAY_LENGTH },
  { name: "u_paletteCount", type: "int" },
];

interface KernelSpec {
  readonly name: string;
  readonly version: number;
  readonly includes: readonly CommonModuleName[];
  readonly inputs?: readonly TextureInputMeta[];
  readonly resources?: readonly ResourceInputMeta[];
  readonly uniforms?: readonly UniformMeta[];
  readonly outputType: KernelOutputType;
  readonly pingPong?: { readonly iterationsUniform: string };
  readonly checkpointHint?: boolean;
  readonly builtin: boolean;
  readonly description: string;
}

const byKey =
  <T>(key: (v: T) => string) =>
  (a: T, b: T): number => {
    const ka = key(a);
    const kb = key(b);
    return ka < kb ? -1 : ka > kb ? 1 : 0;
  };

function defineKernel(spec: KernelSpec): KernelMeta {
  const id = `${spec.name}@${spec.version}`;
  const meta: { -readonly [K in keyof KernelMeta]: KernelMeta[K] } = {
    id,
    name: spec.name,
    version: spec.version,
    file: `${SHADER_DIRS.kernels}/${id}.glsl`,
    includes: [...spec.includes],
    inputs: [...(spec.inputs ?? [])].sort(byKey((i) => i.port)),
    resources: [...(spec.resources ?? [])].sort(byKey((r) => r.resource)),
    uniforms: [...(spec.uniforms ?? [])].sort(byKey((u) => u.name)),
    outputType: spec.outputType,
    multiPass: spec.pingPong !== undefined,
    pingPong: spec.pingPong !== undefined,
    checkpointHint: spec.checkpointHint ?? false,
    builtin: spec.builtin,
    description: spec.description,
  };
  if (spec.pingPong !== undefined) meta.iterationsUniform = spec.pingPong.iterationsUniform;
  return meta;
}

const tex = (port: string, type: TexturePortType): TextureInputMeta => ({ port, sampler: `u_${port}`, type });

const KERNEL_SPECS: readonly KernelSpec[] = [
  // --- Built-in kernels referenced by graph-core's NODE_REGISTRY ---
  {
    name: "paper_stock",
    version: 1,
    includes: ["preamble"],
    uniforms: [
      { name: "u_tone", type: "vec4" },
      { name: "u_grain", type: "float" },
    ],
    outputType: "rgba",
    builtin: true,
    description: "Toned paper with PCG canvas-space fiber, tooth and formation grain.",
  },
  {
    name: "image_source",
    version: 1,
    includes: ["preamble", "color"],
    resources: [{ resource: "image", sampler: "u_source", encoding: "srgb8-straight" }],
    outputType: "rgba",
    builtin: true,
    description: "Decodes an sRGB image resource to premultiplied linear rgba, stretched to the canvas.",
  },
  {
    name: "spot_separation",
    version: 1,
    includes: ["preamble", "color"],
    inputs: [tex("image", "rgba")],
    uniforms: [...PALETTE_UNIFORMS, { name: "u_inkIndex", type: "int" }],
    outputType: "mask",
    builtin: true,
    description: "Perceptual OKLab tint-ramp separation of one spot ink into a coverage mask.",
  },
  {
    name: "am_halftone",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("in", "mask")],
    uniforms: [
      { name: "u_lpi", type: "float" },
      { name: "u_angleDeg", type: "float" },
      { name: "u_dpi", type: "float" },
    ],
    outputType: "mask",
    builtin: true,
    description: "Rotated, tone-exact AM round-dot screen anchored in canvas space.",
  },
  {
    name: "riso_misregister",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("in", "mask")],
    uniforms: [{ name: "u_offsetPx", type: "vec2" }],
    outputType: "mask",
    builtin: true,
    description: "Shifts a plate by a canvas-pixel offset with canvas-edge clamping.",
  },
  {
    name: "ink_layer",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("base", "rgba"), tex("coverage", "mask")],
    uniforms: [...PALETTE_UNIFORMS, { name: "u_inkIndex", type: "int" }],
    outputType: "rgba",
    builtin: true,
    description: "Multiply-overprints one translucent spot ink over the base in premultiplied linear space.",
  },
  {
    name: "mask_to_gray",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("in", "mask")],
    outputType: "rgba",
    builtin: true,
    description: "Previews coverage as black ink on white paper.",
  },
  {
    name: "dot_gain",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("in", "mask")],
    uniforms: [
      { name: "u_amount", type: "float" },
      { name: "u_iterations", type: "int" },
    ],
    outputType: "mask",
    pingPong: { iterationsUniform: "u_iterations" },
    checkpointHint: true,
    builtin: true,
    description: "One 3x3 ink-spread iteration; the runtime ping-pongs it u_iterations times.",
  },
  {
    name: "output",
    version: 1,
    includes: ["preamble", "color"],
    inputs: [tex("in", "rgba")],
    outputType: "display",
    checkpointHint: true,
    builtin: true,
    description: "Unpremultiplies and sRGB-encodes the final composite for display and export.",
  },
  // --- Day 2 print-FX kernels (studio nodes land on Days 2, 3 and 5) ---
  {
    name: "oklab_duotone",
    version: 1,
    includes: ["preamble", "color"],
    inputs: [tex("image", "rgba")],
    uniforms: [
      { name: "u_shadowColor", type: "vec4" },
      { name: "u_highlightColor", type: "vec4" },
      { name: "u_contrast", type: "float" },
    ],
    outputType: "rgba",
    builtin: false,
    description: "Maps OKLab lightness onto a two-color ramp interpolated in OKLab.",
  },
  {
    name: "ordered_dither",
    version: 1,
    includes: ["preamble"],
    inputs: [tex("in", "mask")],
    uniforms: [
      { name: "u_levels", type: "float" },
      { name: "u_matrixSize", type: "int" },
      { name: "u_spread", type: "float" },
    ],
    outputType: "mask",
    builtin: false,
    description: "Quantizes coverage with an exact 4x4 or 8x8 Bayer matrix in canvas pixel space.",
  },
  {
    name: "paper_grain_blend",
    version: 1,
    includes: ["preamble", "color"],
    inputs: [tex("in", "rgba")],
    uniforms: [
      { name: "u_amount", type: "float" },
      { name: "u_scale", type: "float" },
      { name: "u_seed", type: "int" },
    ],
    outputType: "rgba",
    builtin: false,
    description: "Overlays deterministic multi-octave PCG paper grain in sRGB-encoded space.",
  },
];

/** Every kernel shipped by shader-lib, sorted by id. */
export const KERNEL_MANIFEST: readonly KernelMeta[] = KERNEL_SPECS.map(defineKernel).sort(byKey((k) => k.id));

const KERNELS_BY_ID: ReadonlyMap<string, KernelMeta> = new Map(KERNEL_MANIFEST.map((k) => [k.id, k]));

/** Kernel ids graph-core's built-in registry references. */
export const BUILTIN_KERNEL_IDS: readonly string[] = KERNEL_MANIFEST.filter((k) => k.builtin).map((k) => k.id);

/** Look up a kernel by id; `undefined` if unknown. */
export function getKernelMeta(id: string): KernelMeta | undefined {
  return KERNELS_BY_ID.get(id);
}

/** Look up a common module by name. */
export function getCommonModule(name: CommonModuleName): CommonModuleMeta {
  const found = COMMON_MODULES.find((m) => m.name === name);
  if (found === undefined) throw new Error(`unknown common module ${name}`);
  return found;
}

/** Every shader file path the manifest references, sorted. */
export function allShaderFiles(): readonly string[] {
  const files = new Set<string>([FULLSCREEN_VERTEX_FILE]);
  for (const m of COMMON_MODULES) files.add(m.file);
  for (const k of KERNEL_MANIFEST) files.add(k.file);
  return [...files].sort();
}
