/**
 * Zod schemas and types for the INKGRAPH IR (`*.inkgraph.json`), the
 * diagnostics the compiler reports, and the execution plan (`inkplan`) it
 * emits. Spec: docs/architecture.md, sections 1, 2.2 and 3.4.
 */
import { z } from "zod";

// ---------------------------------------------------------------------------
// Identifiers and edge endpoints
// ---------------------------------------------------------------------------

/** Node ids: lowercase, start with a letter, no `.` (section 1.1). */
export const NODE_ID_PATTERN = /^[a-z][a-z0-9_]*$/;

/** Port names as declared by the registry, e.g. `out`, `palette`, `offsetPx`. */
export const PORT_NAME_PATTERN = /^[A-Za-z][A-Za-z0-9_]*$/;

/** An edge endpoint: `"<node>.<port>"`. */
export const ENDPOINT_PATTERN = /^([a-z][a-z0-9_]*)\.([A-Za-z][A-Za-z0-9_]*)$/;

export interface Endpoint {
  readonly node: string;
  readonly port: string;
}

/**
 * Parse a `"node.port"` reference. Returns `null` if the string is not a
 * well-formed endpoint. Node ids cannot contain `.`, so the split is never
 * ambiguous.
 */
export function parseEndpoint(ref: string): Endpoint | null {
  const match = ENDPOINT_PATTERN.exec(ref);
  if (match === null) return null;
  const [, node, port] = match;
  if (node === undefined || port === undefined) return null;
  return { node, port };
}

/** Format an endpoint back into its `"node.port"` form. */
export function formatEndpoint(node: string, port: string): string {
  return `${node}.${port}`;
}

// ---------------------------------------------------------------------------
// Port types (section 2)
// ---------------------------------------------------------------------------

export const PortTypeSchema = z.enum(["rgba", "mask", "scalar", "vec2", "palette"]);
export type PortType = z.infer<typeof PortTypeSchema>;

export const TEXTURE_PORT_TYPES = ["rgba", "mask"] as const satisfies readonly PortType[];
export const VALUE_PORT_TYPES = ["scalar", "vec2", "palette"] as const satisfies readonly PortType[];

export type TexturePortType = (typeof TEXTURE_PORT_TYPES)[number];
export type ValuePortType = (typeof VALUE_PORT_TYPES)[number];

export function isTextureType(type: PortType): type is TexturePortType {
  return type === "rgba" || type === "mask";
}

export function isValueType(type: PortType): type is ValuePortType {
  return !isTextureType(type);
}

/** GPU storage format for each texture port type (section 2). */
export const TEXTURE_FORMATS = {
  rgba: "RGBA16F",
  mask: "R8",
} as const satisfies Record<TexturePortType, string>;

export type TextureFormat = (typeof TEXTURE_FORMATS)[TexturePortType];

/** Maximum number of inks in a `palette` value (`vec4 u_palette[8]`). */
export const MAX_PALETTE_INKS = 8;

// ---------------------------------------------------------------------------
// Graph IR (section 1)
// ---------------------------------------------------------------------------

export const IR_FORMAT = "inkgraph";
export const IR_VERSION = 1;
export const MAX_CANVAS_SIZE = 16384;

const CanvasDimension = z.int().min(1).max(MAX_CANVAS_SIZE);

export const CanvasSchema = z.strictObject({
  width: CanvasDimension,
  height: CanvasDimension,
});
export type Canvas = z.infer<typeof CanvasSchema>;

export const NodeIdSchema = z
  .string()
  .regex(NODE_ID_PATTERN, { message: "node id must match ^[a-z][a-z0-9_]*$" });

export const EndpointSchema = z
  .string()
  .regex(ENDPOINT_PATTERN, { message: 'endpoint must be "<node>.<port>"' });

export const GraphNodeSchema = z.strictObject({
  id: NodeIdSchema,
  type: z.string().min(1),
  /** Structurally any object; validated per node type in the compiler (E_PARAM). */
  params: z.record(z.string(), z.unknown()),
});
export type GraphNode = z.infer<typeof GraphNodeSchema>;

export const GraphEdgeSchema = z.strictObject({
  from: EndpointSchema,
  to: EndpointSchema,
});
export type GraphEdge = z.infer<typeof GraphEdgeSchema>;

export const GraphDocumentSchema = z.strictObject({
  format: z.literal(IR_FORMAT),
  version: z.literal(IR_VERSION, { message: `unsupported IR version (this reader knows version ${IR_VERSION})` }),
  canvas: CanvasSchema,
  nodes: z.array(GraphNodeSchema),
  edges: z.array(GraphEdgeSchema),
});
export type GraphDocument = z.infer<typeof GraphDocumentSchema>;

// ---------------------------------------------------------------------------
// Diagnostics (section 2.2)
// ---------------------------------------------------------------------------

export const DiagnosticSeveritySchema = z.enum(["error", "warning"]);
export type DiagnosticSeverity = z.infer<typeof DiagnosticSeveritySchema>;

export const DIAGNOSTIC_CODES = [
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
] as const;

export const DiagnosticCodeSchema = z.enum(DIAGNOSTIC_CODES);
export type DiagnosticCode = z.infer<typeof DiagnosticCodeSchema>;

export const DiagnosticSchema = z.strictObject({
  code: DiagnosticCodeSchema,
  severity: DiagnosticSeveritySchema,
  message: z.string(),
  /** Node ids the studio should outline. */
  nodes: z.array(z.string()),
  /** `"node.port"` references involved (for E_CYCLE: the cycle path in order). */
  ports: z.array(z.string()),
});
export type Diagnostic = z.infer<typeof DiagnosticSchema>;

export function severityOf(code: DiagnosticCode): DiagnosticSeverity {
  return code.startsWith("W_") ? "warning" : "error";
}

// ---------------------------------------------------------------------------
// Execution plan (section 3.4)
// ---------------------------------------------------------------------------

export const PLAN_FORMAT = "inkplan";
export const PLAN_VERSION = 1;

/** A uniform is a float/int, a vector, or an array of vectors (palette). */
export const UniformValueSchema = z.union([
  z.number(),
  z.array(z.number()),
  z.array(z.array(z.number())),
]);
export type UniformValue = z.infer<typeof UniformValueSchema>;

export const PassOutputSchema = z.strictObject({
  type: z.enum(TEXTURE_PORT_TYPES),
  format: z.enum([TEXTURE_FORMATS.rgba, TEXTURE_FORMATS.mask]),
});
export type PassOutput = z.infer<typeof PassOutputSchema>;

export const ExecutionPassSchema = z.strictObject({
  /** Node id this pass renders. */
  node: NodeIdSchema,
  /** Kernel id in `shader-lib`, e.g. `"am_halftone@1"`. */
  kernel: z.string().min(1),
  /** Texture input port -> id of the earlier pass that produces it. */
  inputs: z.record(z.string(), NodeIdSchema),
  /** External resources the runtime loads (e.g. ImageSource's `uri`). Only present when non-empty. */
  resources: z.record(z.string(), z.string()).optional(),
  /** Uniform name -> value, with value-typed inputs already folded in. */
  uniforms: z.record(z.string(), UniformValueSchema),
  output: PassOutputSchema,
  /** Sampling radius r_node in output pixels; `null` means unbounded (evaluate full-frame). */
  radius: z.int().nonnegative().nullable(),
  /**
   * 64-bit Merkle content key as 16 lowercase hex digits (section 4.1).
   * `compileGraph` always fills it in; `null` is still accepted so plans
   * written before Day 2 keep validating.
   */
  key: z.string().regex(/^[0-9a-f]{16}$/).nullable(),
  /**
   * Required output margin m_out in pixels (section 4.2): how far beyond a
   * tile's interior this pass must render. `null` when `fullFrame` is true.
   * Optional for plans written before Day 2; `compileGraph` always emits it.
   */
  margin: z.int().nonnegative().nullable().optional(),
  /** Evaluate this pass over the whole canvas instead of per tile (unbounded radius, or upstream of one). */
  fullFrame: z.boolean().optional(),
});
export type ExecutionPass = z.infer<typeof ExecutionPassSchema>;

export const ExecutionPlanSchema = z.strictObject({
  format: z.literal(PLAN_FORMAT),
  version: z.literal(PLAN_VERSION),
  canvas: CanvasSchema,
  passes: z.array(ExecutionPassSchema),
});
export type ExecutionPlan = z.infer<typeof ExecutionPlanSchema>;
