/**
 * Starter graphs and the Quick Patch Deck controls that edit them.
 *
 * Each preset is a complete `*.inkgraph.json` document (validated by
 * `tests/presets.test.ts` through `compileGraph`) plus the typed controls the
 * studio shows for it. A control writes one value to one or more
 * `node.param` targets; {@link applyControlUpdate} returns a new document and
 * never touches the old one. Preset documents are deep-frozen, so an
 * accidental in-place edit throws instead of corrupting a preset.
 *
 * Node ids follow one convention across presets (`paper`, `src`, `pal`,
 * `sep_<drum>`, `screen_<drum>`, `gain_<drum>`, `misreg_<drum>`,
 * `<drum>_layer`, `out`), so a control such as `screen_lpi` means the same
 * thing in every preset that exposes it.
 */
import type { GraphDocument, GraphNode } from "@inkgraph/graph-core";
import { DEFAULT_SAMPLE_PLATE_ID, PLATE_HEIGHT, PLATE_WIDTH, type SamplePlateInfo } from "./sample-plates";

// ---------------------------------------------------------------------------
// Plate URIs
// ---------------------------------------------------------------------------

/** URI scheme for procedurally generated sample plates (`ImageSource.uri`). */
export const PLATE_URI_SCHEME = "plate://";

export function plateUri(plateId: string): string {
  return `${PLATE_URI_SCHEME}${plateId}`;
}

/** The plate id in a `plate://` URI, or `null` for any other URI. */
export function plateIdFromUri(uri: string): string | null {
  return uri.startsWith(PLATE_URI_SCHEME) ? uri.slice(PLATE_URI_SCHEME.length) : null;
}

// ---------------------------------------------------------------------------
// Controls
// ---------------------------------------------------------------------------

/** One `node.param` a control writes. `index` addresses an element of an array param. */
export interface ControlTarget {
  readonly node: string;
  readonly param: string;
  readonly index?: number;
}

export type ControlGroup = "stock" | "ink" | "screen" | "press";

interface ControlBase {
  readonly id: ControlId;
  /** Switch label, e.g. `LPI`. */
  readonly label: string;
  readonly group: ControlGroup;
  /** One line of help naming the physical effect. */
  readonly hint: string;
  /** Every target present in a document is written; at least one must be present. */
  readonly targets: readonly ControlTarget[];
}

export interface NumberControl extends ControlBase {
  readonly kind: "number";
  readonly min: number;
  readonly max: number;
  readonly step: number;
  /** Values are rounded to integers (e.g. `dpi`, `iterations`). */
  readonly integer: boolean;
  readonly unit?: string;
}

export interface ColorControl extends ControlBase {
  readonly kind: "color";
}

export type PresetControl = NumberControl | ColorControl;

export type ControlValue = number | string;

export type ControlId =
  | "paper_tone"
  | "paper_grain"
  | "ink_a"
  | "ink_b"
  | "ink_k"
  | "screen_lpi"
  | "screen_dpi"
  | "angle_a"
  | "angle_b"
  | "angle_k"
  | "misreg_x"
  | "misreg_y"
  | "gain_amount"
  | "gain_iterations";

const ALL_SCREENS: readonly ControlTarget[] = [
  { node: "screen_red", param: "lpi" },
  { node: "screen_blue", param: "lpi" },
  { node: "screen_black", param: "lpi" },
];

/**
 * Every Quick Patch control. Ranges sit inside the registry's param schemas
 * (and keep `lpi <= dpi / 2` for every combination: lpi <= 150, dpi >= 300).
 */
export const CONTROL_LIBRARY: Readonly<Record<ControlId, PresetControl>> = deepFreeze({
  paper_tone: {
    id: "paper_tone",
    kind: "color",
    label: "PAPER",
    group: "stock",
    hint: "Stock color under every ink.",
    targets: [{ node: "paper", param: "tone" }],
  },
  paper_grain: {
    id: "paper_grain",
    kind: "number",
    label: "GRAIN",
    group: "stock",
    hint: "Fiber and tooth of the uncoated stock.",
    min: 0,
    max: 1,
    step: 0.01,
    integer: false,
    targets: [{ node: "paper", param: "grain" }],
  },
  ink_a: {
    id: "ink_a",
    kind: "color",
    label: "DRUM A",
    group: "ink",
    hint: "First spot ink, printed first.",
    targets: [{ node: "pal", param: "inks", index: 0 }],
  },
  ink_b: {
    id: "ink_b",
    kind: "color",
    label: "DRUM B",
    group: "ink",
    hint: "Second spot ink, overprinted on drum A.",
    targets: [{ node: "pal", param: "inks", index: 1 }],
  },
  ink_k: {
    id: "ink_k",
    kind: "color",
    label: "DRUM K",
    group: "ink",
    hint: "The single ink of a one-drum proof.",
    targets: [{ node: "pal", param: "inks", index: 0 }],
  },
  screen_lpi: {
    id: "screen_lpi",
    kind: "number",
    label: "LPI",
    group: "screen",
    hint: "Screen ruling: halftone lines per inch on every drum.",
    min: 20,
    max: 150,
    step: 1,
    integer: false,
    unit: "lpi",
    targets: ALL_SCREENS,
  },
  screen_dpi: {
    id: "screen_dpi",
    kind: "number",
    label: "DPI",
    group: "screen",
    hint: "Device resolution the screen is built on.",
    min: 300,
    max: 1200,
    step: 1,
    integer: true,
    unit: "dpi",
    targets: ALL_SCREENS.map((t) => ({ node: t.node, param: "dpi" })),
  },
  angle_a: {
    id: "angle_a",
    kind: "number",
    label: "ANGLE A",
    group: "screen",
    hint: "Screen angle of drum A.",
    min: -90,
    max: 90,
    step: 0.5,
    integer: false,
    unit: "°",
    targets: [{ node: "screen_red", param: "angleDeg" }],
  },
  angle_b: {
    id: "angle_b",
    kind: "number",
    label: "ANGLE B",
    group: "screen",
    hint: "Screen angle of drum B; 60° from drum A keeps moire quiet.",
    min: -90,
    max: 90,
    step: 0.5,
    integer: false,
    unit: "°",
    targets: [{ node: "screen_blue", param: "angleDeg" }],
  },
  angle_k: {
    id: "angle_k",
    kind: "number",
    label: "ANGLE K",
    group: "screen",
    hint: "Screen angle of the black drum; 45° hides the rosette best.",
    min: -90,
    max: 90,
    step: 0.5,
    integer: false,
    unit: "°",
    targets: [{ node: "screen_black", param: "angleDeg" }],
  },
  misreg_x: {
    id: "misreg_x",
    kind: "number",
    label: "REG X",
    group: "press",
    hint: "Horizontal misregistration of drum B, in canvas pixels.",
    min: -8,
    max: 8,
    step: 0.5,
    integer: false,
    unit: "px",
    targets: [{ node: "misreg_blue", param: "offsetPx", index: 0 }],
  },
  misreg_y: {
    id: "misreg_y",
    kind: "number",
    label: "REG Y",
    group: "press",
    hint: "Vertical misregistration of drum B, in canvas pixels.",
    min: -8,
    max: 8,
    step: 0.5,
    integer: false,
    unit: "px",
    targets: [{ node: "misreg_blue", param: "offsetPx", index: 1 }],
  },
  gain_amount: {
    id: "gain_amount",
    kind: "number",
    label: "GAIN",
    group: "press",
    hint: "How far wet ink spreads into the paper per diffusion pass.",
    min: 0,
    max: 1,
    step: 0.01,
    integer: false,
    targets: [
      { node: "gain_red", param: "amount" },
      { node: "gain_blue", param: "amount" },
      { node: "gain_black", param: "amount" },
    ],
  },
  gain_iterations: {
    id: "gain_iterations",
    kind: "number",
    label: "PASSES",
    group: "press",
    hint: "Dot gain diffusion passes (ping-pong draws); each reaches 1px further.",
    min: 1,
    max: 8,
    step: 1,
    integer: true,
    targets: [
      { node: "gain_red", param: "iterations" },
      { node: "gain_blue", param: "iterations" },
      { node: "gain_black", param: "iterations" },
    ],
  },
});

export function getControl(id: ControlId): PresetControl {
  return CONTROL_LIBRARY[id];
}

export function isControlId(value: string): value is ControlId {
  return Object.hasOwn(CONTROL_LIBRARY, value);
}

// ---------------------------------------------------------------------------
// Presets
// ---------------------------------------------------------------------------

export type PresetId = "riso_zine" | "riso_dot_gain" | "mono_halftone";

export interface Preset {
  readonly id: PresetId;
  /** Deck label, e.g. `01_RISO_ZINE`. */
  readonly label: string;
  readonly description: string;
  /** Deep-frozen; edit through {@link applyControlUpdate}. */
  readonly document: GraphDocument;
  /** Controls the Quick Patch Deck shows for this preset, in display order. */
  readonly controls: readonly PresetControl[];
}

type NodeSpec = readonly [id: string, type: string, params: Record<string, unknown>];
type EdgeSpec = readonly [from: string, to: string];

function graph(nodes: readonly NodeSpec[], edges: readonly EdgeSpec[]): GraphDocument {
  return {
    format: "inkgraph",
    version: 1,
    canvas: { width: PLATE_WIDTH, height: PLATE_HEIGHT },
    nodes: nodes.map(([id, type, params]) => ({ id, type, params })),
    edges: edges.map(([from, to]) => ({ from, to })),
  };
}

const PAPER_TONE = "#F3EFE6";
const SOURCE_URI = plateUri(DEFAULT_SAMPLE_PLATE_ID);

/**
 * Two-drum Risograph graph. With `dotGain`, each screened plate passes
 * through a `DotGain` diffusion node before it is inked.
 */
function twoColorRiso(dotGain?: { readonly amount: number; readonly iterations: number }): GraphDocument {
  const nodes: NodeSpec[] = [
    ["paper", "PaperStock", { tone: PAPER_TONE, grain: 0.35 }],
    ["src", "ImageSource", { uri: SOURCE_URI }],
    ["pal", "SpotPalette", { inks: ["#FF3B1D", "#1E40FF"] }],
    ["sep_red", "SpotSeparation", { inkIndex: 0 }],
    ["sep_blue", "SpotSeparation", { inkIndex: 1 }],
    ["screen_red", "AMHalftone", { lpi: 85, angleDeg: 15, dpi: 600 }],
    ["screen_blue", "AMHalftone", { lpi: 85, angleDeg: 75, dpi: 600 }],
    ["misreg_blue", "RisoMisregister", { offsetPx: [2, -1] }],
    ["red_layer", "InkLayer", { inkIndex: 0 }],
    ["blue_layer", "InkLayer", { inkIndex: 1 }],
    ["out", "OUTPUT", {}],
  ];
  const edges: EdgeSpec[] = [
    ["src.out", "sep_red.image"],
    ["pal.out", "sep_red.palette"],
    ["src.out", "sep_blue.image"],
    ["pal.out", "sep_blue.palette"],
    ["sep_red.out", "screen_red.in"],
    ["sep_blue.out", "screen_blue.in"],
    ["paper.out", "red_layer.base"],
    ["pal.out", "red_layer.palette"],
    ["red_layer.out", "blue_layer.base"],
    ["misreg_blue.out", "blue_layer.coverage"],
    ["pal.out", "blue_layer.palette"],
    ["blue_layer.out", "out.in"],
  ];
  if (dotGain === undefined) {
    edges.push(["screen_red.out", "red_layer.coverage"], ["screen_blue.out", "misreg_blue.in"]);
  } else {
    nodes.push(
      ["gain_red", "DotGain", { amount: dotGain.amount, iterations: dotGain.iterations }],
      ["gain_blue", "DotGain", { amount: dotGain.amount, iterations: dotGain.iterations }],
    );
    edges.push(
      ["screen_red.out", "gain_red.in"],
      ["gain_red.out", "red_layer.coverage"],
      ["screen_blue.out", "gain_blue.in"],
      ["gain_blue.out", "misreg_blue.in"],
    );
  }
  return graph(nodes, edges);
}

function monoHalftone(): GraphDocument {
  return graph(
    [
      ["paper", "PaperStock", { tone: PAPER_TONE, grain: 0.3 }],
      ["src", "ImageSource", { uri: SOURCE_URI }],
      ["pal", "SpotPalette", { inks: ["#111111"] }],
      ["sep_black", "SpotSeparation", { inkIndex: 0 }],
      ["screen_black", "AMHalftone", { lpi: 65, angleDeg: 45, dpi: 600 }],
      ["black_layer", "InkLayer", { inkIndex: 0 }],
      ["out", "OUTPUT", {}],
    ],
    [
      ["src.out", "sep_black.image"],
      ["pal.out", "sep_black.palette"],
      ["sep_black.out", "screen_black.in"],
      ["paper.out", "black_layer.base"],
      ["screen_black.out", "black_layer.coverage"],
      ["pal.out", "black_layer.palette"],
      ["black_layer.out", "out.in"],
    ],
  );
}

const controls = (...ids: readonly ControlId[]): readonly PresetControl[] => ids.map(getControl);

export const PRESETS: readonly Preset[] = deepFreeze([
  {
    id: "riso_zine",
    label: "01_RISO_ZINE",
    description:
      "Two-drum Risograph: fluoro red and cobalt spot inks screened at 15° and 75°, 85 lpi on a 600 dpi drum, cobalt drum misregistered (2, -1) px on warm archival stock.",
    document: twoColorRiso(),
    controls: controls("ink_a", "ink_b", "screen_lpi", "angle_a", "angle_b", "misreg_x", "misreg_y", "paper_tone", "paper_grain"),
  },
  {
    id: "riso_dot_gain",
    label: "02_RISO_DOT_GAIN",
    description:
      "The zine print with wet-ink dot gain: each screened drum spreads through two ping-pong diffusion passes (amount 0.22) before it is inked.",
    document: twoColorRiso({ amount: 0.22, iterations: 2 }),
    controls: controls("ink_a", "ink_b", "gain_amount", "gain_iterations", "screen_lpi", "misreg_x", "misreg_y", "paper_tone"),
  },
  {
    id: "mono_halftone",
    label: "03_MONO_HALFTONE",
    description: "Single-drum proof: #111111 ink on a 45° AM round-dot screen at 65 lpi, warm uncoated stock.",
    document: monoHalftone(),
    controls: controls("ink_k", "screen_lpi", "screen_dpi", "angle_k", "paper_tone", "paper_grain"),
  },
]);

export const PRESET_IDS: readonly PresetId[] = PRESETS.map((p) => p.id);

export const DEFAULT_PRESET_ID: PresetId = "riso_zine";

export function getPreset(id: PresetId): Preset {
  const preset = PRESETS.find((p) => p.id === id);
  if (preset === undefined) throw new Error(`unknown preset ${id}`);
  return preset;
}

// ---------------------------------------------------------------------------
// Reading and writing control values
// ---------------------------------------------------------------------------

const HEX_COLOR = /^#[0-9A-Fa-f]{6}$/;

function findNode(doc: GraphDocument, id: string): GraphNode | undefined {
  return doc.nodes.find((n) => n.id === id);
}

function readTarget(doc: GraphDocument, target: ControlTarget): unknown {
  const node = findNode(doc, target.node);
  if (node === undefined || !Object.hasOwn(node.params, target.param)) return undefined;
  const value = node.params[target.param];
  if (target.index === undefined) return value;
  return Array.isArray(value) ? (value as readonly unknown[])[target.index] : undefined;
}

/** Targets of `control` that exist in `doc` (node present, param present, index in range). */
export function presentTargets(doc: GraphDocument, control: PresetControl): readonly ControlTarget[] {
  return control.targets.filter((t) => readTarget(doc, t) !== undefined);
}

/** True if `control` has at least one target in `doc`. */
export function controlApplies(doc: GraphDocument, control: PresetControl): boolean {
  return presentTargets(doc, control).length > 0;
}

/** The control's current value: the value at its first present target. */
export function getControlValue(doc: GraphDocument, controlId: ControlId): ControlValue {
  const control = getControl(controlId);
  const [first] = presentTargets(doc, control);
  if (first === undefined) throw new Error(`control ${controlId} does not apply to this document`);
  const value = readTarget(doc, first);
  if (control.kind === "number" ? typeof value !== "number" : typeof value !== "string") {
    throw new TypeError(`control ${controlId}: ${first.node}.${first.param} holds ${JSON.stringify(value)}`);
  }
  return value as ControlValue;
}

/**
 * Normalize a raw UI value for `control`: numbers are clamped to the range
 * and rounded to integers where required; colors must be `#RRGGBB` and come
 * back uppercase. Throws on a value of the wrong kind or a non-finite number.
 */
export function normalizeControlValue(control: PresetControl, value: ControlValue): ControlValue {
  if (control.kind === "number") {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new TypeError(`control ${control.id} expects a finite number, got ${JSON.stringify(value)}`);
    }
    const clamped = Math.min(control.max, Math.max(control.min, value));
    return control.integer ? Math.round(clamped) : clamped;
  }
  if (typeof value !== "string" || !HEX_COLOR.test(value)) {
    throw new TypeError(`control ${control.id} expects a #RRGGBB color, got ${JSON.stringify(value)}`);
  }
  return value.toUpperCase();
}

/**
 * Return a new document with `controlId` set to `value` on every target the
 * document contains. `doc` is never mutated: only the edited nodes (and the
 * arrays holding edited elements) are copied; untouched nodes are shared.
 * If the normalized value already matches every target, `doc` itself is
 * returned, so reference equality means "nothing changed".
 *
 * Throws if the control has no target in `doc` or the value is the wrong kind.
 */
export function applyControlUpdate(doc: GraphDocument, controlId: ControlId, value: ControlValue): GraphDocument {
  const control = getControl(controlId);
  const targets = presentTargets(doc, control);
  if (targets.length === 0) throw new Error(`control ${controlId} does not apply to this document`);
  const next = normalizeControlValue(control, value);
  if (targets.every((t) => readTarget(doc, t) === next)) return doc;

  const byNode = new Map<string, ControlTarget[]>();
  for (const t of targets) byNode.set(t.node, [...(byNode.get(t.node) ?? []), t]);

  const nodes = doc.nodes.map((node) => {
    const edits = byNode.get(node.id);
    if (edits === undefined) return node;
    const params: Record<string, unknown> = { ...node.params };
    for (const t of edits) {
      if (t.index === undefined) {
        params[t.param] = next;
      } else {
        const arr = [...(params[t.param] as readonly unknown[])];
        arr[t.index] = next;
        params[t.param] = arr;
      }
    }
    return { ...node, params };
  });
  return { ...doc, nodes };
}

/**
 * Point the document's `ImageSource` nodes at a sample plate and size the
 * canvas to it. Returns a new document; `doc` is not mutated.
 */
export function withSamplePlate(doc: GraphDocument, plate: Pick<SamplePlateInfo, "id" | "width" | "height">): GraphDocument {
  const uri = plateUri(plate.id);
  return {
    ...doc,
    canvas: { width: plate.width, height: plate.height },
    nodes: doc.nodes.map((n) => (n.type === "ImageSource" ? { ...n, params: { ...n.params, uri } } : n)),
  };
}

// ---------------------------------------------------------------------------
// Freezing
// ---------------------------------------------------------------------------

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const key of Object.keys(value)) deepFreeze((value as Record<string, unknown>)[key]);
  }
  return value;
}
