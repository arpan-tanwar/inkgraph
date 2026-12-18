/**
 * Merkle content keys and dirty-generation tracking (docs/architecture.md,
 * section 4.1).
 *
 * - {@link fnv1a64Hex}: 64-bit FNV-1a over bytes, as 16 lowercase hex digits.
 * - {@link canonicalEncode}: canonical JSON bytes (sorted keys, no
 *   whitespace, shortest round-trip numbers, `-0` as `0`, no NaN/Infinity).
 * - {@link computeContentKey} / {@link computePassKeys}: per-pass content keys.
 * - {@link DirtyTracker}: the studio session's generation counter and diff.
 *
 * Pure TypeScript with `BigInt`: no `node:crypto`, no `TextEncoder`, no DOM,
 * so the bytes and keys are identical in Node and in every browser.
 */
import type { ExecutionPass, ExecutionPlan, UniformValue } from "./schema.js";
import { DEFAULT_TILE_SIZE, assertTileSize, type CanvasSize } from "./tiles.js";

// ---------------------------------------------------------------------------
// UTF-8
// ---------------------------------------------------------------------------

/**
 * Encode a string as UTF-8. Lone surrogates become U+FFFD, matching the WHATWG
 * `TextEncoder`. (Canonical encoding never produces lone surrogates: string
 * values go through `JSON.stringify`, which escapes them.)
 */
export function utf8Encode(text: string): Uint8Array {
  const bytes: number[] = [];
  for (let i = 0; i < text.length; i += 1) {
    let cp = text.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff) {
      const next = i + 1 < text.length ? text.charCodeAt(i + 1) : 0;
      if (next >= 0xdc00 && next <= 0xdfff) {
        cp = 0x10000 + ((cp - 0xd800) << 10) + (next - 0xdc00);
        i += 1;
      } else {
        cp = 0xfffd;
      }
    } else if (cp >= 0xdc00 && cp <= 0xdfff) {
      cp = 0xfffd;
    }
    if (cp < 0x80) {
      bytes.push(cp);
    } else if (cp < 0x800) {
      bytes.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
    } else if (cp < 0x10000) {
      bytes.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    } else {
      bytes.push(0xf0 | (cp >> 18), 0x80 | ((cp >> 12) & 0x3f), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    }
  }
  return Uint8Array.from(bytes);
}

// ---------------------------------------------------------------------------
// FNV-1a 64
// ---------------------------------------------------------------------------

const FNV64_OFFSET_BASIS = 0xcbf29ce484222325n;
const FNV64_PRIME = 0x100000001b3n;

/** 64-bit FNV-1a of `input` (strings are hashed as UTF-8), as an unsigned `bigint`. */
export function fnv1a64(input: string | Uint8Array): bigint {
  const bytes = typeof input === "string" ? utf8Encode(input) : input;
  let hash = FNV64_OFFSET_BASIS;
  for (const byte of bytes) {
    hash = BigInt.asUintN(64, (hash ^ BigInt(byte)) * FNV64_PRIME);
  }
  return hash;
}

/** 64-bit FNV-1a of `input` as exactly 16 lowercase hex digits. */
export function fnv1a64Hex(input: string | Uint8Array): string {
  return fnv1a64(input).toString(16).padStart(16, "0");
}

// ---------------------------------------------------------------------------
// Canonical encoding
// ---------------------------------------------------------------------------

/** Values {@link canonicalEncode} accepts. Object properties that are `undefined` are omitted, as in JSON. */
export type CanonicalValue =
  | null
  | boolean
  | number
  | string
  | readonly CanonicalValue[]
  | { readonly [key: string]: CanonicalValue | undefined };

function cmp(a: string, b: string): number {
  return a < b ? -1 : a > b ? 1 : 0;
}

function encodeNumber(n: number): string {
  if (!Number.isFinite(n)) throw new RangeError(`canonicalEncode: non-finite number ${n} cannot be encoded`);
  // Number#toString yields the shortest digit string that round-trips (ECMA-262 Number::toString).
  // `-0` prints as "0" already; normalize explicitly anyway so the intent is visible.
  return Object.is(n, -0) ? "0" : String(n);
}

function encodeInto(value: unknown, out: string[], stack: Set<object>, path: string): void {
  switch (typeof value) {
    case "number":
      out.push(encodeNumber(value));
      return;
    case "string":
      out.push(JSON.stringify(value));
      return;
    case "boolean":
      out.push(value ? "true" : "false");
      return;
    case "object":
      break;
    default:
      throw new TypeError(`canonicalEncode: unsupported ${typeof value} at ${path}`);
  }
  if (value === null) {
    out.push("null");
    return;
  }
  if (stack.has(value)) throw new TypeError(`canonicalEncode: circular reference at ${path}`);
  stack.add(value);
  if (Array.isArray(value)) {
    out.push("[");
    value.forEach((item: unknown, i) => {
      if (i > 0) out.push(",");
      if (item === undefined) throw new TypeError(`canonicalEncode: undefined array element at ${path}[${i}]`);
      encodeInto(item, out, stack, `${path}[${i}]`);
    });
    out.push("]");
  } else {
    const proto: unknown = Object.getPrototypeOf(value);
    if (proto !== Object.prototype && proto !== null) {
      throw new TypeError(`canonicalEncode: only plain objects and arrays are supported (at ${path})`);
    }
    const record = value as Record<string, unknown>;
    out.push("{");
    let first = true;
    for (const key of Object.keys(record).sort(cmp)) {
      const item = record[key];
      if (item === undefined) continue;
      if (!first) out.push(",");
      first = false;
      out.push(JSON.stringify(key), ":");
      encodeInto(item, out, stack, `${path}.${key}`);
    }
    out.push("}");
  }
  stack.delete(value);
}

/**
 * Canonical JSON text: object keys sorted by UTF-16 code unit, no whitespace,
 * shortest round-trip number formatting, `-0` written as `0`. Throws on
 * `NaN`/`Infinity`, `undefined` array elements, non-plain objects, cycles,
 * and non-JSON types (`bigint`, functions, symbols).
 */
export function canonicalStringify(value: CanonicalValue): string {
  const out: string[] = [];
  encodeInto(value, out, new Set(), "$");
  return out.join("");
}

/** {@link canonicalStringify} as UTF-8 bytes: the exact input to the content hash. */
export function canonicalEncode(value: CanonicalValue): Uint8Array {
  return utf8Encode(canonicalStringify(value));
}

// ---------------------------------------------------------------------------
// Content keys
// ---------------------------------------------------------------------------

/** Domain tag mixed into every key, so a future change to the key layout cannot collide with this one. */
export const CONTENT_KEY_VERSION = "inkgraph.key/1";

export interface ContentKeyInput {
  /** Kernel id including its version, e.g. `"am_halftone@1"`. */
  readonly kernel: string;
  /** Uniforms with value-node inputs already folded in (hashed as values). */
  readonly uniforms: Readonly<Record<string, UniformValue>>;
  /** External resources (e.g. an image URI). Absent and `{}` hash the same. */
  readonly resources?: Readonly<Record<string, string>> | undefined;
  /** Texture input port -> content key of the pass that drives it. */
  readonly inputKeys: Readonly<Record<string, string>>;
  readonly canvas: CanvasSize;
  readonly tileSize: number;
}

const KEY_PATTERN = /^[0-9a-f]{16}$/;

/**
 * The Merkle content key of one pass:
 *
 *     H( version tag, kernel@version, canonical(uniforms), canonical(resources),
 *        [ [port, inputKey] for each texture input port, sorted by port name ],
 *        [canvas.width, canvas.height], tileSize )
 *
 * Uniforms and resources are exactly what the runtime feeds the kernel, so a
 * param that changes the image always changes the key, and a value node's
 * output changes the key exactly when its value changes. The node id is
 * deliberately not hashed: identical subgraphs share keys, and undoing an edit
 * restores the previous keys.
 */
export function computeContentKey(input: ContentKeyInput): string {
  assertTileSize(input.tileSize);
  const ports = Object.keys(input.inputKeys).sort(cmp);
  const inputs = ports.map((port) => {
    const key = input.inputKeys[port] as string;
    if (!KEY_PATTERN.test(key)) throw new TypeError(`computeContentKey: input ${port} has malformed key ${JSON.stringify(key)}`);
    return [port, key];
  });
  return fnv1a64Hex(
    canonicalEncode([
      CONTENT_KEY_VERSION,
      input.kernel,
      input.uniforms,
      input.resources ?? {},
      inputs,
      [input.canvas.width, input.canvas.height],
      input.tileSize,
    ]),
  );
}

/** The part of a pass the content key depends on. Any {@link ExecutionPass} satisfies it. */
export type KeyedPass = Pick<ExecutionPass, "node" | "kernel" | "inputs" | "uniforms"> & {
  readonly resources?: Readonly<Record<string, string>> | undefined;
};

/**
 * Content keys for every pass of a plan, computed in pass (topological)
 * order. Existing `key` fields are ignored and recomputed. Throws if a pass
 * reads a node that is not an earlier pass.
 */
export function computePassKeys(
  passes: readonly KeyedPass[],
  canvas: CanvasSize,
  tileSize: number = DEFAULT_TILE_SIZE,
): Map<string, string> {
  const keys = new Map<string, string>();
  for (const pass of passes) {
    if (keys.has(pass.node)) throw new Error(`pass ${pass.node} appears more than once`);
    const inputKeys: Record<string, string> = {};
    for (const [port, producer] of Object.entries(pass.inputs)) {
      const key = keys.get(producer);
      if (key === undefined) {
        throw new Error(`pass ${pass.node} reads ${producer}.${port}, which is not an earlier pass (passes must be in topological order)`);
      }
      inputKeys[port] = key;
    }
    keys.set(pass.node, computeContentKey({ kernel: pass.kernel, uniforms: pass.uniforms, resources: pass.resources, inputKeys, canvas, tileSize }));
  }
  return keys;
}

/**
 * Node id -> content key for a plan. Uses the keys the compiler wrote into the
 * plan when every pass has one; otherwise (a plan from before Day 2)
 * recomputes all of them with `tileSize`.
 */
export function planKeys(plan: ExecutionPlan, tileSize: number = DEFAULT_TILE_SIZE): Map<string, string> {
  if (plan.passes.every((p) => p.key !== null)) {
    return new Map(plan.passes.map((p) => [p.node, p.key as string]));
  }
  return computePassKeys(plan.passes, plan.canvas, tileSize);
}

// ---------------------------------------------------------------------------
// Dirty-generation tracking
// ---------------------------------------------------------------------------

/** What changed when a plan was committed to a {@link DirtyTracker}. */
export interface DirtyUpdate {
  /** The generation this plan was committed at (1 for the first plan). */
  readonly generation: number;
  /** Nodes whose content key is new or differs from the previous plan, sorted by id. */
  readonly dirtyNodes: readonly string[];
  /** Nodes present in the previous plan but not in this one, sorted by id. */
  readonly removedNodes: readonly string[];
  /** Node id -> content key for every pass of this plan, in pass order. */
  readonly keys: ReadonlyMap<string, string>;
}

export interface DirtyTrackerOptions {
  /** Tile size used to compute keys for plans whose passes have `key: null`. Default {@link DEFAULT_TILE_SIZE}. */
  readonly tileSize?: number;
}

/**
 * The studio session's dirty generation (section 4.1). Every committed plan
 * bumps `generation` by one, including a no-op recompile and an undo, so
 * in-flight work can always be tagged with the generation that requested it.
 * `dirtyNodes` is the diff against the immediately previous plan only.
 *
 * Because keys are content hashes, an undo needs no special handling: the
 * restored nodes get their old keys back (so old cache entries hit again),
 * and they are reported dirty relative to the plan being undone.
 */
export class DirtyTracker {
  #generation = 0;
  #keys: ReadonlyMap<string, string> = new Map();
  readonly #tileSize: number;

  constructor(options: DirtyTrackerOptions = {}) {
    this.#tileSize = options.tileSize ?? DEFAULT_TILE_SIZE;
    assertTileSize(this.#tileSize);
  }

  /** The generation of the last committed plan; 0 before the first. */
  get generation(): number {
    return this.#generation;
  }

  /** Keys of the last committed plan (empty before the first). */
  get keys(): ReadonlyMap<string, string> {
    return this.#keys;
  }

  /** Commit a new plan: bump the generation and diff its keys against the previous plan. */
  update(plan: ExecutionPlan): DirtyUpdate {
    const keys = planKeys(plan, this.#tileSize);
    const previous = this.#keys;
    const dirtyNodes = [...keys].filter(([node, key]) => previous.get(node) !== key).map(([node]) => node).sort(cmp);
    const removedNodes = [...previous.keys()].filter((node) => !keys.has(node)).sort(cmp);
    this.#generation += 1;
    this.#keys = keys;
    return { generation: this.#generation, dirtyNodes, removedNodes, keys };
  }
}
