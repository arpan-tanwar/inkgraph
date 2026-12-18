import { describe, expect, it } from "vitest";
import {
  CONTENT_KEY_VERSION,
  DirtyTracker,
  ExecutionPlanSchema,
  canonicalEncode,
  canonicalStringify,
  compileGraph,
  computeContentKey,
  computePassKeys,
  fnv1a64,
  fnv1a64Hex,
  planKeys,
  utf8Encode,
  type ContentKeyInput,
  type ExecutionPlan,
} from "../src/index.js";
import { TEST_REGISTRY, expectOk, graph, twoColorRiso } from "./helpers.js";

type Doc = ReturnType<typeof twoColorRiso>;

function keysOf(plan: ExecutionPlan): Map<string, string> {
  return new Map(plan.passes.map((p) => [p.node, p.key as string]));
}

/** Compile and return node -> key. */
function compileKeys(doc: unknown, tileSize?: number): Map<string, string> {
  const plan = expectOk(tileSize === undefined ? compileGraph(doc) : compileGraph(doc, { tileSize }));
  return keysOf(plan);
}

/** Return a copy of `doc` with one node's params patched. */
function withParams(doc: Doc, id: string, patch: Record<string, unknown>): Doc {
  const copy = structuredClone(doc);
  const node = copy.nodes.find((n) => n.id === id);
  if (node === undefined) throw new Error(`no node ${id}`);
  node.params = { ...node.params, ...patch };
  return copy;
}

/** Node ids whose key differs between two key maps over the same nodes. */
function changed(a: ReadonlyMap<string, string>, b: ReadonlyMap<string, string>): string[] {
  return [...a.keys()].filter((id) => a.get(id) !== b.get(id)).sort();
}

/** `n` plus every pass transitively downstream of it in `plan`. */
function selfAndDescendants(plan: ExecutionPlan, n: string): string[] {
  const out = new Set([n]);
  for (const pass of plan.passes) {
    if (Object.values(pass.inputs).some((p) => out.has(p))) out.add(pass.node);
  }
  return [...out].sort();
}

// ---------------------------------------------------------------------------
// FNV-1a 64
// ---------------------------------------------------------------------------

describe("fnv1a64Hex", () => {
  it.each([
    ["", "cbf29ce484222325"],
    ["a", "af63dc4c8601ec8c"],
    ["foobar", "85944171f73967e8"],
  ])("matches the published FNV-1a 64 test vector for %j", (input, expected) => {
    expect(fnv1a64Hex(input)).toBe(expected);
    expect(fnv1a64Hex(utf8Encode(input))).toBe(expected);
  });

  it("always returns 16 lowercase hex digits and agrees with the bigint form", () => {
    for (const input of ["", "x", "inkgraph", "🖨️ riso", "\u0000\u0000"]) {
      const hex = fnv1a64Hex(input);
      expect(hex).toMatch(/^[0-9a-f]{16}$/);
      expect(BigInt(`0x${hex}`)).toBe(fnv1a64(input));
      expect(fnv1a64(input) < 2n ** 64n).toBe(true);
    }
  });

  it("hashes strings as UTF-8", () => {
    expect(fnv1a64Hex("é")).toBe(fnv1a64Hex(Uint8Array.from([0xc3, 0xa9])));
  });
});

describe("utf8Encode", () => {
  it("matches TextEncoder, including astral characters and lone surrogates", () => {
    const encoder = new TextEncoder();
    for (const text of ["", "ascii", "é", "€", "日本語", "🖨️", "a\uD800b", "\uDC00", "x\uD83D"]) {
      expect([...utf8Encode(text)]).toEqual([...encoder.encode(text)]);
    }
  });
});

// ---------------------------------------------------------------------------
// Canonical encoding
// ---------------------------------------------------------------------------

describe("canonicalEncode", () => {
  it("sorts object keys at every depth and emits no whitespace", () => {
    const a = canonicalStringify({ b: 1, a: { d: [1, 2], c: "x" } });
    const b = canonicalStringify({ a: { c: "x", d: [1, 2] }, b: 1 });
    expect(a).toBe('{"a":{"c":"x","d":[1,2]},"b":1}');
    expect(b).toBe(a);
    expect([...canonicalEncode({ b: 1, a: 2 })]).toEqual([...canonicalEncode({ a: 2, b: 1 })]);
  });

  it("sorts keys by UTF-16 code unit, independent of locale", () => {
    expect(canonicalStringify({ b: 0, B: 0, a: 0, _: 0, "10": 0, "9": 0 })).toBe('{"10":0,"9":0,"B":0,"_":0,"a":0,"b":0}');
  });

  it("keeps array order", () => {
    expect(canonicalStringify([3, 1, 2])).toBe("[3,1,2]");
  });

  it("normalizes -0 to 0", () => {
    expect(canonicalStringify(-0)).toBe("0");
    expect(canonicalStringify({ a: -0, b: [-0, [-0]] })).toBe('{"a":0,"b":[0,[0]]}');
  });

  it.each([NaN, Infinity, -Infinity])("rejects the non-finite number %s, at any depth", (n) => {
    expect(() => canonicalEncode(n)).toThrow(RangeError);
    expect(() => canonicalEncode({ u: [[1, n]] })).toThrow(/non-finite/);
  });

  it.each([0.1, 0.1 + 0.2, 1 / 3, Math.PI, 1e21, 1.5e-7, 5e-324, Number.MAX_VALUE, 2 ** 53 + 2, -123.456])(
    "formats %s with the shortest digits that round-trip",
    (n) => {
      const text = canonicalStringify(n);
      expect(Number(text)).toBe(n);
      expect(text).toBe(String(n));
    },
  );

  it("formats integers without a fraction and exponents the ECMAScript way", () => {
    expect(canonicalStringify([1, 1.0, 600, 1e21, 1e-7, 0.30000000000000004])).toBe("[1,1,600,1e+21,1e-7,0.30000000000000004]");
  });

  it("encodes strings with JSON escaping and the bytes as UTF-8", () => {
    expect(canonicalStringify('a"b\\c\n')).toBe('"a\\"b\\\\c\\n"');
    const text = canonicalStringify({ ink: "Rösa 🖨️" });
    expect([...canonicalEncode({ ink: "Rösa 🖨️" })]).toEqual([...new TextEncoder().encode(text)]);
  });

  it("omits undefined object properties, as JSON does", () => {
    expect(canonicalStringify({ a: 1, b: undefined })).toBe('{"a":1}');
  });

  it("rejects values JSON cannot represent faithfully", () => {
    expect(() => canonicalEncode([1, undefined] as never)).toThrow(/undefined array element/);
    expect(() => canonicalEncode(10n as never)).toThrow(/bigint/);
    expect(() => canonicalEncode((() => 1) as never)).toThrow(/function/);
    expect(() => canonicalEncode(new Map() as never)).toThrow(/plain objects/);
    const cyclic: Record<string, unknown> = {};
    cyclic["self"] = cyclic;
    expect(() => canonicalEncode(cyclic as never)).toThrow(/circular/);
  });

  it("allows shared (non-circular) references", () => {
    const shared = [1, 2];
    expect(canonicalStringify({ a: shared, b: shared })).toBe('{"a":[1,2],"b":[1,2]}');
  });
});

// ---------------------------------------------------------------------------
// computeContentKey
// ---------------------------------------------------------------------------

describe("computeContentKey", () => {
  const base: ContentKeyInput = {
    kernel: "am_halftone@1",
    uniforms: { u_angleDeg: 15, u_dpi: 600, u_lpi: 85 },
    inputKeys: { in: "0123456789abcdef" },
    canvas: { width: 2048, height: 2048 },
    tileSize: 256,
  };

  it("is a 16-hex-digit hash of the canonical tuple", () => {
    const key = computeContentKey(base);
    expect(key).toMatch(/^[0-9a-f]{16}$/);
    expect(key).toBe(
      fnv1a64Hex(
        canonicalEncode([CONTENT_KEY_VERSION, base.kernel, base.uniforms, {}, [["in", "0123456789abcdef"]], [2048, 2048], 256]),
      ),
    );
  });

  it("is independent of uniform and input key order", () => {
    const reordered: ContentKeyInput = {
      ...base,
      uniforms: { u_lpi: 85, u_dpi: 600, u_angleDeg: 15 },
    };
    expect(computeContentKey(reordered)).toBe(computeContentKey(base));
    const two = { a: "1111111111111111", b: "2222222222222222" };
    expect(computeContentKey({ ...base, inputKeys: two })).toBe(computeContentKey({ ...base, inputKeys: { b: two.b, a: two.a } }));
  });

  it("treats -0 and 0 uniforms as the same value", () => {
    expect(computeContentKey({ ...base, uniforms: { ...base.uniforms, u_angleDeg: -0 } })).toBe(
      computeContentKey({ ...base, uniforms: { ...base.uniforms, u_angleDeg: 0 } }),
    );
  });

  it("hashes absent and empty resources the same", () => {
    expect(computeContentKey({ ...base, resources: {} })).toBe(computeContentKey(base));
    expect(computeContentKey({ ...base, resources: { image: "a.png" } })).not.toBe(computeContentKey(base));
  });

  it("changes when any hashed field changes", () => {
    const key = computeContentKey(base);
    const variants: ContentKeyInput[] = [
      { ...base, kernel: "am_halftone@2" },
      { ...base, uniforms: { ...base.uniforms, u_angleDeg: 15.000000000000002 } },
      { ...base, inputKeys: { in: "0123456789abcdee" } },
      { ...base, inputKeys: { other: "0123456789abcdef" } },
      { ...base, canvas: { width: 2048, height: 2047 } },
      { ...base, canvas: { width: 2047, height: 2048 } },
      { ...base, tileSize: 128 },
    ];
    const keys = variants.map(computeContentKey);
    for (const k of keys) expect(k).not.toBe(key);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it("rejects malformed input keys and tile sizes (programmer errors)", () => {
    expect(() => computeContentKey({ ...base, inputKeys: { in: "nope" } })).toThrow(/malformed key/);
    expect(() => computeContentKey({ ...base, tileSize: 0 })).toThrow(RangeError);
    expect(() => computeContentKey({ ...base, tileSize: 1.5 })).toThrow(RangeError);
  });
});

// ---------------------------------------------------------------------------
// Merkle properties on compiled plans
// ---------------------------------------------------------------------------

describe("content keys in compiled plans (Merkle properties)", () => {
  const doc = twoColorRiso();
  const plan = expectOk(compileGraph(doc));
  const keys = keysOf(plan);

  it("gives every pass a distinct 16-hex-digit key in the worked example", () => {
    for (const pass of plan.passes) expect(pass.key).toMatch(/^[0-9a-f]{16}$/);
    expect(new Set(keys.values()).size).toBe(plan.passes.length);
  });

  it("pins the worked example's keys (changing the key layout must bump CONTENT_KEY_VERSION)", () => {
    expect(keys.get("sep_red")).toBe("bdc5b01f21bbebcc");
    expect(keys.get("out")).toBe("587efd3b61135bdb");
  });

  it("matches computePassKeys on the emitted passes", () => {
    expect(computePassKeys(plan.passes, plan.canvas, 256)).toEqual(keys);
  });

  it("does not hash node ids: renaming every node keeps every key", () => {
    const rename = (id: string): string => `n_${id}_renamed`;
    const renamed: Doc = {
      ...doc,
      nodes: doc.nodes.map((n) => ({ ...n, id: rename(n.id) })),
      edges: doc.edges.map((e) => {
        const [fn, fp] = e.from.split(".");
        const [tn, tp] = e.to.split(".");
        return { from: `${rename(fn ?? "")}.${fp ?? ""}`, to: `${rename(tn ?? "")}.${tp ?? ""}` };
      }),
    };
    const renamedKeys = compileKeys(renamed);
    for (const [id, key] of keys) expect(renamedKeys.get(rename(id))).toBe(key);
  });

  it("gives identical subgraphs the same keys wherever they appear", () => {
    const twin = graph(
      [
        { id: "img_a", type: "ImageSource", params: { uri: "same.png" } },
        { id: "img_b", type: "ImageSource", params: { uri: "same.png" } },
        { id: "img_c", type: "ImageSource", params: { uri: "other.png" } },
        { id: "pal", type: "SpotPalette", params: { inks: ["#FF3B1D"] } },
        { id: "sep_a", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "sep_b", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "sep_c", type: "SpotSeparation", params: { inkIndex: 0 } },
        { id: "dg_a", type: "DotGain", params: { amount: 0.2 } },
        { id: "dg_b", type: "DotGain", params: { amount: 0.2 } },
        { id: "mix", type: "Mix" },
        { id: "mix2", type: "Mix" },
        { id: "gray", type: "MaskToGray" },
        { id: "out", type: "OUTPUT" },
      ],
      [
        ["img_a.out", "sep_a.image"],
        ["img_b.out", "sep_b.image"],
        ["img_c.out", "sep_c.image"],
        ["pal.out", "sep_a.palette"],
        ["pal.out", "sep_b.palette"],
        ["pal.out", "sep_c.palette"],
        ["sep_a.out", "dg_a.in"],
        ["sep_b.out", "dg_b.in"],
        ["dg_a.out", "mix.a"],
        ["dg_b.out", "mix.b"],
        ["mix.out", "mix2.a"],
        ["sep_c.out", "mix2.b"],
        ["mix2.out", "gray.in"],
        ["gray.out", "out.in"],
      ],
    );
    const k = keysOf(expectOk(compileGraph(twin, TEST_REGISTRY)));
    expect(k.get("img_a")).toBe(k.get("img_b"));
    expect(k.get("sep_a")).toBe(k.get("sep_b"));
    expect(k.get("dg_a")).toBe(k.get("dg_b"));
    expect(k.get("img_c")).not.toBe(k.get("img_a"));
    expect(k.get("sep_c")).not.toBe(k.get("sep_a"));
  });

  it("changes only key(n) and its descendants when a param of n is edited, and undo restores every key", () => {
    const edits: [string, Record<string, unknown>][] = [
      ["paper", { grain: 0.5 }],
      ["src", { uri: "assets/other.png" }],
      ["sep_red", { inkIndex: 1 }],
      ["sep_blue", { inkIndex: 0 }],
      ["screen_red", { lpi: 100 }],
      ["screen_blue", { angleDeg: 60 }],
      ["misreg_blue", { offsetPx: [3, -1] }],
      ["red_layer", { inkIndex: 1 }],
      ["blue_layer", { inkIndex: 0 }],
    ];
    for (const [node, patch] of edits) {
      const edited = compileKeys(withParams(doc, node, patch));
      expect(changed(keys, edited), `editing ${node}`).toEqual(selfAndDescendants(plan, node));
      const original = doc.nodes.find((n) => n.id === node)?.params ?? {};
      const undone = compileKeys(withParams(withParams(doc, node, patch), node, original));
      expect(undone, `undoing ${node}`).toEqual(keys);
    }
  });

  it("spells out the screen_blue edit: upstream and the red sibling branch keep their keys", () => {
    const edited = compileKeys(withParams(doc, "screen_blue", { angleDeg: 60 }));
    expect(changed(keys, edited)).toEqual(["blue_layer", "misreg_blue", "out", "screen_blue"]);
    for (const id of ["paper", "src", "sep_blue", "sep_red", "screen_red", "red_layer"]) {
      expect(edited.get(id), id).toBe(keys.get(id));
    }
  });

  it("re-keys consumers of a CPU value node when its value changes (hashed as uniforms)", () => {
    const edited = compileKeys(withParams(doc, "pal", { inks: ["#FF3B1D", "#0078BF"] }));
    expect(changed(keys, edited)).toEqual(["blue_layer", "misreg_blue", "out", "red_layer", "screen_blue", "screen_red", "sep_blue", "sep_red"]);
  });

  it("does not re-key on edits that do not change the kernel inputs", () => {
    // Omitting a param that was explicitly set to its default (dpi: 600) yields the same uniforms.
    const implicit = structuredClone(doc);
    const screen = implicit.nodes.find((n) => n.id === "screen_red");
    if (screen === undefined) throw new Error("fixture is missing screen_red");
    expect(screen.params["dpi"]).toBe(600);
    delete screen.params["dpi"];
    expect(compileKeys(implicit)).toEqual(keys);
    // -0 and 0 are the same value.
    expect(compileKeys(withParams(doc, "screen_red", { angleDeg: -0 }))).toEqual(compileKeys(withParams(doc, "screen_red", { angleDeg: 0 })));
  });

  it("changes every key when the tile size or canvas changes", () => {
    const bigTiles = compileKeys(doc, 512);
    const smallCanvas = compileKeys({ ...doc, canvas: { width: 1024, height: 2048 } });
    for (const [id, key] of keys) {
      expect(bigTiles.get(id), id).not.toBe(key);
      expect(smallCanvas.get(id), id).not.toBe(key);
    }
    expect(compileKeys(doc, 256)).toEqual(keys);
  });
});

// ---------------------------------------------------------------------------
// DirtyTracker
// ---------------------------------------------------------------------------

describe("DirtyTracker", () => {
  const doc = twoColorRiso();
  const plan = expectOk(compileGraph(doc));
  const allNodes = plan.passes.map((p) => p.node).sort();

  it("starts at generation 0 with no keys", () => {
    const tracker = new DirtyTracker();
    expect(tracker.generation).toBe(0);
    expect(tracker.keys.size).toBe(0);
  });

  it("reports every node dirty on the first plan", () => {
    const tracker = new DirtyTracker();
    const update = tracker.update(plan);
    expect(update.generation).toBe(1);
    expect(update.dirtyNodes).toEqual(allNodes);
    expect(update.removedNodes).toEqual([]);
    expect(update.keys).toEqual(keysOf(plan));
    expect(tracker.generation).toBe(1);
    expect(tracker.keys).toBe(update.keys);
  });

  it("bumps the generation on every commit and diffs against the previous plan only", () => {
    const tracker = new DirtyTracker();
    const edited = withParams(doc, "screen_blue", { angleDeg: 60 });

    const g1 = tracker.update(plan);
    const g2 = tracker.update(expectOk(compileGraph(twoColorRiso()))); // no-op recompile
    const g3 = tracker.update(expectOk(compileGraph(edited))); // edit
    const g4 = tracker.update(expectOk(compileGraph(edited))); // no-op again
    const g5 = tracker.update(expectOk(compileGraph(doc))); // undo

    expect([g1, g2, g3, g4, g5].map((u) => u.generation)).toEqual([1, 2, 3, 4, 5]);
    expect(g2.dirtyNodes).toEqual([]);
    expect(g3.dirtyNodes).toEqual(["blue_layer", "misreg_blue", "out", "screen_blue"]);
    expect(g4.dirtyNodes).toEqual([]);
    // Undo: the same nodes change back, relative to the plan being undone...
    expect(g5.dirtyNodes).toEqual(["blue_layer", "misreg_blue", "out", "screen_blue"]);
    // ...and every key is restored exactly, so pre-edit cache entries hit again.
    expect(g5.keys).toEqual(g1.keys);
    expect(g3.keys.get("sep_blue")).toBe(g1.keys.get("sep_blue"));
  });

  it("reports nodes added and removed by structural edits", () => {
    const tracker = new DirtyTracker();
    tracker.update(plan);
    // Bypass misreg_blue: wire screen_blue straight into blue_layer.
    const bypass: Doc = {
      ...doc,
      nodes: doc.nodes.filter((n) => n.id !== "misreg_blue"),
      edges: doc.edges
        .filter((e) => e.to !== "misreg_blue.in")
        .map((e) => (e.from === "misreg_blue.out" ? { ...e, from: "screen_blue.out" } : e)),
    };
    const removed = tracker.update(expectOk(compileGraph(bypass)));
    expect(removed.removedNodes).toEqual(["misreg_blue"]);
    expect(removed.dirtyNodes).toEqual(["blue_layer", "out"]);
    const restored = tracker.update(plan);
    expect(restored.removedNodes).toEqual([]);
    expect(restored.dirtyNodes).toEqual(["blue_layer", "misreg_blue", "out"]);
  });

  it("computes keys itself for plans without them, matching the compiler", () => {
    const keyless: ExecutionPlan = { ...plan, passes: plan.passes.map((p) => ({ ...p, key: null })) };
    expect(ExecutionPlanSchema.safeParse(keyless).success).toBe(true);
    expect(planKeys(keyless)).toEqual(keysOf(plan));
    const tracker = new DirtyTracker();
    tracker.update(plan);
    expect(tracker.update(keyless).dirtyNodes).toEqual([]);
    // A different tile size gives different keys for the keyless plan.
    const other = new DirtyTracker({ tileSize: 512 });
    expect(other.update(keyless).keys).toEqual(keysOf(expectOk(compileGraph(doc, { tileSize: 512 }))));
  });

  it("rejects an invalid tile size", () => {
    expect(() => new DirtyTracker({ tileSize: 0 })).toThrow(RangeError);
  });
});
