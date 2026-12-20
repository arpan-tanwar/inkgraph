import { compileGraph, type GraphDocument } from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import { flipRgba8Rows, serializeGraphDocument } from "../src/lib/export";
import { PRESETS, applyControlUpdate, getPreset, withSamplePlate } from "../src/lib/presets";
import { getSamplePlateInfo } from "../src/lib/sample-plates";

/** A `width x height` RGBA8 buffer whose every byte encodes (row, x, channel), so any misplaced byte is visible. */
function patterned(width: number, height: number): Uint8Array {
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      for (let c = 0; c < 4; c += 1) out[(y * width + x) * 4 + c] = (y * 61 + x * 7 + c * 3) & 0xff;
    }
  }
  return out;
}

function row(buffer: Uint8Array, width: number, y: number): number[] {
  return Array.from(buffer.subarray(y * width * 4, (y + 1) * width * 4));
}

describe("flipRgba8Rows", () => {
  it("reverses row order exactly and keeps every pixel's bytes in place within its row", () => {
    const width = 5;
    const height = 4;
    const input = patterned(width, height);
    const flipped = flipRgba8Rows(input, width, height);
    expect(flipped).toHaveLength(input.length);
    for (let y = 0; y < height; y += 1) {
      expect(row(flipped, width, y)).toEqual(row(input, width, height - 1 - y));
    }
  });

  it("maps a 2x2 bottom-up readback to the upright top-down image", () => {
    // Bottom-up: row 0 is the bottom (red, green), row 1 the top (blue, white).
    const bottomUp = new Uint8Array([255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255]);
    expect(Array.from(flipRgba8Rows(bottomUp, 2, 2))).toEqual([0, 0, 255, 255, 255, 255, 255, 255, 255, 0, 0, 255, 0, 255, 0, 255]);
  });

  it("is its own inverse", () => {
    const input = patterned(7, 9);
    expect(flipRgba8Rows(flipRgba8Rows(input, 7, 9), 7, 9)).toEqual(input);
  });

  it("never mutates the input and always returns a new buffer", () => {
    const input = patterned(3, 3);
    const snapshot = Uint8Array.from(input);
    const out = flipRgba8Rows(input, 3, 3);
    expect(input).toEqual(snapshot);
    expect(out).not.toBe(input);
    expect(out.buffer).not.toBe(input.buffer);
  });

  it("returns an identical copy for a single row", () => {
    const input = patterned(6, 1);
    const out = flipRgba8Rows(input, 6, 1);
    expect(out).toEqual(input);
    expect(out).not.toBe(input);
  });

  it("handles empty images", () => {
    expect(flipRgba8Rows(new Uint8Array(0), 0, 0)).toHaveLength(0);
    expect(flipRgba8Rows(new Uint8Array(0), 4, 0)).toHaveLength(0);
    expect(flipRgba8Rows(new Uint8Array(0), 0, 4)).toHaveLength(0);
  });

  it("works on a subarray view without reading outside it", () => {
    const backing = new Uint8Array(4 + 2 * 2 * 4 + 4).fill(9);
    const view = backing.subarray(4, 4 + 16);
    view.set(patterned(2, 2));
    expect(flipRgba8Rows(view, 2, 2)).toEqual(flipRgba8Rows(patterned(2, 2), 2, 2));
  });

  it("rejects buffers whose length does not match the size, and invalid sizes", () => {
    expect(() => flipRgba8Rows(new Uint8Array(15), 2, 2)).toThrow(RangeError);
    expect(() => flipRgba8Rows(new Uint8Array(20), 2, 2)).toThrow(RangeError);
    expect(() => flipRgba8Rows(new Uint8Array(16), 2.5, 2)).toThrow(RangeError);
    expect(() => flipRgba8Rows(new Uint8Array(16), -2, -2)).toThrow(RangeError);
  });
});

describe("serializeGraphDocument", () => {
  const doc: GraphDocument = withSamplePlate(getPreset("riso_dot_gain").document, getSamplePlateInfo("plate_step_wedge"));

  it("emits valid two-space JSON with exactly one trailing newline", () => {
    const text = serializeGraphDocument(doc);
    expect(text.endsWith("}\n")).toBe(true);
    expect(text.endsWith("\n\n")).toBe(false);
    expect(text.split("\n")[1]).toMatch(/^ {2}"format": "inkgraph",$/);
    expect(JSON.parse(text)).toEqual(doc);
  });

  it("is deterministic", () => {
    expect(serializeGraphDocument(doc)).toBe(serializeGraphDocument(structuredClone(doc) as GraphDocument));
  });

  it.each(PRESETS.map((p) => [p.label, p.document] as const))("round-trips %s through compileGraph to the same plan", (_label, presetDoc) => {
    const text = serializeGraphDocument(presetDoc);
    const direct = compileGraph(presetDoc);
    const fromText = compileGraph(text);
    const fromParsed = compileGraph(JSON.parse(text));
    expect(direct.ok).toBe(true);
    expect(fromText.ok).toBe(true);
    expect(fromParsed.ok).toBe(true);
    expect(fromText.plan).toEqual(direct.plan);
    expect(fromParsed.plan).toEqual(direct.plan);
  });

  it("round-trips an edited document, keeping the edit's content keys", () => {
    const edited = applyControlUpdate(applyControlUpdate(doc, "ink_a", "#00AA55"), "gain_iterations", 4);
    const result = compileGraph(serializeGraphDocument(edited));
    if (!result.ok) throw new Error(result.diagnostics.map((d) => d.message).join("\n"));
    const direct = compileGraph(edited);
    expect(direct.ok && result.plan.passes.map((p) => p.key)).toEqual(direct.ok && direct.plan.passes.map((p) => p.key));
    const gain = result.plan.passes.find((p) => p.node === "gain_red");
    expect(gain?.radius).toBe(4); // DotGain radius = iterations
  });
});
