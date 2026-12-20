import { describe, expect, it } from "vitest";

import {
  DEFAULT_SAMPLE_PLATE_ID,
  SAMPLE_PLATES,
  SAMPLE_PLATE_IDS,
  generateAllSamplePlates,
  generateSamplePlate,
  getSamplePlateInfo,
  isSamplePlateId,
  type SamplePlate,
} from "../src/lib/sample-plates";

const plates: readonly SamplePlate[] = generateAllSamplePlates();

/** Rec. 709 luma of every pixel on an 8-bit scale. */
function lumaHistogram(p: SamplePlate): Uint32Array {
  const hist = new Uint32Array(256);
  for (let i = 0; i < p.data.length; i += 4) {
    const y = 0.2126 * (p.data[i] ?? 0) + 0.7152 * (p.data[i + 1] ?? 0) + 0.0722 * (p.data[i + 2] ?? 0);
    hist[Math.round(y)]! += 1;
  }
  return hist;
}

function countDistinctColors(p: SamplePlate): number {
  const seen = new Set<number>();
  for (let i = 0; i < p.data.length; i += 4) {
    seen.add(((p.data[i] ?? 0) << 16) | ((p.data[i + 1] ?? 0) << 8) | (p.data[i + 2] ?? 0));
  }
  return seen.size;
}

describe("sample plate catalog", () => {
  it("lists the three plates with their deck labels", () => {
    expect(SAMPLE_PLATE_IDS).toEqual(["plate_botanical_duo", "plate_step_wedge", "plate_arch_grid"]);
    expect(SAMPLE_PLATES.map((p) => p.label)).toEqual(["01 // POSTER_DUO", "02 // STEP_WEDGE", "03 // REG_GRID"]);
    expect(isSamplePlateId(DEFAULT_SAMPLE_PLATE_ID)).toBe(true);
    expect(isSamplePlateId("plate_missing")).toBe(false);
    expect(getSamplePlateInfo("plate_step_wedge").width).toBe(960);
  });

  it("generates plates in catalog order with matching metadata", () => {
    expect(plates.map((p) => p.id)).toEqual(SAMPLE_PLATE_IDS);
    for (const [i, p] of plates.entries()) {
      const info = SAMPLE_PLATES[i];
      expect(p).toMatchObject({ ...info });
      expect(p.description.length).toBeGreaterThan(20);
    }
  });
});

describe.each(SAMPLE_PLATE_IDS)("%s", (id) => {
  const plate = plates.find((p) => p.id === id);
  if (plate === undefined) throw new Error(`plate ${id} was not generated`);

  it("is 960x720 RGBA8, tightly packed", () => {
    expect(plate.width).toBe(960);
    expect(plate.height).toBe(720);
    expect(plate.data).toBeInstanceOf(Uint8Array);
    expect(plate.data.length).toBe(plate.width * plate.height * 4);
  });

  it("is fully opaque", () => {
    for (let i = 3; i < plate.data.length; i += 4) {
      if (plate.data[i] !== 255) throw new Error(`alpha ${plate.data[i]} at byte ${i}`);
    }
  });

  it("has a real tonal range, not a blank or flat image", () => {
    const hist = lumaHistogram(plate);
    let min = 255;
    let max = 0;
    for (let v = 0; v < 256; v++) {
      if ((hist[v] ?? 0) > 0) {
        min = Math.min(min, v);
        max = Math.max(max, v);
      }
    }
    expect(max - min).toBeGreaterThanOrEqual(200);
    // No single luma level may cover more than 90% of the plate.
    const total = plate.width * plate.height;
    expect(Math.max(...hist) / total).toBeLessThan(0.9);
    // At least 64 distinct luma levels are in use (gradients, AA edges).
    expect(hist.filter((n) => n > 0).length).toBeGreaterThanOrEqual(64);
    expect(countDistinctColors(plate)).toBeGreaterThanOrEqual(256);
  });

  it("is byte-for-byte deterministic across calls", () => {
    const again = generateSamplePlate(id);
    expect(again.data).not.toBe(plate.data); // a fresh buffer each call
    expect(Buffer.from(again.data).equals(Buffer.from(plate.data))).toBe(true);
  });
});

describe("plate content", () => {
  const at = (id: string, x: number, y: number): number[] => {
    const p = plates.find((q) => q.id === id);
    if (p === undefined) throw new Error(id);
    const i = (y * p.width + x) * 4;
    return [...p.data.subarray(i, i + 4)];
  };

  it("step wedge runs from paper white to solid black in 11 equal sRGB steps", () => {
    // Patch centers sit 80 px apart starting at x = 80, y = 100.
    const values = Array.from({ length: 11 }, (_, i) => at("plate_step_wedge", 80 + i * 80, 100)[0] ?? -1);
    expect(values[0]).toBe(255);
    expect(values[10]).toBe(0);
    expect(values[5]).toBe(128);
    for (let i = 1; i < values.length; i++) {
      const step = (values[i - 1] ?? 0) - (values[i] ?? 0);
      expect(step === 25 || step === 26).toBe(true); // 25.5 per step, rounded
    }
  });

  it("poster carries both spot hues for the separation to find", () => {
    const sun = at("plate_botanical_duo", 380, 420);
    expect(sun[0]).toBeGreaterThan(180);
    expect(sun[2]).toBeLessThan(90);
    const cobalt = at("plate_botanical_duo", 800, 590);
    expect(cobalt[2]).toBeGreaterThan(180);
    expect(cobalt[0]).toBeLessThan(80);
  });

  it("registration grid has crisp 1 px checkers", () => {
    // 1 px checker block spans (64, 368)-(152, 456); probe inside its hairline frame.
    expect(at("plate_arch_grid", 70, 372)[0]).toBeLessThan(32);
    expect(at("plate_arch_grid", 71, 372)[0]).toBeGreaterThan(224);
    expect(at("plate_arch_grid", 71, 373)[0]).toBeLessThan(32);
    expect(at("plate_arch_grid", 72, 373)[0]).toBeGreaterThan(224);
  });
});
