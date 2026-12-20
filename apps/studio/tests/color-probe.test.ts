import { hexToLinearRgba } from "@inkgraph/graph-core";
import { describe, expect, it } from "vitest";

import {
  formatHex,
  formatOklab,
  formatSrgb,
  hexToSrgb8,
  linearRgbToOklab,
  linearRgbToSrgb8,
  linearToSrgb,
  oklabToLinearRgb,
  probeSrgb8Pixel,
  readRgba8Pixel,
  srgb8ToHex,
  srgb8ToLinearRgb,
  srgbToLinear,
  type Rgb,
} from "../src/lib/color-probe";
import { STUDIO_SHADERS } from "../src/lib/shaders";

const EPS = 1e-9;

describe("sRGB transfer function", () => {
  it("maps the endpoints exactly", () => {
    expect(srgbToLinear(0)).toBe(0);
    expect(srgbToLinear(1)).toBeCloseTo(1, 12);
    expect(linearToSrgb(0)).toBe(0);
    expect(linearToSrgb(1)).toBeCloseTo(1, 12);
  });

  it("uses the linear segment at and below the 0.04045 knee", () => {
    expect(srgbToLinear(0.04045)).toBeCloseTo(0.04045 / 12.92, 15);
    expect(srgbToLinear(0.02)).toBeCloseTo(0.02 / 12.92, 15);
    expect(linearToSrgb(0.002)).toBeCloseTo(0.002 * 12.92, 15);
  });

  it("clamps negative inputs to zero like the GLSL max(c, 0.0)", () => {
    expect(srgbToLinear(-0.5)).toBe(0);
    expect(linearToSrgb(-0.5)).toBe(0);
  });

  it("decodes mid gray #808080 to ~0.2158 linear", () => {
    const [r, g, b] = srgb8ToLinearRgb([128, 128, 128]);
    expect(r).toBeCloseTo(0.21586050011389926, 12);
    expect(g).toBe(r);
    expect(b).toBe(r);
  });

  it("round-trips every 8-bit value through linear light", () => {
    for (let v = 0; v <= 255; v++) {
      const lin = srgb8ToLinearRgb([v, v, v]);
      expect(linearRgbToSrgb8(lin)).toEqual([v, v, v]);
    }
  });

  it("agrees with graph-core's hexToLinearRgba (the palette uniforms the kernels receive)", () => {
    for (const hex of ["#FF3B1D", "#1E40FF", "#B8FF00", "#111111", "#F3EFE6"]) {
      const [r, g, b] = hexToLinearRgba(hex);
      const ours = srgb8ToLinearRgb(hexToSrgb8(hex));
      expect(ours[0]).toBeCloseTo(r, 12);
      expect(ours[1]).toBeCloseTo(g, 12);
      expect(ours[2]).toBeCloseTo(b, 12);
    }
  });

  it("rejects non-byte channels", () => {
    expect(() => srgb8ToLinearRgb([256, 0, 0])).toThrow(RangeError);
    expect(() => srgb8ToLinearRgb([1.5, 0, 0])).toThrow(RangeError);
    expect(() => srgb8ToHex([-1, 0, 0])).toThrow(RangeError);
  });
});

describe("OKLab", () => {
  it("puts white at L = 1 and black at L = 0, both achromatic", () => {
    const white = linearRgbToOklab([1, 1, 1]);
    expect(white.L).toBeCloseTo(1, 6);
    expect(white.a).toBeCloseTo(0, 6);
    expect(white.b).toBeCloseTo(0, 6);
    expect(linearRgbToOklab([0, 0, 0])).toEqual({ L: 0, a: 0, b: 0 });
  });

  it("keeps neutral grays on the achromatic axis", () => {
    for (const v of [16, 64, 128, 192, 240]) {
      const lab = linearRgbToOklab(srgb8ToLinearRgb([v, v, v]));
      expect(Math.abs(lab.a)).toBeLessThan(1e-6);
      expect(Math.abs(lab.b)).toBeLessThan(1e-6);
    }
  });

  it("matches Ottosson's reference value for sRGB red", () => {
    const lab = linearRgbToOklab([1, 0, 0]);
    expect(lab.L).toBeCloseTo(0.627955, 5);
    expect(lab.a).toBeCloseTo(0.224863, 5);
    expect(lab.b).toBeCloseTo(0.125846, 5);
  });

  it("reads the fluoro red and cobalt spot inks", () => {
    const red = probeSrgb8Pixel([255, 59, 29, 255]);
    expect(red.hex).toBe("#FF3B1D");
    expect(red.oklab.L).toBeCloseTo(0.652912, 5);
    expect(red.oklab.a).toBeCloseTo(0.199563, 5);
    expect(red.oklab.b).toBeCloseTo(0.122572, 5);
    expect(red.chroma).toBeCloseTo(0.234199, 5);
    expect(red.hueDeg).toBeCloseTo(31.558, 2);

    const blue = probeSrgb8Pixel([30, 64, 255, 255]);
    expect(blue.hex).toBe("#1E40FF");
    expect(blue.oklab.L).toBeCloseTo(0.505737, 5);
    expect(blue.oklab.a).toBeCloseTo(-0.019305, 5);
    expect(blue.oklab.b).toBeCloseTo(-0.276272, 5);
    expect(blue.hueDeg).toBeCloseTo(266.003, 2);
  });

  it("uses the same matrix coefficients as shader-lib's color.glsl", () => {
    // Pull the 18 constants out of linearRgbToOklab() in the bundled GLSL and evaluate them here.
    const glsl = STUDIO_SHADERS["common/color.glsl"] ?? "";
    const body = /vec3 linearRgbToOklab\(vec3 c\) \{([\s\S]*?)\n\}/.exec(glsl)?.[1] ?? "";
    const coeffs = [...body.matchAll(/(-?)\s*(\d+\.\d+)\s*\*/g)].map((m) => Number(`${m[1]}${m[2]}`));
    expect(coeffs).toHaveLength(18);
    const m1 = coeffs.slice(0, 9);
    const m2 = coeffs.slice(9, 18);
    const glslOklab = (c: Rgb): [number, number, number] => {
      const lms = [0, 1, 2].map((row) => (m1[row * 3] ?? 0) * c[0] + (m1[row * 3 + 1] ?? 0) * c[1] + (m1[row * 3 + 2] ?? 0) * c[2]);
      const l = lms.map(Math.cbrt);
      return [0, 1, 2].map((row) => (m2[row * 3] ?? 0) * (l[0] ?? 0) + (m2[row * 3 + 1] ?? 0) * (l[1] ?? 0) + (m2[row * 3 + 2] ?? 0) * (l[2] ?? 0)) as [number, number, number];
    };
    for (const hex of ["#FF3B1D", "#1E40FF", "#B8FF00", "#F3EFE6", "#524E46"]) {
      const lin = srgb8ToLinearRgb(hexToSrgb8(hex));
      const ours = linearRgbToOklab(lin);
      const [L, a, b] = glslOklab(lin);
      expect(ours.L).toBeCloseTo(L, 12);
      expect(ours.a).toBeCloseTo(a, 12);
      expect(ours.b).toBeCloseTo(b, 12);
    }
  });

  it("round-trips through oklabToLinearRgb", () => {
    for (const rgb of [
      [1, 0.0437, 0.0123],
      [0.013, 0.0513, 1],
      [0.5, 0.5, 0.5],
      [0.2, 0.7, 0.1],
    ] as const) {
      const back = oklabToLinearRgb(linearRgbToOklab(rgb));
      back.forEach((v, i) => expect(v).toBeCloseTo(rgb[i] ?? 0, 6));
    }
  });
});

describe("probe and formatting", () => {
  it("reports alpha and treats achromatic pixels as hue 0", () => {
    const p = probeSrgb8Pixel([128, 128, 128, 128]);
    expect(p.alpha).toBeCloseTo(128 / 255, 12);
    expect(p.hueDeg).toBe(0);
    expect(p.chroma).toBeLessThan(1e-6);
  });

  it("formats hex, sRGB and OKLab readouts with fixed widths", () => {
    expect(srgb8ToHex([255, 59, 29])).toBe("#FF3B1D");
    expect(srgb8ToHex([0, 10, 255])).toBe("#000AFF");
    expect(formatHex("#ff3b1d")).toBe("#FF3B1D");
    expect(formatHex("1e40ff")).toBe("#1E40FF");
    expect(formatHex([243, 239, 230])).toBe("#F3EFE6");
    expect(() => formatHex("#F3EF")).toThrow();
    expect(formatSrgb([255, 59, 29, 255])).toBe("R 255  G 059  B 029");
    expect(formatSrgb([255, 59, 29, 128])).toBe("R 255  G 059  B 029  A 128");
    expect(formatSrgb([1, 2, 3])).toBe("R 001  G 002  B 003");
    expect(formatOklab(probeSrgb8Pixel([255, 59, 29, 255]).oklab)).toBe("L 0.6529  a +0.1996  b +0.1226");
    expect(formatOklab(probeSrgb8Pixel([30, 64, 255, 255]).oklab, 3)).toBe("L 0.506  a -0.019  b -0.276");
    // Tiny negative residue on white must not print as "-0.0000".
    expect(formatOklab({ L: 1, a: -1e-9, b: 3e-8 })).toBe("L 1.0000  a +0.0000  b +0.0000");
  });
});

describe("readRgba8Pixel", () => {
  // 3x2 image, top row first: row 0 = red, green, blue; row 1 = white, gray, black.
  const W = 3;
  const H = 2;
  const topDown = new Uint8Array([
    255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255,
    255, 255, 255, 255, 128, 128, 128, 200, 0, 0, 0, 255,
  ]);
  // The same image as WebGL2 readPixels returns it: bottom row first.
  const bottomUp = new Uint8Array([...topDown.subarray(W * 4), ...topDown.subarray(0, W * 4)]);

  it("reads top-row-first buffers at canvas coordinates", () => {
    expect(readRgba8Pixel(topDown, W, H, 0, 0)).toEqual([255, 0, 0, 255]);
    expect(readRgba8Pixel(topDown, W, H, 2, 0)).toEqual([0, 0, 255, 255]);
    expect(readRgba8Pixel(topDown, W, H, 1, 1)).toEqual([128, 128, 128, 200]);
  });

  it("flips bottom-up readPixels buffers so the same canvas point gives the same pixel", () => {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        expect(readRgba8Pixel(bottomUp, W, H, x, y, "bottom-up")).toEqual(readRgba8Pixel(topDown, W, H, x, y, "top-down"));
      }
    }
    expect(readRgba8Pixel(bottomUp, W, H, 0, 0, "bottom-up")).toEqual([255, 0, 0, 255]);
    expect(readRgba8Pixel(bottomUp, W, H, 2, 1, "bottom-up")).toEqual([0, 0, 0, 255]);
  });

  it("floors fractional coordinates to the pixel they fall in", () => {
    expect(readRgba8Pixel(topDown, W, H, 2.999, 0.999)).toEqual([0, 0, 255, 255]);
    expect(readRgba8Pixel(topDown, W, H, 0.5, 1.5)).toEqual([255, 255, 255, 255]);
  });

  it("returns null outside the image and for non-finite coordinates", () => {
    for (const [x, y] of [
      [-0.001, 0],
      [0, -1],
      [3, 0],
      [0, 2],
      [2.5, 2],
      [Number.NaN, 0],
      [0, Number.POSITIVE_INFINITY],
    ] as const) {
      expect(readRgba8Pixel(topDown, W, H, x, y)).toBeNull();
      expect(readRgba8Pixel(bottomUp, W, H, x, y, "bottom-up")).toBeNull();
    }
  });

  it("rejects buffers too small for the stated size and invalid sizes", () => {
    expect(() => readRgba8Pixel(topDown.subarray(0, 20), W, H, 0, 0)).toThrow(RangeError);
    expect(() => readRgba8Pixel(topDown, 0, H, 0, 0)).toThrow(RangeError);
    expect(() => readRgba8Pixel(topDown, 1.5, H, 0, 0)).toThrow(RangeError);
  });

  it("accepts Uint8ClampedArray (ImageData.data)", () => {
    expect(readRgba8Pixel(new Uint8ClampedArray(topDown), W, H, 1, 0)).toEqual([0, 255, 0, 255]);
  });

  it("keeps EPS-level agreement between the probe and linear values", () => {
    const px = readRgba8Pixel(topDown, W, H, 1, 1);
    expect(px).not.toBeNull();
    if (px === null) return;
    const probe = probeSrgb8Pixel(px);
    expect(Math.abs((probe.linear[0] ?? 0) - srgbToLinear(128 / 255))).toBeLessThan(EPS);
  });
});
