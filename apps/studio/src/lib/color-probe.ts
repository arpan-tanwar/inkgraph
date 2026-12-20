/**
 * Pixel probe color math: sRGB bytes -> linear light -> OKLab.
 *
 * Mirrors `packages/shader-lib/shaders/common/color.glsl` term for term
 * (same piecewise sRGB transfer function, same Ottosson 2020 matrices), so
 * the numbers the probe shows are the numbers the kernels compute with.
 * Pure TypeScript with no DOM or WebGL dependency.
 */

/** Three channels: `[r, g, b]`. */
export type Rgb = readonly [number, number, number];
/** Four 8-bit channels: `[r, g, b, a]`, each an integer in 0..255. */
export type Rgba8 = readonly [number, number, number, number];

export interface Oklab {
  /** Perceptual lightness, 0 (black) to 1 (white). */
  readonly L: number;
  /** Green (-) to red (+). */
  readonly a: number;
  /** Blue (-) to yellow (+). */
  readonly b: number;
}

/** Everything the probe reports about one pixel. */
export interface PixelProbe {
  readonly rgba8: Rgba8;
  /** `#RRGGBB`, uppercase. */
  readonly hex: string;
  /** Straight alpha, 0..1. */
  readonly alpha: number;
  /** Linear-light sRGB primaries, 0..1. */
  readonly linear: Rgb;
  readonly oklab: Oklab;
  /** OKLCh chroma `sqrt(a^2 + b^2)`. */
  readonly chroma: number;
  /** OKLCh hue in degrees, [0, 360). 0 for achromatic pixels. */
  readonly hueDeg: number;
}

/**
 * How rows are stored in a pixel buffer:
 * - `top-down`: row 0 is the top of the image (raw images, `ImageData`,
 *   `RawImageData` resources, the sample plates).
 * - `bottom-up`: row 0 is the bottom (WebGL2 `readPixels` from a framebuffer).
 */
export type RowOrder = "top-down" | "bottom-up";

// ---------------------------------------------------------------------------
// sRGB transfer function (IEC 61966-2-1), as in color.glsl
// ---------------------------------------------------------------------------

/** Decode one sRGB-encoded channel in [0, 1] to linear light (`srgbToLinear`). */
export function srgbToLinear(c: number): number {
  const x = Math.max(c, 0);
  return x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
}

/** Encode one linear-light channel to sRGB in [0, 1] (`linearToSrgb`). */
export function linearToSrgb(c: number): number {
  const x = Math.max(c, 0);
  return x <= 0.0031308 ? x * 12.92 : 1.055 * Math.pow(x, 1 / 2.4) - 0.055;
}

function assertByte(value: number, name: string): void {
  if (!Number.isInteger(value) || value < 0 || value > 255) {
    throw new RangeError(`${name} must be an integer in 0..255, got ${value}`);
  }
}

/** 8-bit sRGB `[r, g, b]` to linear-light `[r, g, b]` in 0..1. */
export function srgb8ToLinearRgb(rgb: Rgb): Rgb {
  const [r, g, b] = rgb;
  assertByte(r, "r");
  assertByte(g, "g");
  assertByte(b, "b");
  return [srgbToLinear(r / 255), srgbToLinear(g / 255), srgbToLinear(b / 255)];
}

/** Linear-light `[r, g, b]` to 8-bit sRGB, clamped and rounded to nearest. */
export function linearRgbToSrgb8(rgb: Rgb): Rgb {
  const enc = (c: number): number => Math.round(Math.min(Math.max(linearToSrgb(c), 0), 1) * 255);
  return [enc(rgb[0]), enc(rgb[1]), enc(rgb[2])];
}

// ---------------------------------------------------------------------------
// OKLab (Bjorn Ottosson, 2020), as in color.glsl
// ---------------------------------------------------------------------------

/** Linear-light sRGB primaries to OKLab (`linearRgbToOklab`). */
export function linearRgbToOklab(rgb: Rgb): Oklab {
  const [r, g, b] = rgb;
  const l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b;
  const m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b;
  const s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b;
  // inkCbrt: sign(x) * pow(abs(x), 1/3). Math.cbrt is the same function, exactly rounded.
  const l_ = Math.cbrt(l);
  const m_ = Math.cbrt(m);
  const s_ = Math.cbrt(s);
  return {
    L: 0.2104542553 * l_ + 0.793617785 * m_ - 0.0040720468 * s_,
    a: 1.9779984951 * l_ - 2.428592205 * m_ + 0.4505937099 * s_,
    b: 0.0259040371 * l_ + 0.7827717662 * m_ - 0.808675766 * s_,
  };
}

/** OKLab back to linear-light sRGB primaries (`oklabToLinearRgb`). Not clamped. */
export function oklabToLinearRgb(lab: Oklab): Rgb {
  const l_ = lab.L + 0.3963377774 * lab.a + 0.2158037573 * lab.b;
  const m_ = lab.L - 0.1055613458 * lab.a - 0.0638541728 * lab.b;
  const s_ = lab.L - 0.0894841775 * lab.a - 1.291485548 * lab.b;
  const l = l_ * l_ * l_;
  const m = m_ * m_ * m_;
  const s = s_ * s_ * s_;
  return [
    4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
    -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
    -0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s,
  ];
}

// ---------------------------------------------------------------------------
// Hex
// ---------------------------------------------------------------------------

const HEX_PATTERN = /^#?([0-9A-Fa-f]{6})$/;

/** 8-bit sRGB `[r, g, b]` to `#RRGGBB` (uppercase). */
export function srgb8ToHex(rgb: Rgb): string {
  const [r, g, b] = rgb;
  assertByte(r, "r");
  assertByte(g, "g");
  assertByte(b, "b");
  const two = (v: number): string => v.toString(16).toUpperCase().padStart(2, "0");
  return `#${two(r)}${two(g)}${two(b)}`;
}

/** `#RRGGBB` (or `RRGGBB`) to 8-bit sRGB `[r, g, b]`. Throws on anything else. */
export function hexToSrgb8(hex: string): Rgb {
  const match = HEX_PATTERN.exec(hex);
  const digits = match?.[1];
  if (digits === undefined) throw new Error(`not a #RRGGBB color: ${JSON.stringify(hex)}`);
  const at = (i: number): number => Number.parseInt(digits.slice(i, i + 2), 16);
  return [at(0), at(2), at(4)];
}

// ---------------------------------------------------------------------------
// Probe
// ---------------------------------------------------------------------------

/** Chroma below this is reported as achromatic (hue 0). */
const ACHROMATIC_CHROMA = 1e-4;

/** Full probe readout for one straight-alpha sRGB RGBA8 pixel. */
export function probeSrgb8Pixel(rgba: Rgba8): PixelProbe {
  const [r, g, b, a] = rgba;
  assertByte(a, "a");
  const linear = srgb8ToLinearRgb([r, g, b]);
  const oklab = linearRgbToOklab(linear);
  const chroma = Math.hypot(oklab.a, oklab.b);
  let hueDeg = 0;
  if (chroma >= ACHROMATIC_CHROMA) {
    hueDeg = (Math.atan2(oklab.b, oklab.a) * 180) / Math.PI;
    if (hueDeg < 0) hueDeg += 360;
  }
  return {
    rgba8: [r, g, b, a],
    hex: srgb8ToHex([r, g, b]),
    alpha: a / 255,
    linear,
    oklab,
    chroma,
    hueDeg,
  };
}

// ---------------------------------------------------------------------------
// Formatting (fixed width, for the telemetry bar)
// ---------------------------------------------------------------------------

/** Format with a fixed number of decimals and an explicit sign, so columns line up. */
function signed(v: number, digits: number): string {
  const fixed = v.toFixed(digits);
  if (Number(fixed) === 0) return `+${(0).toFixed(digits)}`; // no "-0.0000"
  return v < 0 ? fixed : `+${fixed}`;
}

/** `L 0.6280  a +0.2249  b +0.1258` style readout. */
export function formatOklab(lab: Oklab, digits = 4): string {
  return `L ${Math.max(0, lab.L).toFixed(digits)}  a ${signed(lab.a, digits)}  b ${signed(lab.b, digits)}`;
}

/** Normalizes to `#RRGGBB` uppercase. Accepts a hex string or 8-bit `[r, g, b]`. */
export function formatHex(color: string | Rgb): string {
  return typeof color === "string" ? srgb8ToHex(hexToSrgb8(color)) : srgb8ToHex(color);
}

/** `R 255  G 059  B 029` style readout (alpha appended as `A 255` when given and not opaque). */
export function formatSrgb(rgba: Rgb | Rgba8): string {
  const pad = (v: number): string => String(v).padStart(3, "0");
  const base = `R ${pad(rgba[0])}  G ${pad(rgba[1])}  B ${pad(rgba[2])}`;
  const alpha = rgba.length === 4 ? rgba[3] : 255;
  return alpha === 255 ? base : `${base}  A ${pad(alpha)}`;
}

// ---------------------------------------------------------------------------
// Buffer sampling
// ---------------------------------------------------------------------------

/**
 * Read one RGBA8 pixel at canvas coordinates (origin top-left, y down, as
 * pointer events report them). Fractional coordinates are floored to the
 * pixel they fall in. Returns `null` outside the image.
 *
 * `rowOrder` describes the buffer, not the coordinates: pass `"bottom-up"`
 * for bytes from WebGL2 `readPixels`, whose first row is the bottom of the
 * framebuffer, and `"top-down"` (default) for raw images and `ImageData`.
 */
export function readRgba8Pixel(
  buffer: Uint8Array | Uint8ClampedArray,
  width: number,
  height: number,
  canvasX: number,
  canvasY: number,
  rowOrder: RowOrder = "top-down",
): Rgba8 | null {
  if (!Number.isInteger(width) || !Number.isInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`image size must be positive integers, got ${width}x${height}`);
  }
  if (buffer.length < width * height * 4) {
    throw new RangeError(`buffer holds ${buffer.length} bytes, a ${width}x${height} RGBA8 image needs ${width * height * 4}`);
  }
  if (!Number.isFinite(canvasX) || !Number.isFinite(canvasY)) return null;
  const x = Math.floor(canvasX);
  const y = Math.floor(canvasY);
  if (x < 0 || y < 0 || x >= width || y >= height) return null;
  const row = rowOrder === "top-down" ? y : height - 1 - y;
  const i = (row * width + x) * 4;
  return [buffer[i] ?? 0, buffer[i + 1] ?? 0, buffer[i + 2] ?? 0, buffer[i + 3] ?? 0];
}
