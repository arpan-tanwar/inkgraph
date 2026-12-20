/**
 * Procedural sample plates: the source images the studio prints with, drawn
 * in code so the repo carries no binary assets.
 *
 * Each plate is raw RGBA8 bytes, sRGB-encoded, straight alpha (always 255),
 * top row first: exactly the `RawImageData` layout `InkGraphRenderer.
 * setImageResource` uploads without conversion. Generation is pure
 * arithmetic (no `Math.random`, no Canvas, no DOM), so the same id always
 * yields the same bytes, in the browser and in Node tests alike.
 *
 * Shapes are drawn as signed distance fields with a one-pixel analytic
 * coverage ramp, so edges are anti-aliased but integer-aligned rectangles
 * stay perfectly crisp.
 */

export type SamplePlateId = "plate_botanical_duo" | "plate_step_wedge" | "plate_arch_grid";

export interface SamplePlateInfo {
  readonly id: SamplePlateId;
  /** Panel label, e.g. `01 // POSTER_DUO`. */
  readonly label: string;
  readonly description: string;
  readonly width: number;
  readonly height: number;
}

/** A generated plate: RGBA8, sRGB-encoded, straight alpha, top row first, tightly packed. */
export interface SamplePlate extends SamplePlateInfo {
  readonly data: Uint8Array;
}

export const PLATE_WIDTH = 960;
export const PLATE_HEIGHT = 720;

export const SAMPLE_PLATES: readonly SamplePlateInfo[] = [
  {
    id: "plate_botanical_duo",
    label: "01 // POSTER_DUO",
    description:
      "Modernist two-color poster: a shaded vermilion sun cut by widening paper stripes, a cobalt gradient block, a charcoal diagonal, set-text bars and corner registration targets.",
    width: PLATE_WIDTH,
    height: PLATE_HEIGHT,
  },
  {
    id: "plate_step_wedge",
    label: "02 // STEP_WEDGE",
    description:
      "Darkroom calibration chart: 11-step neutral wedge, continuous gray, CMY and spot ramps, highlight/shadow dot patches, a Siemens star and a zone-plate frequency chirp for moire and dot gain.",
    width: PLATE_WIDTH,
    height: PLATE_HEIGHT,
  },
  {
    id: "plate_arch_grid",
    label: "03 // REG_GRID",
    description:
      "Registration grid: isometric drafting lines, 45 degree hairlines, 1-16 px checkerboards, a red/cobalt bullseye, crop marks, 256 px tile seams and bars bleeding off every edge.",
    width: PLATE_WIDTH,
    height: PLATE_HEIGHT,
  },
];

export const SAMPLE_PLATE_IDS: readonly SamplePlateId[] = SAMPLE_PLATES.map((p) => p.id);

export const DEFAULT_SAMPLE_PLATE_ID: SamplePlateId = "plate_botanical_duo";

export function isSamplePlateId(value: string): value is SamplePlateId {
  return (SAMPLE_PLATE_IDS as readonly string[]).includes(value);
}

export function getSamplePlateInfo(id: SamplePlateId): SamplePlateInfo {
  const info = SAMPLE_PLATES.find((p) => p.id === id);
  if (info === undefined) throw new Error(`unknown sample plate ${id}`);
  return info;
}

/** Generate one plate. Pure and deterministic; callers that reuse a plate should cache it. */
export function generateSamplePlate(id: SamplePlateId): SamplePlate {
  const info = getSamplePlateInfo(id);
  const raster = new Raster(info.width, info.height, PAINT[id].background);
  PAINT[id].draw(raster);
  return { ...info, data: raster.toRgba8() };
}

/** Generate every plate, in `SAMPLE_PLATES` order. */
export function generateAllSamplePlates(): SamplePlate[] {
  return SAMPLE_PLATE_IDS.map(generateSamplePlate);
}

// ---------------------------------------------------------------------------
// Raster toolkit
// ---------------------------------------------------------------------------

/** sRGB-encoded color, channels in 0..1. */
type Rgb = readonly [number, number, number];

/** Pixel-space bounds: [x0, x1) x [y0, y1). Clipped to the raster. */
interface Bounds {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

type Blend = "normal" | "multiply";

/** Coverage in 0..1 at a pixel center. */
type CoverageFn = (x: number, y: number) => number;
type ColorFn = (x: number, y: number) => Rgb;

class Raster {
  readonly width: number;
  readonly height: number;
  readonly #r: Float64Array;
  readonly #g: Float64Array;
  readonly #b: Float64Array;

  constructor(width: number, height: number, background: Rgb) {
    this.width = width;
    this.height = height;
    const n = width * height;
    this.#r = new Float64Array(n).fill(background[0]);
    this.#g = new Float64Array(n).fill(background[1]);
    this.#b = new Float64Array(n).fill(background[2]);
  }

  /** The whole raster as bounds. */
  get full(): Bounds {
    return { x0: 0, y0: 0, x1: this.width, y1: this.height };
  }

  /**
   * Composite `color` over every pixel in `bounds`, weighted by `coverage`
   * (sampled at pixel centers) times `opacity`.
   */
  paint(bounds: Bounds, color: Rgb | ColorFn, coverage: CoverageFn, opacity = 1, blend: Blend = "normal"): void {
    const x0 = Math.max(0, Math.floor(bounds.x0));
    const y0 = Math.max(0, Math.floor(bounds.y0));
    const x1 = Math.min(this.width, Math.ceil(bounds.x1));
    const y1 = Math.min(this.height, Math.ceil(bounds.y1));
    const r = this.#r;
    const g = this.#g;
    const b = this.#b;
    for (let y = y0; y < y1; y++) {
      const py = y + 0.5;
      for (let x = x0; x < x1; x++) {
        const px = x + 0.5;
        const a = coverage(px, py) * opacity;
        if (a <= 0) continue;
        const c = typeof color === "function" ? color(px, py) : color;
        const i = y * this.width + x;
        if (blend === "multiply") {
          r[i] = (r[i] ?? 0) * (1 - a + a * c[0]);
          g[i] = (g[i] ?? 0) * (1 - a + a * c[1]);
          b[i] = (b[i] ?? 0) * (1 - a + a * c[2]);
        } else {
          r[i] = (r[i] ?? 0) + ((c[0] - (r[i] ?? 0)) * a);
          g[i] = (g[i] ?? 0) + ((c[1] - (g[i] ?? 0)) * a);
          b[i] = (b[i] ?? 0) + ((c[2] - (b[i] ?? 0)) * a);
        }
      }
    }
  }

  /** Quantize to RGBA8 (round to nearest), alpha 255, top row first. */
  toRgba8(): Uint8Array {
    const n = this.width * this.height;
    const out = new Uint8Array(n * 4);
    const q = (v: number): number => Math.round(clamp01(v) * 255);
    for (let i = 0; i < n; i++) {
      const o = i * 4;
      out[o] = q(this.#r[i] ?? 0);
      out[o + 1] = q(this.#g[i] ?? 0);
      out[o + 2] = q(this.#b[i] ?? 0);
      out[o + 3] = 255;
    }
    return out;
  }
}

// --- Math helpers -----------------------------------------------------------

const DEG = Math.PI / 180;

function clamp01(v: number): number {
  return v < 0 ? 0 : v > 1 ? 1 : v;
}

function mix(a: Rgb, b: Rgb, t: number): Rgb {
  const k = clamp01(t);
  return [a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k, a[2] + (b[2] - a[2]) * k];
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3 - 2 * t);
}

function gray(v: number): Rgb {
  return [v, v, v];
}

function hex(h: string): Rgb {
  const n = Number.parseInt(h.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** Signed distance (negative inside) to coverage, with a one-pixel ramp. */
function aa(d: number): number {
  return clamp01(0.5 - d);
}

function sdCircle(px: number, py: number, cx: number, cy: number, r: number): number {
  return Math.hypot(px - cx, py - cy) - r;
}

/** Axis-aligned box [x0, x1] x [y0, y1]. */
function sdBox(px: number, py: number, x0: number, y0: number, x1: number, y1: number): number {
  const qx = Math.abs(px - (x0 + x1) / 2) - (x1 - x0) / 2;
  const qy = Math.abs(py - (y0 + y1) / 2) - (y1 - y0) / 2;
  return Math.hypot(Math.max(qx, 0), Math.max(qy, 0)) + Math.min(Math.max(qx, qy), 0);
}

/** Box of half-extents (hx, hy) centered at (cx, cy), rotated by `angleDeg`. */
function sdRotatedBox(px: number, py: number, cx: number, cy: number, hx: number, hy: number, angleDeg: number): number {
  const c = Math.cos(-angleDeg * DEG);
  const s = Math.sin(-angleDeg * DEG);
  const dx = px - cx;
  const dy = py - cy;
  return sdBox(dx * c - dy * s, dx * s + dy * c, -hx, -hy, hx, hy);
}

/** Distance from p to the segment ab. */
function distSegment(px: number, py: number, ax: number, ay: number, bx: number, by: number): number {
  const vx = bx - ax;
  const vy = by - ay;
  const t = clamp01(((px - ax) * vx + (py - ay) * vy) / (vx * vx + vy * vy));
  return Math.hypot(px - (ax + vx * t), py - (ay + vy * t));
}

/**
 * Distance to the nearest of a family of parallel lines with spacing
 * `pitch`, running at `angleDeg` (0 = horizontal) through `(ox, oy)`.
 */
function distLineFamily(px: number, py: number, angleDeg: number, pitch: number, ox = 0, oy = 0): number {
  const nx = -Math.sin(angleDeg * DEG);
  const ny = Math.cos(angleDeg * DEG);
  const t = (px - ox) * nx + (py - oy) * ny;
  const f = ((t % pitch) + pitch) % pitch;
  return Math.min(f, pitch - f);
}

/** Bounds of a circle, padded by one pixel for the AA ramp. */
function circleBounds(cx: number, cy: number, r: number): Bounds {
  return { x0: cx - r - 1, y0: cy - r - 1, x1: cx + r + 1, y1: cy + r + 1 };
}

function rectBounds(x0: number, y0: number, x1: number, y1: number, pad = 1): Bounds {
  return { x0: x0 - pad, y0: y0 - pad, x1: x1 + pad, y1: y1 + pad };
}

/** 32-bit integer hash (murmur3 finalizer). Deterministic stand-in for randomness. */
function hash32(n: number): number {
  let x = Math.imul(n ^ 0x9e3779b9, 0x85ebca6b);
  x ^= x >>> 13;
  x = Math.imul(x, 0xc2b2ae35);
  x ^= x >>> 16;
  return x >>> 0;
}

// --- Reusable marks ---------------------------------------------------------

function fillRect(raster: Raster, x0: number, y0: number, x1: number, y1: number, color: Rgb | ColorFn, opacity = 1, blend: Blend = "normal"): void {
  raster.paint(rectBounds(x0, y0, x1, y1), color, (x, y) => aa(sdBox(x, y, x0, y0, x1, y1)), opacity, blend);
}

/** Printer's registration target: ring plus crosshair, stroke 1.5 px. */
function registrationTarget(raster: Raster, cx: number, cy: number, color: Rgb, size = 18): void {
  const r = size * 0.55;
  const half = 0.75;
  raster.paint(circleBounds(cx, cy, size), color, (x, y) => {
    const ring = Math.abs(sdCircle(x, y, cx, cy, r)) - half;
    const h = distSegment(x, y, cx - size, cy, cx + size, cy) - half;
    const v = distSegment(x, y, cx, cy - size, cx, cy + size) - half;
    return aa(Math.min(ring, h, v));
  });
}

/** Rows of word-like bars, as set text looks from across the room. */
function textBlock(raster: Raster, x0: number, y0: number, x1: number, lines: number, lineHeight: number, pitch: number, seed: number, color: Rgb): void {
  for (let line = 0; line < lines; line++) {
    const y = y0 + line * pitch;
    // The last line of a paragraph is short, like real text.
    const limit = line === lines - 1 ? x0 + (x1 - x0) * 0.45 : x1;
    let x = x0;
    let word = 0;
    while (x < limit) {
      const w = 8 + (hash32(seed * 7919 + line * 131 + word) % 41);
      const end = Math.min(x + w, limit);
      if (end - x >= 4) fillRect(raster, x, y, end, y + lineHeight, color);
      x = end + 6;
      word++;
    }
  }
}

// ---------------------------------------------------------------------------
// Palettes
// ---------------------------------------------------------------------------

const POSTER_PAPER = hex("#F4EFE6");
const VERMILION = hex("#EC4A2E");
const VERMILION_HI = hex("#FFD9CB");
const VERMILION_LO = hex("#8F1F12");
const COBALT = hex("#1F3FD6");
const COBALT_HI = hex("#C9D5FF");
const CHARCOAL = hex("#24242A");

const CHART_WHITE = hex("#FAFAF7");
const CHART_BLACK = hex("#101010");
const PROCESS_CYAN = hex("#00AEEF");
const PROCESS_MAGENTA = hex("#EC008C");
const PROCESS_YELLOW = hex("#FFF200");
const SPOT_RED = hex("#FF3B1D");
const SPOT_BLUE = hex("#1E40FF");

const DRAFT_PAPER = hex("#F6F3EC");
const DRAFT_LINE = hex("#9A968C");

// ---------------------------------------------------------------------------
// 01 // POSTER_DUO
// ---------------------------------------------------------------------------

function drawPosterDuo(r: Raster): void {
  const W = r.width;
  const H = r.height;

  // Headline rules and a set-text bar grid, top left.
  fillRect(r, 56, 40, 520, 52, CHARCOAL);
  fillRect(r, 56, 60, 520, 61, CHARCOAL);
  const bars = [1, 2, 3, 5, 8, 13, 8, 5, 3, 2, 1];
  let bx = 56;
  for (let i = 0; bx < 520; i++) {
    const w = bars[i % bars.length] ?? 1;
    fillRect(r, bx, 72, Math.min(bx + w, 520), 108, CHARCOAL);
    bx += w * 2 + 2;
  }

  // Set text above the cobalt block, top right.
  textBlock(r, 560, 48, 900, 7, 6, 11, 17, CHARCOAL);

  // Cobalt block: sky tint at the top to full cobalt at the bottom.
  const bx0 = 560;
  const by0 = 150;
  const bx1 = 900;
  const by1 = 610;
  fillRect(r, bx0, by0, bx1, by1, (_x, y) => mix(COBALT_HI, COBALT, smoothstep(by0, by1, y)));

  // The sun: a sphere-shaded disk, multiplied so it overprints the cobalt.
  const cx = 380;
  const cy = 390;
  const rad = 235;
  const hlx = 300;
  const hly = 300;
  const sunColor: ColorFn = (x, y) => {
    const t = clamp01(Math.hypot(x - hlx, y - hly) / (rad * 1.55));
    return t < 0.5 ? mix(VERMILION_HI, VERMILION, t / 0.5) : mix(VERMILION, VERMILION_LO, (t - 0.5) / 0.5);
  };
  r.paint(circleBounds(cx, cy, rad), sunColor, (x, y) => aa(sdCircle(x, y, cx, cy, rad)), 1, "multiply");

  // Widening paper stripes cut through the lower half of the sun.
  const gaps = [3, 5, 8, 11, 15, 20];
  let sy = 480;
  for (const g of gaps) {
    const y0 = sy;
    const y1 = sy + g;
    r.paint(
      rectBounds(cx - rad, y0, cx + rad, y1),
      POSTER_PAPER,
      (x, y) => Math.min(aa(sdCircle(x, y, cx, cy, rad + 1)), aa(sdBox(x, y, cx - rad - 2, y0, cx + rad + 2, y1))),
    );
    sy = y1 + 22;
  }

  // Charcoal diagonal band across the lower left, square-ended, clear of the corner target.
  const angle = -12;
  r.paint({ x0: 80, y0: 520, x1: 780, y1: H }, CHARCOAL, (x, y) => aa(sdRotatedBox(x, y, 440, 616, 335, 13, angle)));

  // Charcoal half-disk on the bottom edge with a paper ring inset.
  const hx = 760;
  const hy = H;
  r.paint(circleBounds(hx, hy, 92), CHARCOAL, (x, y) => aa(sdCircle(x, y, hx, hy, 92)));
  r.paint(circleBounds(hx, hy, 62), POSTER_PAPER, (x, y) => aa(Math.abs(sdCircle(x, y, hx, hy, 56)) - 4));

  // Corner registration targets.
  for (const [tx, ty] of [
    [30, 30],
    [W - 30, 30],
    [30, H - 30],
    [W - 30, H - 30],
  ] as const) {
    registrationTarget(r, tx, ty, CHARCOAL);
  }
}

// ---------------------------------------------------------------------------
// 02 // STEP_WEDGE
// ---------------------------------------------------------------------------

function drawStepWedge(r: Raster): void {
  const W = r.width;
  const H = r.height;
  const left = 40;
  const right = W - 40;

  // 11-step neutral wedge, paper white (step 0) to solid black (step 10), equal sRGB steps.
  const steps = 11;
  const patch = (right - left) / steps;
  for (let i = 0; i < steps; i++) {
    const x0 = Math.round(left + i * patch);
    const x1 = Math.round(left + (i + 1) * patch);
    fillRect(r, x0, 40, x1, 160, gray(1 - i / (steps - 1)));
    // Tick under each patch; every fifth step gets a long tick.
    const tick = i % 5 === 0 ? 14 : 7;
    const mid = Math.round((x0 + x1) / 2);
    fillRect(r, mid, 164, mid + 1, 164 + tick, CHART_BLACK);
  }
  // Hairline frame around the wedge.
  r.paint(rectBounds(left, 40, right, 160, 2), CHART_BLACK, (x, y) => aa(Math.abs(sdBox(x, y, left, 40, right, 160)) - 0.5));

  // Continuous neutral ramp.
  fillRect(r, left, 184, right, 216, (x) => gray(1 - (x - left) / (right - left)));

  // Continuous ink ramps, paper to solid: C, M, Y, spot red, spot blue.
  const inks = [PROCESS_CYAN, PROCESS_MAGENTA, PROCESS_YELLOW, SPOT_RED, SPOT_BLUE];
  inks.forEach((ink, i) => {
    const y0 = 232 + i * 44;
    fillRect(r, left, y0, right, y0 + 36, (x) => mix(CHART_WHITE, ink, (x - left) / (right - left)));
  });

  const cy = 592;
  const rad = 104;

  // Siemens star: 36 spoke pairs converging on the center (dot gain fills it in).
  const sx = 160;
  const spokes = 36;
  r.paint(circleBounds(sx, cy, rad), CHART_BLACK, (x, y) => {
    const dx = x - sx;
    const dy = y - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > rad + 0.5) return 0;
    const theta = Math.atan2(dy, dx);
    // Approximate signed distance to the spoke edge in pixels.
    const edge = (Math.sin(spokes * theta) * dist) / spokes;
    return Math.min(clamp01(0.5 + edge), aa(dist - rad));
  });
  r.paint(circleBounds(sx, cy, rad + 2), CHART_BLACK, (x, y) => aa(Math.abs(sdCircle(x, y, sx, cy, rad + 1)) - 0.75));

  // Highlight and shadow dot patches: 2%, 5%, 95%, 98% coverage.
  const coverages = [0.02, 0.05, 0.95, 0.98];
  coverages.forEach((c, i) => {
    const x0 = 320 + (i % 2) * 84;
    const y0 = 500 + Math.floor(i / 2) * 96;
    fillRect(r, x0, y0, x0 + 76, y0 + 84, gray(1 - c));
    r.paint(rectBounds(x0, y0, x0 + 76, y0 + 84, 2), CHART_BLACK, (x, y) => aa(Math.abs(sdBox(x, y, x0, y0, x0 + 76, y0 + 84)) - 0.5));
  });

  // Zone plate: phase k*r^2, local frequency rising to ~0.45 cycles/px at the rim.
  const zx = 720;
  const k = (0.45 * Math.PI) / rad;
  r.paint(circleBounds(zx, cy, rad), CHART_BLACK, (x, y) => {
    const dist = Math.hypot(x - zx, y - cy);
    if (dist > rad + 0.5) return 0;
    return (0.5 + 0.5 * Math.cos(k * dist * dist)) * aa(dist - rad);
  });
  r.paint(circleBounds(zx, cy, rad + 2), CHART_BLACK, (x, y) => aa(Math.abs(sdCircle(x, y, zx, cy, rad + 1)) - 0.75));

  // Small solid-ink chips between the dials.
  const chips = [SPOT_RED, SPOT_BLUE, CHART_BLACK];
  chips.forEach((ink, i) => {
    const y0 = 500 + i * 64;
    fillRect(r, 520, y0, 584, y0 + 52, ink);
  });

  for (const [tx, ty] of [
    [20, 20],
    [W - 20, 20],
    [20, H - 20],
    [W - 20, H - 20],
  ] as const) {
    registrationTarget(r, tx, ty, CHART_BLACK, 12);
  }
}

// ---------------------------------------------------------------------------
// 03 // REG_GRID
// ---------------------------------------------------------------------------

function drawArchGrid(r: Raster): void {
  const W = r.width;
  const H = r.height;

  // Isometric drafting underlay: 30, 150 and 90 degree line families.
  r.paint(r.full, DRAFT_LINE, (x, y) => {
    const d = Math.min(distLineFamily(x, y, 30, 48), distLineFamily(x, y, 150, 48), distLineFamily(x, y, 90, 48 * Math.cos(30 * DEG)));
    return aa(d - 0.5);
  }, 0.55);

  // 256 px tile seams (the renderer's default tile size), dashed cobalt.
  for (let t = 256; t < Math.max(W, H); t += 256) {
    if (t < W) r.paint({ x0: t - 1, y0: 0, x1: t + 1, y1: H }, SPOT_BLUE, (x, y) => (Math.floor(y / 6) % 2 === 0 ? aa(Math.abs(x - t) - 0.5) : 0));
    if (t < H) r.paint({ x0: 0, y0: t - 1, x1: W, y1: t + 1 }, SPOT_BLUE, (x, y) => (Math.floor(x / 6) % 2 === 0 ? aa(Math.abs(y - t) - 0.5) : 0));
  }

  // Panel of 45 degree hairlines (1 px on a 6 px pitch).
  const hp = { x0: 64, y0: 64, x1: 424, y1: 328 };
  fillRect(r, hp.x0, hp.y0, hp.x1, hp.y1, DRAFT_PAPER);
  r.paint(hp, CHART_BLACK, (x, y) => aa(distLineFamily(x, y, 45, 6) - 0.5) * aa(sdBox(x, y, hp.x0, hp.y0, hp.x1, hp.y1)));
  r.paint(rectBounds(hp.x0, hp.y0, hp.x1, hp.y1, 2), CHART_BLACK, (x, y) => aa(Math.abs(sdBox(x, y, hp.x0, hp.y0, hp.x1, hp.y1)) - 1));

  // Bullseye: alternating red and cobalt rings with a crosshair.
  const bx = 680;
  const by = 196;
  for (let i = 1; i <= 7; i++) {
    const ink = i % 2 === 0 ? SPOT_BLUE : SPOT_RED;
    const ringR = i * 18;
    r.paint(circleBounds(bx, by, ringR + 3), ink, (x, y) => aa(Math.abs(sdCircle(x, y, bx, by, ringR)) - 2.5), 1, "multiply");
  }
  r.paint(circleBounds(bx, by, 140), CHART_BLACK, (x, y) =>
    aa(Math.min(distSegment(x, y, bx - 140, by, bx + 140, by), distSegment(x, y, bx, by - 140, bx, by + 140)) - 0.5),
  );

  // Micro checkerboards: 1, 2, 4, 8 px black/white; 2, 4, 8, 16 px red/cobalt.
  const checker = (x0: number, y0: number, size: number, cell: number, a: Rgb, b: Rgb): void => {
    fillRect(r, x0, y0, x0 + size, y0 + size, (x, y) =>
      (Math.floor((x - x0) / cell) + Math.floor((y - y0) / cell)) % 2 === 0 ? a : b,
    );
    r.paint(rectBounds(x0, y0, x0 + size, y0 + size, 2), CHART_BLACK, (x, y) => aa(Math.abs(sdBox(x, y, x0, y0, x0 + size, y0 + size)) - 0.5));
  };
  [1, 2, 4, 8].forEach((cell, i) => checker(64 + i * 104, 368, 88, cell, CHART_BLACK, CHART_WHITE));
  [2, 4, 8, 16].forEach((cell, i) => checker(64 + i * 104, 480, 88, cell, SPOT_RED, SPOT_BLUE));

  // Crop marks just outside a trim box inset 48 px.
  const trim = { x0: 48, y0: 48, x1: W - 48, y1: H - 48 };
  const gap = 8;
  const len = 28;
  r.paint(r.full, CHART_BLACK, (x, y) => {
    let d = Infinity;
    for (const cxm of [trim.x0, trim.x1]) {
      for (const cym of [trim.y0, trim.y1]) {
        const sxn = cxm === trim.x0 ? -1 : 1;
        const syn = cym === trim.y0 ? -1 : 1;
        // Horizontal mark on the trim line, outside the box; vertical likewise.
        d = Math.min(
          d,
          distSegment(x, y, cxm + sxn * gap, cym, cxm + sxn * (gap + len), cym),
          distSegment(x, y, cxm, cym + syn * gap, cxm, cym + syn * (gap + len)),
        );
      }
    }
    return aa(d - 0.5);
  });

  // Edge-center registration targets.
  for (const [tx, ty] of [
    [W / 2, 18],
    [W / 2, H - 18],
    [18, H / 2],
    [W - 18, H / 2],
  ] as const) {
    registrationTarget(r, tx, ty, CHART_BLACK, 12);
  }

  // Bleeds: solid bars and a ring running off every edge (edge-tile clamping).
  fillRect(r, 860, 392, W + 4, 444, SPOT_RED, 1, "multiply");
  fillRect(r, 880, 412, W + 4, 472, SPOT_BLUE, 1, "multiply");
  fillRect(r, 520, H - 92, 568, H + 4, SPOT_BLUE, 1, "multiply");
  fillRect(r, 300, -4, 340, 40, CHARCOAL);
  fillRect(r, -4, 600, 40, 640, SPOT_RED, 1, "multiply");
  r.paint(circleBounds(W, H, 160), SPOT_BLUE, (x, y) => aa(Math.abs(sdCircle(x, y, W, H, 140)) - 10), 1, "multiply");
  r.paint(circleBounds(W, H, 100), SPOT_RED, (x, y) => aa(sdCircle(x, y, W, H, 88)), 1, "multiply");
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

const PAINT: Readonly<Record<SamplePlateId, { readonly background: Rgb; readonly draw: (r: Raster) => void }>> = {
  plate_botanical_duo: { background: POSTER_PAPER, draw: drawPosterDuo },
  plate_step_wedge: { background: CHART_WHITE, draw: drawStepWedge },
  plate_arch_grid: { background: DRAFT_PAPER, draw: drawArchGrid },
};
