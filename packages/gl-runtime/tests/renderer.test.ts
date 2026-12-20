import { compileGraph, computeRequiredMargins, type ExecutionPlan } from "@inkgraph/graph-core";
import { PALETTE_ARRAY_LENGTH, getKernelMeta, type KernelMeta } from "@inkgraph/shader-lib";
import { loadAllShaderSources } from "@inkgraph/shader-lib/node";
import { describe, expect, it, vi } from "vitest";
import { InkGraphRenderer, ShaderCompileError, type InkGraphRendererOptions } from "../src/index.js";
import { compileTwoColorRiso } from "./helpers.js";
import {
  GL,
  MOCK_COMPILE_ERROR_TOKEN,
  MockWebGL2RenderingContext,
  asGl,
  texOf,
  type DrawRecord,
  type MockTexture,
} from "./mock-gl.js";

const SHADERS = loadAllShaderSources();
const RISO_URI = "assets/portrait.png";
const IMG_URI = "img.png";

/** 4x2 RGBA8 straight-alpha test image. */
const TEST_IMAGE = { width: 4, height: 2, data: new Uint8Array(4 * 2 * 4).map((_, i) => (i * 37) % 256) };

function makeRenderer(mock: MockWebGL2RenderingContext, options: Partial<InkGraphRendererOptions> = {}): InkGraphRenderer {
  return new InkGraphRenderer({ gl: asGl(mock), shaders: SHADERS, onFloatFallback: () => {}, ...options });
}

function compileDoc(doc: unknown): ExecutionPlan {
  const result = compileGraph(doc);
  if (!result.ok) throw new Error(JSON.stringify(result.diagnostics, null, 2));
  return result.plan;
}

interface DotGainGraphOptions {
  readonly iterations?: number;
  readonly inkIndex?: number;
  readonly lpi?: number;
  readonly width?: number;
  readonly height?: number;
}

/**
 * paper ─────────────────────────────┐
 * src → sep → screen → gain(N) → layer → out      (gain is a checkpointHint kernel)
 */
function dotGainPlan(options: DotGainGraphOptions = {}): ExecutionPlan {
  return compileDoc({
    format: "inkgraph",
    version: 1,
    canvas: { width: options.width ?? 256, height: options.height ?? 256 },
    nodes: [
      { id: "paper", type: "PaperStock", params: { tone: "#F3EFE6", grain: 0.3 } },
      { id: "src", type: "ImageSource", params: { uri: IMG_URI } },
      { id: "pal", type: "SpotPalette", params: { inks: ["#FF3B1D", "#1E40FF"] } },
      { id: "sep", type: "SpotSeparation", params: { inkIndex: 0 } },
      { id: "screen", type: "AMHalftone", params: { lpi: options.lpi ?? 85, angleDeg: 15, dpi: 600 } },
      { id: "gain", type: "DotGain", params: { amount: 0.25, iterations: options.iterations ?? 2 } },
      { id: "layer", type: "InkLayer", params: { inkIndex: options.inkIndex ?? 0 } },
      { id: "out", type: "OUTPUT", params: {} },
    ],
    edges: [
      { from: "src.out", to: "sep.image" },
      { from: "pal.out", to: "sep.palette" },
      { from: "sep.out", to: "screen.in" },
      { from: "screen.out", to: "gain.in" },
      { from: "paper.out", to: "layer.base" },
      { from: "gain.out", to: "layer.coverage" },
      { from: "pal.out", to: "layer.palette" },
      { from: "layer.out", to: "out.in" },
    ],
  });
}

/** Turn `node` into an unbounded-radius barrier and recompute margins / fullFrame flags. */
function withBarrier(plan: ExecutionPlan, node: string): ExecutionPlan {
  const passes = plan.passes.map((p) => (p.node === node ? { ...p, radius: null } : p));
  const margins = computeRequiredMargins(passes);
  return {
    ...plan,
    passes: passes.map((p) => {
      const m = margins.get(p.node);
      return { ...p, margin: m?.margin ?? null, fullFrame: m?.fullFrame ?? false };
    }),
  };
}

const KERNEL_RE = /\/\/ --- kernel: (\S+) ---/;

function kernelOf(draw: DrawRecord): string {
  const source = draw.program?.linkedFragmentSource ?? "";
  return KERNEL_RE.exec(source)?.[1] ?? "?";
}

function drawsOf(draws: readonly DrawRecord[], kernel: string): DrawRecord[] {
  return draws.filter((d) => kernelOf(d) === kernel);
}

function sizeOf(tex: MockTexture | null | undefined): [number, number] {
  return [tex?.storage?.width ?? -1, tex?.storage?.height ?? -1];
}

function uniform(draw: DrawRecord, name: string): readonly number[] | undefined {
  return draw.uniforms.get(name)?.values;
}

function expectNoFeedback(draws: readonly DrawRecord[]): void {
  for (const d of draws) expect([...d.sampled.values()]).not.toContain(d.target);
}

const SETTER_FOR = { float: "uniform1f", int: "uniform1i", vec2: "uniform2f", vec4: "uniform4f" } as const;

function expectKernelUniforms(draw: DrawRecord, meta: KernelMeta, values: Readonly<Record<string, unknown>>): void {
  for (const u of meta.uniforms) {
    const rec = draw.uniforms.get(u.name);
    expect(rec, `${meta.id} ${u.name}`).toBeDefined();
    if (u.arrayLength !== undefined) {
      expect(rec?.setter).toBe("uniform4fv");
      expect(rec?.values).toHaveLength(u.arrayLength * 4);
      const flat = (values[u.name] as number[][]).flat();
      const padded = [...flat, ...new Array<number>(u.arrayLength * 4 - flat.length).fill(0)];
      expect(rec?.values).toEqual(padded.map(Math.fround));
    } else {
      expect(rec?.setter, `${meta.id} ${u.name}`).toBe(SETTER_FOR[u.type]);
      const v = values[u.name];
      expect(rec?.values).toEqual(Array.isArray(v) ? v : [v]);
    }
  }
}

describe("InkGraphRenderer: full-frame two-color-riso", () => {
  it("renders every pass once at canvas size with exact runtime + kernel uniform types and no feedback loops", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    const plan = compileTwoColorRiso();
    r.setImageResource(RISO_URI, TEST_IMAGE);
    const target = r.renderFullFrame(plan);

    const { width, height } = plan.canvas;
    expect(target.format).toBe("RGBA8"); // output@1 writes display RGBA8
    expect([target.width, target.height]).toEqual([width, height]);
    expect(mock.draws).toHaveLength(plan.passes.length);
    expectNoFeedback(mock.draws);

    const vao = mock.draws[0]?.vertexArray;
    expect(vao).not.toBeNull();
    mock.draws.forEach((draw, i) => {
      const pass = plan.passes[i];
      if (pass === undefined) throw new Error("missing pass");
      const meta = getKernelMeta(pass.kernel) as KernelMeta;
      expect(kernelOf(draw)).toBe(pass.kernel);
      expect(draw.vertexArray).toBe(vao);
      expect(draw.viewport).toEqual([0, 0, width, height]);
      expect(draw.uniforms.get("u_canvasSize")).toEqual({ setter: "uniform2f", type: "vec2", values: [width, height] });
      expect(draw.uniforms.get("u_tileOrigin")).toEqual({ setter: "uniform2f", type: "vec2", values: [0, 0] });
      expect(draw.uniforms.get("u_tileSize")).toEqual({ setter: "uniform2f", type: "vec2", values: [width, height] });
      expectKernelUniforms(draw, meta, pass.uniforms);
      // Samplers: inputs on units 0..n-1 (sorted by port), resources after; all bound at draw time.
      [...meta.inputs.map((t) => t.sampler), ...meta.resources.map((t) => t.sampler)].forEach((sampler, unit) => {
        expect(draw.uniforms.get(sampler)).toEqual({ setter: "uniform1i", type: "sampler2D", values: [unit] });
        expect(draw.sampled.get(unit)).toBeDefined();
      });
      expect(draw.sampled.size).toBe(meta.inputs.length + meta.resources.length);
    });

    // The palette is zero-padded to vec4[8].
    const sep = drawsOf(mock.draws, "spot_separation@1")[0] as DrawRecord;
    expect(uniform(sep, "u_palette")?.slice(8)).toEqual(new Array<number>((PALETTE_ARRAY_LENGTH - 2) * 4).fill(0));

    // Inputs are the producers' outputs: blue_layer samples red_layer (base) and misreg_blue (coverage).
    const byKernelTarget = new Map(mock.draws.map((d, i) => [plan.passes[i]?.node, d.target]));
    const blue = mock.draws[plan.passes.findIndex((p) => p.node === "blue_layer")] as DrawRecord;
    expect(blue.sampled.get(0)).toBe(byKernelTarget.get("red_layer"));
    expect(blue.sampled.get(1)).toBe(byKernelTarget.get("misreg_blue"));

    // Aliasing: physical textures == the linear-scan assignment, far fewer than passes.
    const slots = [...r.aliasingPlan(plan).slotsPerPool.values()].reduce((a, b) => a + b, 0);
    expect(r.getStats().pool.allocatedCount).toBe(slots);
    expect(slots).toBeLessThan(plan.passes.length);
    expect(r.getStats().pool.inUseCount).toBe(1); // only OUTPUT is held

    // A second frame reuses every texture and recompiles nothing.
    const texturesBefore = mock.textures.length;
    const programsBefore = mock.programs.length;
    r.renderFullFrame(plan);
    expect(mock.textures.length).toBe(texturesBefore);
    expect(mock.programs.length).toBe(programsBefore);
    expect(r.getStats().pool.inUseCount).toBe(1);
    r.dispose();
  });

  it("blits the output to the default framebuffer with toScreen", () => {
    const mock = new MockWebGL2RenderingContext({ drawingBufferWidth: 128, drawingBufferHeight: 64 });
    const r = makeRenderer(mock);
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const target = r.renderFullFrame(dotGainPlan(), { toScreen: true });
    const blit = mock.blits[mock.blits.length - 1];
    expect(blit?.draw).toBeNull();
    expect(blit?.read.colorAttachment).toBe(texOf(target.texture));
    expect(blit?.src).toEqual([0, 0, 256, 256]);
    expect(blit?.dst).toEqual([0, 0, 128, 64]);
    expect(blit?.filter).toBe(GL.LINEAR);
    r.dispose();
  });

  it("reads back RGBA8 as Uint8Array and RGBA16F as Float32Array", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const out = r.renderFullFrame(dotGainPlan({ width: 32, height: 16 }));
    const px = r.readPixels(out);
    expect(px).toBeInstanceOf(Uint8Array);
    expect(px).toHaveLength(32 * 16 * 4);
    const sub = r.readPixels(out, { x: 4, y: 2, width: 3, height: 5 });
    expect(sub).toHaveLength(3 * 5 * 4);
    expect(mock.readPixelsCalls[1]?.rect).toEqual([4, 2, 3, 5]);
    expect(() => r.readPixels(out, { x: 30, y: 0, width: 4, height: 1 })).toThrow(RangeError);

    const tile = r.renderTile(dotGainPlan({ width: 32, height: 16 }), 0, 0); // RGBA8 too
    expect(r.readPixels(tile.target)).toBeInstanceOf(Uint8Array);
    // Without output@1 the last pass is the sink: ink_layer writes RGBA16F.
    const full = dotGainPlan({ width: 8, height: 8 });
    const noOutput = { ...full, passes: full.passes.filter((p) => p.node !== "out") };
    const float = r.renderFullFrame(noOutput);
    expect(float.format).toBe("RGBA16F");
    const f = r.readPixels(float);
    expect(f).toBeInstanceOf(Float32Array);
    expect(f).toHaveLength(8 * 8 * 4);
    expect(mock.readPixelsCalls[mock.readPixelsCalls.length - 1]?.type).toBe(GL.FLOAT);
    r.dispose();
  });
});

describe("InkGraphRenderer: image resources", () => {
  it("uploads raw sRGB RGBA8 straight alpha with no flip, no premultiply, no color-space conversion", () => {
    const mock = new MockWebGL2RenderingContext();
    mock.pixelStorei(GL.UNPACK_FLIP_Y_WEBGL, true); // hostile defaults left by someone else
    mock.pixelStorei(GL.UNPACK_PREMULTIPLY_ALPHA_WEBGL, true);
    mock.pixelStorei(GL.UNPACK_COLORSPACE_CONVERSION_WEBGL, GL.BROWSER_DEFAULT_WEBGL);
    const r = makeRenderer(mock);
    r.setImageResource(IMG_URI, TEST_IMAGE);

    const call = mock.texSubImageCalls[0];
    expect(call?.pixelStore.get(GL.UNPACK_FLIP_Y_WEBGL)).toBe(false);
    expect(call?.pixelStore.get(GL.UNPACK_PREMULTIPLY_ALPHA_WEBGL)).toBe(false);
    expect(call?.pixelStore.get(GL.UNPACK_COLORSPACE_CONVERSION_WEBGL)).toBe(GL.NONE);
    expect(call?.source).toBe(TEST_IMAGE.data); // uploaded as-is, no copy, no conversion
    expect([call?.format, call?.type]).toEqual([GL.RGBA, GL.UNSIGNED_BYTE]);
    const tex = call?.texture as MockTexture;
    expect(tex.storage).toEqual({ levels: 1, internalFormat: GL.RGBA8, width: 4, height: 2 });
    expect(tex.params.get(GL.TEXTURE_MIN_FILTER)).toBe(GL.LINEAR);
    expect(tex.params.get(GL.TEXTURE_MAG_FILTER)).toBe(GL.LINEAR);
    expect(tex.params.get(GL.TEXTURE_WRAP_S)).toBe(GL.CLAMP_TO_EDGE);
    expect(tex.params.get(GL.TEXTURE_WRAP_T)).toBe(GL.CLAMP_TO_EDGE);

    // image_source samples that texture through u_source.
    r.renderFullFrame(dotGainPlan({ width: 16, height: 16 }));
    const src = drawsOf(mock.draws, "image_source@1")[0] as DrawRecord;
    expect(src.sampled.get(0)).toBe(tex);
    expect(src.uniforms.get("u_source")?.values).toEqual([0]);
    r.dispose();
  });

  it("accepts TexImageSource and Uint8ClampedArray, replaces and deletes cleanly, and rejects bad data", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    const bitmap = { width: 3, height: 2 } as unknown as ImageBitmap;
    r.setImageResource("a", bitmap);
    const first = mock.texSubImageCalls[0];
    expect(first?.source).toBe(bitmap);
    expect(first?.texture.storage).toMatchObject({ width: 3, height: 2, internalFormat: GL.RGBA8 });

    r.setImageResource("a", { width: 1, height: 1, data: new Uint8ClampedArray([1, 2, 3, 4]) });
    expect(first?.texture.deleted).toBe(true); // replaced
    expect(r.getStats().resources).toEqual({ count: 1, bytes: 4, pendingUpload: [] });
    expect(r.deleteImageResource("a")).toBe(true);
    expect(r.deleteImageResource("a")).toBe(false);
    expect(mock.liveTextures).toHaveLength(0);

    expect(() => r.setImageResource("b", { width: 2, height: 2, data: new Uint8Array(15) })).toThrow(/16/);
    expect(() => r.setImageResource("c", { width: 0, height: 0 } as unknown as ImageBitmap)).toThrow(RangeError);

    expect(() => r.renderFullFrame(dotGainPlan({ width: 8, height: 8 }))).toThrow(/"img\.png".*setImageResource/);
    r.dispose();
  });

  it("clears cached tiles when a resource URI is replaced (keys hash the URI, not the pixels)", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock, { tileSize: 64 });
    const plan = dotGainPlan({ width: 128, height: 128 });
    r.setImageResource(IMG_URI, TEST_IMAGE);
    r.renderTile(plan, 0, 0);
    expect(r.renderTile(plan, 0, 0).fromCache).toBe(true);
    r.setImageResource(IMG_URI, { width: 1, height: 1, data: new Uint8Array([9, 9, 9, 255]) });
    expect(r.getStats().cache.entryCount).toBe(0);
    expect(r.renderTile(plan, 0, 0).fromCache).toBe(false);
    r.dispose();
  });
});

describe("InkGraphRenderer: dot_gain@1 ping-pong", () => {
  for (const N of [1, 2, 3]) {
    it(`iterations = ${N}: alternates between input-sized textures, never feeds back, and ends in the output`, () => {
      const mock = new MockWebGL2RenderingContext();
      const S = 64;
      const r = makeRenderer(mock, { tileSize: S });
      const plan = dotGainPlan({ iterations: N });
      r.setImageResource(IMG_URI, TEST_IMAGE);
      const gainPass = plan.passes.find((p) => p.node === "gain");
      expect(gainPass?.margin).toBe(0);
      expect(gainPass?.radius).toBe(N);

      const result = r.renderTile(plan, 1, 1);
      expect(result.fromCache).toBe(false);
      expectNoFeedback(mock.draws);

      const gain = drawsOf(mock.draws, "dot_gain@1");
      expect(gain).toHaveLength(N);
      const padded = S + 2 * N; // the input's margin-padded size
      const screen = drawsOf(mock.draws, "am_halftone@1")[0] as DrawRecord;
      expect(sizeOf(screen.target)).toEqual([padded, padded]);
      expect(gain[0]?.sampled.get(0)).toBe(screen.target); // step 0 reads the input

      gain.forEach((d, i) => {
        expect(sizeOf(d.target)).toEqual([padded, padded]); // output and scratch match the input size
        expect(d.viewport).toEqual([0, 0, padded, padded]);
        expect(uniform(d, "u_tileOrigin")).toEqual([S - N, S - N]);
        expect(uniform(d, "u_tileSize")).toEqual([padded, padded]);
        expect(d.uniforms.get("u_iterations")).toEqual({ setter: "uniform1i", type: "int", values: [N] });
        expect(d.sampled.get(0)).not.toBe(d.target);
        if (i > 0) expect(d.sampled.get(0)).toBe(gain[i - 1]?.target); // reads the previous write
      });
      const writes = new Set(gain.map((d) => d.target));
      expect(writes.size).toBe(N === 1 ? 1 : 2);

      // The last write is the pass output: the layer samples it as coverage (unit 1).
      const layer = drawsOf(mock.draws, "ink_layer@1")[0] as DrawRecord;
      expect(layer.sampled.get(1)).toBe(gain[N - 1]?.target);
      expect(sizeOf(layer.target)).toEqual([S, S]);

      // gain is a margin-0 checkpoint whose texture is padded: its interior is blitted out for the cache.
      const interiorBlit = mock.blits.find((b) => b.read.colorAttachment === gain[N - 1]?.target);
      expect(interiorBlit?.src).toEqual([N, N, N + S, N + S]);
      expect(interiorBlit?.dst).toEqual([0, 0, S, S]);
      expect(interiorBlit?.filter).toBe(GL.NEAREST);

      // Full-frame: every iteration at canvas size.
      const before = mock.draws.length;
      r.renderFullFrame(plan);
      const ff = drawsOf(mock.draws.slice(before), "dot_gain@1");
      expect(ff).toHaveLength(N);
      for (const d of ff) expect(d.viewport).toEqual([0, 0, 256, 256]);
      expectNoFeedback(mock.draws);
      r.dispose();
    });
  }
});

describe("InkGraphRenderer: float fallback", () => {
  it("warns exactly once without EXT_color_buffer_float and allocates RGBA8 instead of RGBA16F", () => {
    const mock = new MockWebGL2RenderingContext({ colorBufferFloat: false });
    const warn = vi.fn();
    const r = makeRenderer(mock, { onFloatFallback: warn, tileSize: 256 });
    const plan = compileTwoColorRiso();
    r.setImageResource(RISO_URI, TEST_IMAGE);
    r.renderFullFrame(plan);
    r.renderFullFrame(plan);
    r.renderTile(plan, 3, 5);
    r.handleContextLost();
    r.handleContextRestored();
    r.renderTile(plan, 0, 0);

    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn.mock.calls[0]?.[0]).toMatch(/EXT_color_buffer_float/);
    const formats = new Set(mock.texStorageCalls.map((c) => c.internalFormat));
    expect(formats.has(GL.RGBA16F)).toBe(false);
    expect(formats.has(GL.RGBA8)).toBe(true);
    expect(formats.has(GL.R8)).toBe(true);
    expect(r.getStats().pool.usingFloatFallback).toBe(true);
    r.dispose();
  });
});

describe("InkGraphRenderer: tiles", () => {
  it("renders riso tiles with padded rects centered on the tile and unclipped at canvas edges", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    const plan = compileTwoColorRiso();
    r.setImageResource(RISO_URI, TEST_IMAGE);

    const tile = r.renderTile(plan, 7, 0); // right edge of the 8x8 grid
    expect(tile.interior).toEqual({ x: 1792, y: 0, width: 256, height: 256 });
    expect(tile.origin).toEqual([1792, 0]);
    expect([tile.target.width, tile.target.height, tile.target.format]).toEqual([256, 256, "RGBA8"]);
    expect(mock.draws).toHaveLength(plan.passes.length);
    expectNoFeedback(mock.draws);
    mock.draws.forEach((d, i) => {
      const m = plan.passes[i]?.margin ?? 0;
      expect(uniform(d, "u_tileOrigin")).toEqual([1792 - m, 0 - m]); // may be negative: not clipped
      expect(uniform(d, "u_tileSize")).toEqual([256 + 2 * m, 256 + 2 * m]);
      expect(uniform(d, "u_canvasSize")).toEqual([2048, 2048]);
      expect(d.viewport).toEqual([0, 0, 256 + 2 * m, 256 + 2 * m]);
    });
    expect(plan.passes.some((p) => (p.margin ?? 0) > 0)).toBe(true);
    // Everything but the cached OUTPUT tile went back to the pool.
    expect(r.getStats().pool).toMatchObject({ inUseCount: 0, pinnedCount: 1 });
    expect(r.getStats().cache.entryCount).toBe(1);
    r.dispose();
  });

  it("canvas sizes that are not tile multiples keep fixed S x S tiles with clipped interiors", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock, { tileSize: 64 });
    const plan = dotGainPlan({ width: 100, height: 70 });
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const t = r.renderTile(plan, 1, 1);
    expect(t.interior).toEqual({ x: 64, y: 64, width: 36, height: 6 });
    expect([t.target.width, t.target.height]).toEqual([64, 64]);
    expect(() => r.renderTile(plan, 2, 0)).toThrow(RangeError);
    r.dispose();
  });

  it("a fullFrame barrier renders once at canvas size, is cropped with a padded blit, and feeds the tiled pass", () => {
    const mock = new MockWebGL2RenderingContext();
    const S = 64;
    const r = makeRenderer(mock, { tileSize: S });
    const W = 256;
    const H = 192;
    const plan = withBarrier(dotGainPlan({ width: W, height: H, iterations: 2 }), "sep");
    const passes = new Map(plan.passes.map((p) => [p.node, p]));
    expect(passes.get("sep")?.fullFrame).toBe(true);
    expect(passes.get("src")?.fullFrame).toBe(true); // upstream of a barrier
    expect(passes.get("screen")).toMatchObject({ fullFrame: false, margin: 2 });
    r.setImageResource(IMG_URI, TEST_IMAGE);

    const t00 = r.renderTile(plan, 0, 0);
    const t10 = r.renderTile(plan, 1, 0);
    expect(t00.fromCache || t10.fromCache).toBe(false);
    expectNoFeedback(mock.draws);

    const canvasDraws = mock.draws.filter((d) => d.viewport[2] === W && d.viewport[3] === H);
    expect(canvasDraws.map(kernelOf)).toEqual(["image_source@1", "spot_separation@1"]); // once, not per tile
    for (const d of canvasDraws) {
      expect(uniform(d, "u_tileOrigin")).toEqual([0, 0]);
      expect(uniform(d, "u_tileSize")).toEqual([W, H]);
    }
    const sepTarget = canvasDraws[1]?.target;
    expect(r.getStats().fullFrameCount).toBe(1); // only the boundary (sep) stays pinned

    // Each tile crops sep with the screen pass's input margin (2) into a (S + 4)^2 texture.
    const crops = mock.blits.filter((b) => b.read.colorAttachment === sepTarget);
    expect(crops).toHaveLength(2);
    expect(crops[0]?.src).toEqual([0, 0, S + 2, S + 2]); // clamped at the canvas corner
    expect(crops[0]?.dst).toEqual([2, 2, S + 4, S + 4]);
    expect(crops[1]?.src).toEqual([S - 2, 0, 2 * S + 2, S + 2]);
    expect(crops[1]?.dst).toEqual([0, 2, S + 4, S + 4]);
    expect(mock.clears.some((c) => c.framebuffer === crops[0]?.draw)).toBe(true); // out-of-canvas texels zeroed
    const screens = drawsOf(mock.draws, "am_halftone@1");
    expect(screens).toHaveLength(2);
    expect(screens[0]?.sampled.get(0)).toBe(crops[0]?.draw?.colorAttachment);
    expect(sizeOf(screens[0]?.sampled.get(0))).toEqual([S + 4, S + 4]);
    expect(uniform(screens[0] as DrawRecord, "u_tileOrigin")).toEqual([-2, -2]);

    // Barrier right before OUTPUT: everything upstream is full-frame, OUTPUT itself still tiles.
    const lateBarrier = withBarrier(dotGainPlan({ width: W, height: H }), "layer");
    let before = mock.draws.length;
    const t = r.renderTile(lateBarrier, 3, 2);
    expect([t.target.width, t.target.height]).toEqual([S, S]);
    const late = mock.draws.slice(before);
    expect(late.filter((d) => d.viewport[2] !== W || d.viewport[3] !== H).map(kernelOf)).toEqual(["output@1"]);
    expect(late.filter((d) => d.viewport[2] === W && d.viewport[3] === H)).toHaveLength(late.length - 1);

    // A fully full-frame plan (OUTPUT is the barrier): its interior is blitted out of the canvas-size output.
    const allFull = withBarrier(dotGainPlan({ width: W, height: H }), "out");
    before = mock.draws.length;
    const blitsBefore = mock.blits.length;
    // withBarrier keeps the content keys, so use a tile lateBarrier did not cache.
    const edge = r.renderTile(allFull, 2, 2); // interior 128..192 x 128..192 of a 256 x 192 canvas
    expect([edge.target.width, edge.target.height, edge.target.format]).toEqual([S, S, "RGBA8"]);
    expect(mock.draws.slice(before).every((d) => d.viewport[2] === W && d.viewport[3] === H)).toBe(true);
    const outBlit = mock.blits.slice(blitsBefore).find((b) => b.draw?.colorAttachment === texOf(edge.target.texture));
    expect(outBlit?.src).toEqual([2 * S, 2 * S, 3 * S, 3 * S]);
    expect(outBlit?.dst).toEqual([0, 0, S, S]);
    const n = mock.draws.length;
    expect(r.renderTile(allFull, 0, 0).draws).toBe(0); // the pinned full-frame OUTPUT is reused for other tiles
    expect(mock.draws.length).toBe(n);
    r.dispose();
    expect(mock.liveTextures).toHaveLength(0);
  });

  it("LRU tile cache: unchanged tile hits with 0 draws; a downstream edit re-renders only downstream passes", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock, { tileSize: 64 });
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const plan = dotGainPlan({ iterations: 2 });

    const first = r.renderTile(plan, 1, 2);
    expect(first.fromCache).toBe(false);
    expect(first.draws).toBe(plan.passes.length + 1); // + 1 extra ping-pong iteration
    expect(r.getStats().cache.entryCount).toBe(2); // gain (checkpointHint) + OUTPUT

    const drawsBefore = mock.draws.length;
    const again = r.renderTile(plan, 1, 2);
    expect(again).toMatchObject({ fromCache: true, draws: 0 });
    expect(again.target).toBe(first.target);
    expect(mock.draws.length).toBe(drawsBefore);

    // Downstream edit: layer's ink changes. gain's key is unchanged and hits; only paper, layer, out draw.
    const edited = dotGainPlan({ iterations: 2, inkIndex: 1 });
    const key = (p: ExecutionPlan, node: string): string | null | undefined => p.passes.find((x) => x.node === node)?.key;
    expect(key(edited, "gain")).toBe(key(plan, "gain"));
    expect(key(edited, "out")).not.toBe(key(plan, "out"));
    const hitsBefore = r.getStats().cache.hits;
    const n0 = mock.draws.length;
    const down = r.renderTile(edited, 1, 2);
    const kernels = mock.draws.slice(n0).map(kernelOf);
    expect(down.fromCache).toBe(false);
    expect(kernels).toEqual(["paper_stock@1", "ink_layer@1", "output@1"]);
    expect(r.getStats().cache.hits).toBe(hitsBefore + 1); // the gain checkpoint
    const layer = drawsOf(mock.draws.slice(n0), "ink_layer@1")[0] as DrawRecord;
    expect(sizeOf(layer.sampled.get(1))).toEqual([64, 64]); // the cached interior stands in for gain

    // Undo: the original OUTPUT tile is still cached.
    expect(r.renderTile(plan, 1, 2).fromCache).toBe(true);

    // Upstream edit: the halftone changes, so gain's key changes and everything re-renders.
    const upstream = dotGainPlan({ iterations: 2, lpi: 100 });
    const n1 = mock.draws.length;
    expect(r.renderTile(upstream, 1, 2).draws).toBe(plan.passes.length + 1);
    expect(drawsOf(mock.draws.slice(n1), "dot_gain@1")).toHaveLength(2);
    expect(r.getStats().pool.inUseCount).toBe(0);
    r.dispose();
  });

  it("evicts least recently used tiles back to the pool under a tight byte budget", () => {
    const mock = new MockWebGL2RenderingContext();
    const S = 64;
    const r = makeRenderer(mock, { tileSize: S, maxTileCacheBytes: S * S * 4 * 2 }); // two RGBA8 tiles
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const plan = dotGainPlan({ width: 256, height: 64 });
    for (let x = 0; x < 4; x += 1) r.renderTile(plan, x, 0);
    const stats = r.getStats();
    expect(stats.cache.totalBytes).toBeLessThanOrEqual(S * S * 4 * 2);
    expect(stats.cache.evictions).toBeGreaterThan(0);
    expect(stats.pool.pinnedCount).toBe(stats.cache.entryCount);
    expect(r.renderTile(plan, 3, 0).fromCache).toBe(true); // most recent survives
    expect(r.renderTile(plan, 0, 0).fromCache).toBe(false); // oldest was evicted
    r.dispose();
  });

  it("renderDirtyTiles renders only the tiles that intersect the dilated dirty region", () => {
    const mock = new MockWebGL2RenderingContext();
    const S = 64;
    const r = makeRenderer(mock, { tileSize: S });
    r.setImageResource(IMG_URI, TEST_IMAGE);
    const plan = dotGainPlan({ iterations: 2 }); // 4 x 4 tiles

    const outTiles = (from: number): number[][] =>
      mock.draws
        .slice(from)
        .filter((d) => kernelOf(d) === "output@1")
        .map((d) => [...(uniform(d, "u_tileOrigin") ?? [])]);

    let n = mock.draws.length;
    const one = r.renderDirtyTiles(plan, { screen: { x: 70, y: 10, width: 4, height: 4 } });
    expect(one.map((t) => [t.tileX, t.tileY])).toEqual([[1, 0]]);
    expect(outTiles(n)).toEqual([[64, 0]]);

    // Dilation by gain's radius (2) pushes a 1px edit near a corner into four tiles.
    n = mock.draws.length;
    const four = r.renderDirtyTiles(plan, new Map([["screen", { x: 127, y: 127, width: 1, height: 1 }]]));
    expect(four.map((t) => [t.tileX, t.tileY])).toEqual([
      [1, 1],
      [2, 1],
      [1, 2],
      [2, 2],
    ]);
    expect(outTiles(n)).toEqual([
      [64, 64],
      [128, 64],
      [64, 128],
      [128, 128],
    ]);

    n = mock.draws.length;
    expect(r.renderDirtyTiles(plan, { screen: { x: 0, y: 0, width: 0, height: 0 } })).toEqual([]);
    expect(mock.draws.length).toBe(n);
    r.dispose();
  });
});

describe("InkGraphRenderer: context loss", () => {
  it("skips GL deletes on webglcontextlost, refuses to render while lost, and recovers on webglcontextrestored", () => {
    const mock = new MockWebGL2RenderingContext();
    const canvas = new EventTarget();
    const r = makeRenderer(mock, { canvas, tileSize: 64 });
    const plan = dotGainPlan();
    r.setImageResource(IMG_URI, TEST_IMAGE);
    r.renderTile(plan, 0, 0);
    r.renderFullFrame(plan);

    const deletes = mock.deleteCallCount;
    mock.loseContext();
    const lost = new Event("webglcontextlost", { cancelable: true });
    canvas.dispatchEvent(lost);
    expect(lost.defaultPrevented).toBe(true); // required for the browser to restore
    expect(r.isContextLost).toBe(true);
    expect(mock.deleteCallCount).toBe(deletes);
    const stats = r.getStats();
    expect(stats.contextLost).toBe(true);
    expect(stats.cache.entryCount).toBe(0);
    expect(stats.pool.allocatedCount).toBe(0);
    expect(stats.programs.programCount).toBe(0);
    expect(stats.resources).toEqual({ count: 1, bytes: 0, pendingUpload: [IMG_URI] });

    expect(() => r.renderTile(plan, 0, 0)).toThrow(/context is lost/);
    expect(() => r.renderFullFrame(plan)).toThrow(/context is lost/);
    expect(() => r.renderDirtyTiles(plan, { src: { x: 0, y: 0, width: 1, height: 1 } })).toThrow(/context is lost/);
    // Resource edits while lost are recorded without GL calls.
    const calls = mock.calls.length;
    r.setImageResource("late.png", { width: 1, height: 1, data: new Uint8Array(4) });
    r.releaseFrame();
    r.handleContextLost(); // idempotent
    expect(mock.calls.length).toBe(calls);
    expect(r.getStats().resources.pendingUpload).toEqual([IMG_URI, "late.png"]);

    mock.restoreContext();
    const watermark = { textures: mock.textures.length, vaos: mock.vertexArrays.length };
    canvas.dispatchEvent(new Event("webglcontextrestored"));
    expect(r.isContextLost).toBe(false);
    expect(r.getStats().resources).toEqual({ count: 2, bytes: TEST_IMAGE.width * TEST_IMAGE.height * 4 + 4, pendingUpload: [] });
    expect(mock.vertexArrays.length).toBe(watermark.vaos + 1);

    const tile = r.renderTile(plan, 0, 0);
    expect(tile.fromCache).toBe(false); // the cache did not survive the loss
    expect(r.renderTile(plan, 0, 0).fromCache).toBe(true);
    expectNoFeedback(mock.draws);

    r.dispose();
    // Everything created after the restore is deleted (handles from before the loss are dead anyway).
    expect(mock.textures.slice(watermark.textures).filter((t) => !t.deleted)).toHaveLength(0);
    expect(mock.vertexArrays.slice(watermark.vaos).filter((v) => !v.deleted)).toHaveLength(0);
    // Listeners are gone.
    canvas.dispatchEvent(new Event("webglcontextlost", { cancelable: true }));
    expect(r.isContextLost).toBe(false);
  });

  it("can be driven directly, and disposing while lost makes no GL calls", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    r.setImageResource(IMG_URI, TEST_IMAGE);
    r.renderFullFrame(dotGainPlan({ width: 32, height: 32 }));
    r.handleContextLost();
    const calls = mock.calls.length;
    r.dispose();
    expect(mock.calls.length).toBe(calls);
    expect(() => r.renderFullFrame(dotGainPlan())).toThrow(/after dispose/);
    r.handleContextRestored(); // no-op after dispose
    expect(r.isContextLost).toBe(true);
  });

  it("also refuses to render when gl.isContextLost() is true before the event arrives", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock);
    mock.loseContext();
    expect(() => r.renderFullFrame(dotGainPlan())).toThrow(/context is lost/);
    mock.restoreContext();
    r.dispose();
  });
});

describe("InkGraphRenderer: shader errors", () => {
  it("throws ShaderCompileError with stage, kernel id and info log, deleting the failed handles", () => {
    const broken = { ...SHADERS, "kernels/dot_gain@1.glsl": `${SHADERS["kernels/dot_gain@1.glsl"] ?? ""}\n${MOCK_COMPILE_ERROR_TOKEN}\n` };
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock, { shaders: broken });
    r.setImageResource(IMG_URI, TEST_IMAGE);
    let error: unknown;
    try {
      r.renderFullFrame(dotGainPlan({ width: 16, height: 16 }));
    } catch (e) {
      error = e;
    }
    expect(error).toBeInstanceOf(ShaderCompileError);
    const e = error as ShaderCompileError;
    expect(e.stage).toBe("fragment");
    expect(e.kernelId).toBe("dot_gain@1");
    expect(e.infoLog).toContain(MOCK_COMPILE_ERROR_TOKEN);
    expect(e.message).toMatch(/dot_gain@1.*failed to compile.*kernel body starts at line \d+/s);
    // Only the shared vertex shader and the programs of kernels before dot_gain survive.
    expect(mock.liveShaders.map((s) => s.type)).toEqual([GL.VERTEX_SHADER]);
    expect(mock.livePrograms.every((p) => p.linked)).toBe(true);
    expect(r.getStats().pool.inUseCount).toBe(0); // targets released on the error path
    r.dispose();
    expect(mock.liveShaders).toHaveLength(0);
    expect(mock.livePrograms).toHaveLength(0);
  });

  it("reports link and vertex failures", () => {
    const mock = new MockWebGL2RenderingContext();
    mock.failLink = true;
    const r = makeRenderer(mock);
    expect(() => r.compilePlan(dotGainPlan())).toThrow(ShaderCompileError);
    try {
      r.compilePlan(dotGainPlan());
    } catch (e) {
      expect((e as ShaderCompileError).stage).toBe("link");
    }
    expect(mock.livePrograms).toHaveLength(0);
    expect(mock.liveShaders.map((s) => s.type)).toEqual([GL.VERTEX_SHADER]);
    r.dispose();

    const mock2 = new MockWebGL2RenderingContext();
    const badVert = { ...SHADERS, "common/fullscreen.vert.glsl": MOCK_COMPILE_ERROR_TOKEN };
    const r2 = makeRenderer(mock2, { shaders: badVert });
    expect(() => r2.compilePlan(dotGainPlan())).toThrow(/fullscreen vertex shader/);
    expect(mock2.liveShaders).toHaveLength(0);
    r2.dispose();
  });
});

describe("InkGraphRenderer: dispose", () => {
  it("leaves zero live textures, framebuffers, programs, shaders and VAOs", () => {
    const mock = new MockWebGL2RenderingContext();
    const r = makeRenderer(mock, { tileSize: 256 });
    const riso = compileTwoColorRiso();
    r.setImageResource(RISO_URI, TEST_IMAGE);
    r.setImageResource(IMG_URI, TEST_IMAGE);
    r.renderFullFrame(riso);
    r.renderTile(riso, 0, 0);
    r.renderTile(riso, 7, 7);
    r.renderTile(withBarrier(dotGainPlan(), "sep"), 0, 0);
    r.renderFullFrame(dotGainPlan({ iterations: 3 }));
    expect(mock.liveTextures.length).toBeGreaterThan(0);
    expect(mock.livePrograms.length).toBeGreaterThan(0);

    r.dispose();
    expect(mock.liveTextures).toHaveLength(0);
    expect(mock.liveFramebuffers).toHaveLength(0);
    expect(mock.livePrograms).toHaveLength(0);
    expect(mock.liveShaders).toHaveLength(0);
    expect(mock.liveVertexArrays).toHaveLength(0);
    r.dispose(); // idempotent
    expect(() => r.renderTile(riso, 0, 0)).toThrow(/after dispose/);
    expect(() => r.setImageResource("x", TEST_IMAGE)).toThrow(/after dispose/);
  });
});
