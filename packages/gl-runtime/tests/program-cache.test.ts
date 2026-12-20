import { RUNTIME_UNIFORMS, getKernelMeta, type KernelMeta } from "@inkgraph/shader-lib";
import { loadAllShaderSources } from "@inkgraph/shader-lib/node";
import { describe, expect, it } from "vitest";
import { ProgramCache } from "../src/index.js";
import { GL, MockWebGL2RenderingContext, asGl, type MockProgram } from "./mock-gl.js";

const SHADERS = loadAllShaderSources();
const RUNTIME = { u_canvasSize: [512, 256], u_tileOrigin: [-2, 30], u_tileSize: [260, 260] } as const;
const meta = (id: string): KernelMeta => getKernelMeta(id) as KernelMeta;

describe("ProgramCache", () => {
  it("compiles the vertex shader once, caches programs, and looks up every runtime, kernel and sampler uniform", () => {
    const mock = new MockWebGL2RenderingContext();
    const cache = new ProgramCache(asGl(mock), SHADERS);
    const layer = cache.getProgram("ink_layer@1");
    const halftone = cache.getProgram("am_halftone@1");
    expect(cache.getProgram("ink_layer@1")).toBe(layer);
    expect(mock.shaders.filter((s) => s.type === GL.VERTEX_SHADER)).toHaveLength(1);
    expect(mock.liveShaders.map((s) => s.type)).toEqual([GL.VERTEX_SHADER]); // fragment shaders deleted after link
    expect(cache.getStats()).toEqual({ programCount: 2, compileCount: 2, vertexShaderCompiled: true });

    expect([...layer.uniforms.keys()].sort()).toEqual(
      [...RUNTIME_UNIFORMS.map((u) => u.name), "u_inkIndex", "u_palette", "u_paletteCount", "u_base", "u_coverage"].sort(),
    );
    expect([...layer.uniforms.values()].every((loc) => loc !== null)).toBe(true);
    expect(layer.textureUnits).toEqual([
      { sampler: "u_base", unit: 0, kind: "input", key: "base" },
      { sampler: "u_coverage", unit: 1, kind: "input", key: "coverage" },
    ]);
    // Sampler units are uploaded once at link time.
    const program = layer.program as unknown as MockProgram;
    expect(program.uniformValues.get("u_base")?.values).toEqual([0]);
    expect(program.uniformValues.get("u_coverage")?.values).toEqual([1]);
    expect(cache.getProgram("image_source@1").textureUnits).toEqual([{ sampler: "u_source", unit: 0, kind: "resource", key: "image" }]);
    expect(halftone.kernelId).toBe("am_halftone@1");
    expect(() => cache.getProgram("nope@1")).toThrow(/unknown kernel nope@1/);
    cache.dispose();
    expect(mock.liveShaders).toHaveLength(0);
    expect(mock.livePrograms).toHaveLength(0);
  });

  it("uploads each GLSL type with its setter and zero-pads the palette to vec4[8]", () => {
    const mock = new MockWebGL2RenderingContext();
    const cache = new ProgramCache(asGl(mock), SHADERS);
    const layer = cache.getProgram("ink_layer@1");
    const misreg = cache.getProgram("riso_misregister@1");
    const paper = cache.getProgram("paper_stock@1");
    const palette = [
      [1, 0.5, 0.25, 1],
      [0, 0, 1, 1],
    ];
    cache.uploadUniforms(layer, meta("ink_layer@1"), RUNTIME, { u_inkIndex: 1, u_palette: palette, u_paletteCount: 2 });
    const v = (p: unknown, name: string): unknown => (p as MockProgram).uniformValues.get(name);
    expect(v(layer.program, "u_tileOrigin")).toEqual({ setter: "uniform2f", type: "vec2", values: [-2, 30] });
    expect(v(layer.program, "u_inkIndex")).toEqual({ setter: "uniform1i", type: "int", values: [1] });
    expect(v(layer.program, "u_paletteCount")).toEqual({ setter: "uniform1i", type: "int", values: [2] });
    expect(v(layer.program, "u_palette")).toEqual({
      setter: "uniform4fv",
      type: "vec4",
      values: [1, 0.5, 0.25, 1, 0, 0, 1, 1, ...new Array<number>(24).fill(0)],
    });
    cache.uploadUniforms(misreg, meta("riso_misregister@1"), RUNTIME, { u_offsetPx: [2, -1] });
    expect(v(misreg.program, "u_offsetPx")).toEqual({ setter: "uniform2f", type: "vec2", values: [2, -1] });
    cache.uploadUniforms(paper, meta("paper_stock@1"), RUNTIME, { u_grain: 0.25, u_tone: [0.9, 0.8, 0.7, 1] });
    expect(v(paper.program, "u_grain")).toEqual({ setter: "uniform1f", type: "float", values: [0.25] });
    expect(v(paper.program, "u_tone")).toEqual({ setter: "uniform4f", type: "vec4", values: [0.9, 0.8, 0.7, 1] });
    cache.dispose();
  });

  it("rejects unknown, missing and malformed uniforms", () => {
    const mock = new MockWebGL2RenderingContext();
    const cache = new ProgramCache(asGl(mock), SHADERS);
    const misreg = cache.getProgram("riso_misregister@1");
    const m = meta("riso_misregister@1");
    expect(() => cache.uploadUniforms(misreg, m, RUNTIME, {})).toThrow(/missing uniform u_offsetPx/);
    expect(() => cache.uploadUniforms(misreg, m, RUNTIME, { u_offsetPx: [1, 2], u_extra: 1 })).toThrow(/no uniform u_extra/);
    expect(() => cache.uploadUniforms(misreg, m, RUNTIME, { u_offsetPx: [1, 2, 3] })).toThrow(/expects vec2/);
    const layer = cache.getProgram("ink_layer@1");
    const lm = meta("ink_layer@1");
    expect(() => cache.uploadUniforms(layer, lm, RUNTIME, { u_inkIndex: 0.5, u_palette: [], u_paletteCount: 0 })).toThrow(/expects int/);
    const nine = new Array(9).fill([0, 0, 0, 1]);
    expect(() => cache.uploadUniforms(layer, lm, RUNTIME, { u_inkIndex: 0, u_palette: nine, u_paletteCount: 9 })).toThrow(/at most 8/);
    cache.dispose();
  });

  it("skips redundant useProgram calls and makes no GL calls when disposed after a context loss", () => {
    const mock = new MockWebGL2RenderingContext();
    const cache = new ProgramCache(asGl(mock), SHADERS);
    const a = cache.getProgram("mask_to_gray@1");
    const b = cache.getProgram("output@1");
    const uses = (): number => mock.calls.filter((c) => c === "useProgram").length;
    const before = uses();
    cache.use(b); // already current after linking b
    cache.use(a);
    cache.use(a);
    expect(uses()).toBe(before + 1);

    const calls = mock.calls.length;
    cache.dispose({ contextLost: true });
    expect(mock.calls.length).toBe(calls);
    expect(cache.getStats().programCount).toBe(0);
    expect(() => cache.getProgram("output@1")).toThrow(/after dispose/);
  });
});
