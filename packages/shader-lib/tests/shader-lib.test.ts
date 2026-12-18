import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import {
  BUILTIN_KERNEL_IDS,
  COMMON_MODULES,
  FULLSCREEN_VERTEX_FILE,
  KERNEL_MANIFEST,
  SHADER_HEADERS,
  SHADER_TARGETS,
  allShaderFiles,
  assembleFragmentShader,
  assembleVertexShader,
  checkBalance,
  findBannedPatterns,
  getKernelMeta,
  validateKernelSource,
  type KernelMeta,
} from "../src/index.js";
import { assembleKernelFromDisk, listShaderFilesOnDisk, loadAllShaderSources, readShaderText } from "../src/node.js";

const SOURCES = loadAllShaderSources();

/** The 9 kernel ids graph-core's built-in registry references (Day 1). */
const REGISTRY_KERNEL_IDS = [
  "am_halftone@1",
  "dot_gain@1",
  "image_source@1",
  "ink_layer@1",
  "mask_to_gray@1",
  "output@1",
  "paper_stock@1",
  "riso_misregister@1",
  "spot_separation@1",
] as const;

/**
 * Uniform and sampler names each built-in kernel must accept, as produced by
 * graph-core's registry (`defaultUniforms` turns params and value inputs into
 * `u_<name>`; a palette adds `u_<name>Count`).
 */
const REGISTRY_UNIFORMS: Readonly<Record<(typeof REGISTRY_KERNEL_IDS)[number], readonly string[]>> = {
  "am_halftone@1": ["u_angleDeg", "u_dpi", "u_in", "u_lpi"],
  "dot_gain@1": ["u_amount", "u_in", "u_iterations"],
  "image_source@1": ["u_source"],
  "ink_layer@1": ["u_base", "u_coverage", "u_inkIndex", "u_palette", "u_paletteCount"],
  "mask_to_gray@1": ["u_in"],
  "output@1": ["u_in"],
  "paper_stock@1": ["u_grain", "u_tone"],
  "riso_misregister@1": ["u_in", "u_offsetPx"],
  "spot_separation@1": ["u_image", "u_inkIndex", "u_palette", "u_paletteCount"],
};

function kernel(id: string): KernelMeta {
  const meta = getKernelMeta(id);
  if (meta === undefined) throw new Error(`missing kernel ${id}`);
  return meta;
}

function source(file: string): string {
  const text = SOURCES[file];
  if (text === undefined) throw new Error(`missing source ${file}`);
  return text;
}

function boundNames(meta: KernelMeta): string[] {
  return [...meta.uniforms.map((u) => u.name), ...meta.inputs.map((i) => i.sampler), ...meta.resources.map((r) => r.sampler)].sort();
}

describe("manifest", () => {
  it("covers all 12 kernels, sorted deterministically by id with unique ids", () => {
    const ids = KERNEL_MANIFEST.map((k) => k.id);
    expect(ids).toHaveLength(12);
    expect(ids).toEqual([...ids].sort());
    expect(new Set(ids).size).toBe(ids.length);
    for (const k of KERNEL_MANIFEST) {
      expect(k.id).toBe(`${k.name}@${k.version}`);
      expect(k.file).toBe(`kernels/${k.id}.glsl`);
    }
  });

  it("contains every built-in kernel id from graph-core's registry", () => {
    for (const id of REGISTRY_KERNEL_IDS) expect(getKernelMeta(id), id).toBeDefined();
    expect([...BUILTIN_KERNEL_IDS]).toEqual([...REGISTRY_KERNEL_IDS]);
  });

  it("matches the kernel ids in graph-core/src/registry.ts when that file is present", () => {
    const registryPath = fileURLToPath(new URL("../../graph-core/src/registry.ts", import.meta.url));
    if (!existsSync(registryPath)) return;
    const text = readFileSync(registryPath, "utf8");
    const ids = [...text.matchAll(/kernel:\s*"([a-z_]+@\d+)"/g)].map((m) => m[1]).sort();
    expect(ids).toEqual([...REGISTRY_KERNEL_IDS]);
  });

  it("binds exactly the uniform and sampler names graph-core produces", () => {
    for (const id of REGISTRY_KERNEL_IDS) {
      expect(boundNames(kernel(id)), id).toEqual([...REGISTRY_UNIFORMS[id]].sort());
    }
  });

  it("keeps per-kernel lists sorted and marks dot_gain as a ping-pong pass", () => {
    for (const k of KERNEL_MANIFEST) {
      const names = k.uniforms.map((u) => u.name);
      expect(names, k.id).toEqual([...names].sort());
      const ports = k.inputs.map((i) => i.port);
      expect(ports, k.id).toEqual([...ports].sort());
      for (const input of k.inputs) expect(input.sampler).toBe(`u_${input.port}`);
    }
    const dotGain = kernel("dot_gain@1");
    expect(dotGain.pingPong).toBe(true);
    expect(dotGain.multiPass).toBe(true);
    expect(dotGain.iterationsUniform).toBe("u_iterations");
    expect(KERNEL_MANIFEST.filter((k) => k.pingPong).map((k) => k.id)).toEqual(["dot_gain@1"]);
  });
});

describe("shader files on disk", () => {
  it("has every manifest file and no stray .glsl files", () => {
    expect(listShaderFilesOnDisk()).toEqual([...allShaderFiles()]);
    expect(Object.keys(SOURCES)).toEqual([...allShaderFiles()]);
  });

  it("every kernel passes validateKernelSource with zero issues", () => {
    for (const k of KERNEL_MANIFEST) {
      expect(validateKernelSource(source(k.file), k), k.id).toEqual([]);
    }
  });

  it("contains no fract(sin( and no #version in any common module or kernel", () => {
    for (const [file, text] of Object.entries(SOURCES)) {
      expect(text.includes("fract(sin("), file).toBe(false);
      expect(/fract\s*\(\s*sin\s*\(/.test(text), file).toBe(false);
      expect(/^\s*#\s*version/m.test(text), file).toBe(false);
      expect(findBannedPatterns(text), file).toEqual([]);
    }
  });

  it("has balanced brackets in the vertex shader and common modules", () => {
    expect(checkBalance(source(FULLSCREEN_VERTEX_FILE))).toEqual([]);
    for (const mod of COMMON_MODULES) expect(checkBalance(source(mod.file)), mod.file).toEqual([]);
  });

  it("rejects paths that escape shaders/", () => {
    expect(() => readShaderText("../package.json")).toThrow(/escapes/);
    expect(() => readShaderText("/etc/hosts")).toThrow(/relative/);
  });
});

describe("assembly", () => {
  it("prepends exactly the target header to the vertex shader", () => {
    const vert = source(FULLSCREEN_VERTEX_FILE);
    expect(assembleVertexShader(vert, "webgl2")).toBe(`#version 300 es\n${vert}`);
    expect(assembleVertexShader(vert, "desktop330")).toBe(`#version 330 core\n#define INKGRAPH_DESKTOP 1\n${vert}`);
    for (const target of SHADER_TARGETS) expect(checkBalance(assembleVertexShader(vert, target))).toEqual([]);
  });

  it("swaps only the header between WebGL2 and desktop 330, keeping the kernel body byte-identical", () => {
    expect(SHADER_HEADERS.webgl2).toBe("#version 300 es\n");
    expect(SHADER_HEADERS.desktop330).toBe("#version 330 core\n#define INKGRAPH_DESKTOP 1\n");
    for (const k of KERNEL_MANIFEST) {
      const gl = assembleFragmentShader(k.id, SOURCES, "webgl2");
      const desk = assembleFragmentShader(k.id, SOURCES, "desktop330");
      expect(gl.source.startsWith("#version 300 es\n"), k.id).toBe(true);
      expect(desk.source.startsWith("#version 330 core\n#define INKGRAPH_DESKTOP 1\n"), k.id).toBe(true);
      expect(gl.source.slice(gl.header.length)).toBe(desk.source.slice(desk.header.length));
      // The kernel body is appended untouched.
      expect(gl.source.slice(gl.bodyOffset)).toBe(source(k.file));
      expect(desk.source.slice(desk.bodyOffset)).toBe(source(k.file));
      // Exactly one #version, on the first line.
      expect(gl.source.match(/#version/g)).toHaveLength(1);
      expect(desk.source.match(/#version/g)).toHaveLength(1);
    }
  });

  it("emits module banners in COMMON_MODULES order and reports the body line", () => {
    for (const k of KERNEL_MANIFEST) {
      const asm = assembleFragmentShader(k.id, SOURCES, "webgl2");
      expect(asm.modules).toEqual(k.includes);
      let cursor = 0;
      for (const name of asm.modules) {
        const at = asm.source.indexOf(`// --- module: ${name} ---\n`, cursor);
        expect(at, `${k.id}:${name}`).toBeGreaterThanOrEqual(cursor);
        cursor = at + 1;
      }
      const lines = asm.source.split("\n");
      const firstBodyLine = source(k.file).split("\n")[0];
      expect(lines[asm.bodyStartLine - 1]).toBe(firstBodyLine);
      expect(lines[asm.bodyStartLine - 2]).toBe(`// --- kernel: ${k.id} ---`);
    }
  });

  it("produces balanced, single-main fragment shaders for every kernel and target", () => {
    for (const k of KERNEL_MANIFEST) {
      for (const target of SHADER_TARGETS) {
        const asm = assembleFragmentShader(k.id, SOURCES, target);
        expect(checkBalance(asm.source), `${k.id} ${target}`).toEqual([]);
        expect(asm.source.match(/\bvoid\s+main\s*\(/g), `${k.id} ${target}`).toHaveLength(1);
        expect(asm.source.match(/\bout\s+vec4\s+fragColor\b/g), `${k.id} ${target}`).toHaveLength(1);
        expect(asm.source.match(/^precision highp float;$/m), `${k.id} ${target}`).not.toBeNull();
      }
    }
  });

  it("is deterministic", () => {
    for (const k of KERNEL_MANIFEST) {
      expect(assembleKernelFromDisk(k.id, "webgl2")).toEqual(assembleFragmentShader(k.id, SOURCES, "webgl2"));
    }
  });

  it("throws on unknown kernels and missing sources", () => {
    expect(() => assembleFragmentShader("nope@1", SOURCES, "webgl2")).toThrow(/unknown kernel/);
    const partial = { ...SOURCES };
    delete partial["common/color.glsl"];
    expect(() => assembleFragmentShader("output@1", partial, "webgl2")).toThrow(/not provided/);
  });
});

describe("validateKernelSource", () => {
  const meta = kernel("riso_misregister@1");
  const good = source(meta.file);
  const codesOf = (src: string, m: KernelMeta = meta): string[] => validateKernelSource(src, m).map((i) => i.code);

  it("flags a #version directive in a kernel body", () => {
    expect(codesOf(`#version 300 es\n${good}`)).toContain("E_VERSION_DIRECTIVE");
  });

  it("flags trigonometric hashes and rand()", () => {
    const trig = good.replace("void main() {", "float h(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }\nvoid main() {");
    expect(codesOf(trig)).toContain("E_TRIG_HASH");
    const rand = good.replace("void main() {", "float rand(vec2 p);\nvoid main() {");
    expect(codesOf(rand)).toContain("E_RAND_CALL");
  });

  it("ignores banned patterns inside comments", () => {
    expect(codesOf(`// never use fract(sin(x)) or rand(p)\n${good}`)).toEqual([]);
  });

  it("flags unbalanced brackets", () => {
    expect(codesOf(good.replace("void main() {", "void main() {{"))).toContain("E_UNBALANCED");
    expect(codesOf(good.replace("inkCanvasCoord()", "inkCanvasCoord("))).toContain("E_UNBALANCED");
  });

  it("flags a missing main or fragColor write", () => {
    expect(codesOf(good.replace("void main()", "void notMain()"))).toContain("E_NO_MAIN");
    expect(codesOf(good.replace(/fragColor\s*=/, "vec4 unused ="))).toContain("E_NO_FRAGCOLOR");
  });

  it("flags missing, mistyped and unlisted uniforms", () => {
    expect(codesOf(good.replace("uniform vec2 u_offsetPx;", ""))).toContain("E_MISSING_UNIFORM");
    expect(codesOf(good.replace("uniform sampler2D u_in;", ""))).toContain("E_MISSING_SAMPLER");
    expect(codesOf(good.replace("uniform vec2 u_offsetPx;", "uniform vec4 u_offsetPx;"))).toContain("E_UNIFORM_TYPE");
    expect(codesOf(good.replace("void main() {", "uniform float u_extra;\nvoid main() {"))).toContain("E_UNDECLARED_UNIFORM");
    expect(codesOf(good.replace("void main() {", "uniform vec2 u_tileSize;\nvoid main() {"))).toContain("E_REDECLARED_RUNTIME");
  });

  it("checks palette array lengths", () => {
    const sep = kernel("spot_separation@1");
    const wrong = source(sep.file).replace("uniform vec4 u_palette[8];", "uniform vec4 u_palette[4];");
    expect(codesOf(wrong, sep)).toContain("E_UNIFORM_TYPE");
  });

  it("flags kernels that call into a module they do not include", () => {
    const noColor: KernelMeta = { ...kernel("output@1"), includes: ["preamble"] };
    expect(codesOf(source(noColor.file), noColor)).toContain("E_MISSING_INCLUDE");
    const badOrder: KernelMeta = { ...kernel("output@1"), includes: ["color", "preamble"] };
    expect(codesOf(source(badOrder.file), badOrder)).toContain("E_INCLUDES");
  });
});
