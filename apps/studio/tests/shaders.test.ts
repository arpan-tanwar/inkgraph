import { KERNEL_MANIFEST, allShaderFiles, assembleFragmentShader, validateKernelSource } from "@inkgraph/shader-lib";
import { listShaderFilesOnDisk, loadAllShaderSources } from "@inkgraph/shader-lib/node";
import { describe, expect, it } from "vitest";

import { STUDIO_SHADERS, shaderSourceBytes } from "../src/lib/shaders";

describe("STUDIO_SHADERS", () => {
  it("has exactly the files the shader-lib manifest references", () => {
    expect(Object.keys(STUDIO_SHADERS)).toEqual([...allShaderFiles()]);
  });

  it("bundles every .glsl file in packages/shader-lib/shaders", () => {
    expect(Object.keys(STUDIO_SHADERS).sort()).toEqual([...listShaderFilesOnDisk()].sort());
  });

  it("is byte-identical to the canonical files on disk (one copy of each kernel)", () => {
    const disk = loadAllShaderSources();
    for (const [file, text] of Object.entries(STUDIO_SHADERS)) {
      expect(text, file).toBe(disk[file]);
    }
  });

  it("assembles and validates every kernel for WebGL2", () => {
    for (const kernel of KERNEL_MANIFEST) {
      const body = STUDIO_SHADERS[kernel.file];
      expect(body, kernel.file).toBeTypeOf("string");
      expect(validateKernelSource(body ?? "", kernel)).toEqual([]);
      const assembled = assembleFragmentShader(kernel.id, STUDIO_SHADERS, "webgl2");
      expect(assembled.source.startsWith("#version 300 es\n")).toBe(true);
      expect(assembled.source.endsWith(body ?? "")).toBe(true);
    }
  });

  it("is frozen and reports its size", () => {
    expect(Object.isFrozen(STUDIO_SHADERS)).toBe(true);
    expect(shaderSourceBytes()).toBe(Object.values(STUDIO_SHADERS).reduce((n, s) => n + s.length, 0));
    expect(shaderSourceBytes()).toBeGreaterThan(1000);
  });
});
