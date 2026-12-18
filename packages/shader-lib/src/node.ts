/**
 * Node-only helpers (`@inkgraph/shader-lib/node`): read the canonical `.glsl`
 * files from `packages/shader-lib/shaders/` on disk. Kept out of the main
 * entry point so browser bundles never see `node:fs`.
 *
 * `services/render-cli` (Python) reads the same files directly; there is one
 * copy of each kernel (invariant 3).
 */
import { readFileSync, readdirSync } from "node:fs";
import { isAbsolute, join, normalize, relative, sep } from "node:path";
import { fileURLToPath } from "node:url";
import {
  assembleFragmentShader,
  assembleVertexShader,
  type AssembledShader,
  type ShaderSourceMap,
  type ShaderTarget,
} from "./assembler.js";
import { FULLSCREEN_VERTEX_FILE, allShaderFiles } from "./manifest.js";

/**
 * Absolute path of `packages/shader-lib/shaders/`. Resolves the same from
 * `src/` (tests, ts runners) and from `dist/` (built package), since both sit
 * one level below the package root.
 */
export const SHADER_ROOT: string = fileURLToPath(new URL("../shaders/", import.meta.url));

/** Resolve a manifest path (relative to `shaders/`) safely inside SHADER_ROOT. */
function resolveShaderPath(relPath: string): string {
  if (isAbsolute(relPath)) throw new Error(`shader path must be relative to shaders/: ${relPath}`);
  const full = normalize(join(SHADER_ROOT, relPath));
  const rel = relative(SHADER_ROOT, full);
  if (rel === "" || rel.startsWith("..") || isAbsolute(rel)) {
    throw new Error(`shader path escapes shaders/: ${relPath}`);
  }
  return full;
}

/** Read one shader file by its manifest path, e.g. `kernels/am_halftone@1.glsl`. */
export function readShaderText(relPath: string): string {
  return readFileSync(resolveShaderPath(relPath), "utf8");
}

/** Read every file the manifest references, keyed by manifest path (sorted). */
export function loadAllShaderSources(): ShaderSourceMap {
  const out: Record<string, string> = {};
  for (const file of allShaderFiles()) out[file] = readShaderText(file);
  return out;
}

/** Every `.glsl` file under `shaders/`, as sorted manifest-style paths (`/` separators). */
export function listShaderFilesOnDisk(): readonly string[] {
  const found: string[] = [];
  const walk = (dir: string): void => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name);
      if (entry.isDirectory()) walk(full);
      else if (entry.isFile() && entry.name.endsWith(".glsl")) {
        found.push(relative(SHADER_ROOT, full).split(sep).join("/"));
      }
    }
  };
  walk(SHADER_ROOT);
  return found.sort();
}

/** Assemble a kernel's fragment shader straight from disk. */
export function assembleKernelFromDisk(kernelId: string, target: ShaderTarget): AssembledShader {
  return assembleFragmentShader(kernelId, loadAllShaderSources(), target);
}

/** Assemble the shared fullscreen vertex shader straight from disk. */
export function assembleVertexFromDisk(target: ShaderTarget): string {
  return assembleVertexShader(readShaderText(FULLSCREEN_VERTEX_FILE), target);
}
