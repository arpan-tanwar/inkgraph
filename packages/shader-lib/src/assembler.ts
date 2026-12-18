/**
 * Shader assembly and kernel hygiene checks. Pure string functions with no
 * runtime APIs: callers supply GLSL sources (read from disk in Node via
 * `@inkgraph/shader-lib/node`, or bundled as raw strings in the browser).
 *
 * Assembly never edits a kernel body (invariant 3). A fragment shader is:
 *
 *   <target header>                     "#version 300 es"  or
 *                                       "#version 330 core" + "#define INKGRAPH_DESKTOP 1"
 *   // --- module: preamble ---         shared modules, in COMMON_MODULES order
 *   ...
 *   // --- kernel: <id> ---
 *   <kernel body bytes, untouched>
 *
 * Only the header differs between targets, so everything after it is
 * byte-identical for WebGL2 and moderngl.
 */
import {
  COMMON_MODULES,
  FRAGMENT_OUTPUT,
  RUNTIME_UNIFORMS,
  getKernelMeta,
  type CommonModuleName,
  type KernelMeta,
} from "./manifest.js";

export type ShaderTarget = "webgl2" | "desktop330";

export const SHADER_TARGETS: readonly ShaderTarget[] = ["desktop330", "webgl2"];

/** The exact header text each target gets, including the trailing newline. */
export const SHADER_HEADERS: Readonly<Record<ShaderTarget, string>> = {
  webgl2: "#version 300 es\n",
  desktop330: "#version 330 core\n#define INKGRAPH_DESKTOP 1\n",
};

/** GLSL sources keyed by path relative to `shaders/` (e.g. `kernels/am_halftone@1.glsl`). */
export type ShaderSourceMap = Readonly<Record<string, string>>;

export interface AssembledShader {
  readonly kernelId: string;
  readonly target: ShaderTarget;
  /** Complete shader source, ready for `shaderSource()` / `moderngl.Program`. */
  readonly source: string;
  /** The target header (`source.slice(0, header.length) === header`). */
  readonly header: string;
  /** Offset in `source` where the untouched kernel body starts. */
  readonly bodyOffset: number;
  /** 1-based line number in `source` of the body's first line, for mapping compile errors. */
  readonly bodyStartLine: number;
  /** Modules included, in emitted order. */
  readonly modules: readonly CommonModuleName[];
}

export type ShaderIssueCode =
  | "E_VERSION_DIRECTIVE"
  | "E_TRIG_HASH"
  | "E_RAND_CALL"
  | "E_UNBALANCED"
  | "E_NO_MAIN"
  | "E_NO_FRAGCOLOR"
  | "E_REDECLARED_RUNTIME"
  | "E_MISSING_UNIFORM"
  | "E_UNIFORM_TYPE"
  | "E_UNDECLARED_UNIFORM"
  | "E_MISSING_SAMPLER"
  | "E_INCLUDES"
  | "E_MISSING_INCLUDE";

export interface ShaderIssue {
  readonly code: ShaderIssueCode;
  readonly message: string;
  /** 1-based line in the checked source, when the issue has a location. */
  readonly line?: number;
}

// ---------------------------------------------------------------------------
// Source utilities
// ---------------------------------------------------------------------------

/**
 * Replace comments with spaces, preserving newlines so offsets and line
 * numbers still match the original source.
 */
export function stripGlslComments(source: string): string {
  let out = "";
  let i = 0;
  while (i < source.length) {
    const two = source.slice(i, i + 2);
    if (two === "//") {
      while (i < source.length && source[i] !== "\n") {
        out += " ";
        i++;
      }
    } else if (two === "/*") {
      const end = source.indexOf("*/", i + 2);
      const stop = end === -1 ? source.length : end + 2;
      for (; i < stop; i++) out += source[i] === "\n" ? "\n" : " ";
    } else {
      out += source[i] ?? "";
      i++;
    }
  }
  return out;
}

function lineAt(source: string, offset: number): number {
  let line = 1;
  for (let i = 0; i < offset && i < source.length; i++) if (source[i] === "\n") line++;
  return line;
}

function countLines(text: string): number {
  let n = 0;
  for (const ch of text) if (ch === "\n") n++;
  return n;
}

/** Check that `{}`, `()` and `[]` are balanced and properly nested (comments ignored). */
export function checkBalance(source: string): readonly ShaderIssue[] {
  const code = stripGlslComments(source);
  const pairs: Readonly<Record<string, string>> = { ")": "(", "]": "[", "}": "{" };
  const stack: { readonly ch: string; readonly offset: number }[] = [];
  for (let i = 0; i < code.length; i++) {
    const ch = code[i] ?? "";
    if (ch === "(" || ch === "[" || ch === "{") {
      stack.push({ ch, offset: i });
    } else if (ch === ")" || ch === "]" || ch === "}") {
      const top = stack.pop();
      if (top === undefined || top.ch !== pairs[ch]) {
        return [{ code: "E_UNBALANCED", message: `unexpected '${ch}'`, line: lineAt(code, i) }];
      }
    }
  }
  const open = stack.pop();
  if (open !== undefined) {
    return [{ code: "E_UNBALANCED", message: `unclosed '${open.ch}'`, line: lineAt(code, open.offset) }];
  }
  return [];
}

const VERSION_RE = /^[ \t]*#[ \t]*version\b/m;
const TRIG_HASH_RE = /fract\s*\(\s*sin\s*\(/;
const RAND_RE = /(?<![A-Za-z0-9_])rand\s*\(/;

/**
 * Patterns banned in every GLSL file of shader-lib: `#version` (the assembler
 * owns the header), trigonometric hashing (vendor-dependent, section 4.2) and
 * `rand(` helpers. Checked on comment-free code.
 */
export function findBannedPatterns(source: string): readonly ShaderIssue[] {
  const code = stripGlslComments(source);
  const issues: ShaderIssue[] = [];
  const at = (re: RegExp): number | undefined => {
    const m = re.exec(code);
    return m === null ? undefined : lineAt(code, m.index);
  };
  const version = at(VERSION_RE);
  if (version !== undefined) {
    issues.push({ code: "E_VERSION_DIRECTIVE", message: "#version is added by the assembler, never by a shader file", line: version });
  }
  const trig = at(TRIG_HASH_RE);
  if (trig !== undefined) {
    issues.push({ code: "E_TRIG_HASH", message: "trigonometric hash is vendor-dependent; use pcgHash/pcg2d/inkHash01", line: trig });
  }
  const rand = at(RAND_RE);
  if (rand !== undefined) {
    issues.push({ code: "E_RAND_CALL", message: "rand() is not deterministic across GPUs; use inkHash01", line: rand });
  }
  return issues;
}

const escapeRe = (s: string): string => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");

interface UniformDecl {
  readonly type: string;
  readonly arrayLength: number | undefined;
  readonly line: number;
}

/** Top-level `uniform` declarations in comment-free code, keyed by name. */
function parseUniforms(code: string): ReadonlyMap<string, UniformDecl> {
  const re = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[\s*(\d+)\s*\])?\s*;/g;
  const out = new Map<string, UniformDecl>();
  for (const m of code.matchAll(re)) {
    const [, type, name, len] = m;
    if (type === undefined || name === undefined) continue;
    out.set(name, {
      type,
      arrayLength: len === undefined ? undefined : Number.parseInt(len, 10),
      line: lineAt(code, m.index ?? 0),
    });
  }
  return out;
}

/** Which common modules (by `provides`) a body calls into. */
function modulesCalled(code: string): ReadonlySet<CommonModuleName> {
  const used = new Set<CommonModuleName>();
  for (const mod of COMMON_MODULES) {
    for (const fn of mod.provides) {
      if (new RegExp(`(?<![A-Za-z0-9_])${escapeRe(fn)}\\s*\\(`).test(code)) {
        used.add(mod.name);
        break;
      }
    }
  }
  return used;
}

/**
 * Validate a kernel body against its manifest entry. Returns an empty list
 * for a clean kernel. Checks:
 *
 * - banned patterns (see {@link findBannedPatterns}) and balanced brackets;
 * - `void main()` is defined and `fragColor` is assigned;
 * - runtime uniforms and `fragColor` are not redeclared (the preamble owns them);
 * - every manifest uniform and sampler is declared with the right GLSL type,
 *   and every declared uniform is in the manifest (so runtimes know its type);
 * - `includes` starts with `preamble`, follows COMMON_MODULES order, and
 *   covers every module whose functions the body calls.
 */
export function validateKernelSource(source: string, meta: KernelMeta): readonly ShaderIssue[] {
  const issues: ShaderIssue[] = [...findBannedPatterns(source), ...checkBalance(source)];
  const code = stripGlslComments(source);

  if (!/\bvoid\s+main\s*\(\s*(?:void\s*)?\)/.test(code)) {
    issues.push({ code: "E_NO_MAIN", message: "kernel must define void main()" });
  }
  if (!new RegExp(`(?<![A-Za-z0-9_.])${FRAGMENT_OUTPUT}\\s*(?:\\.[xyzwrgba]+\\s*)?=(?!=)`).test(code)) {
    issues.push({ code: "E_NO_FRAGCOLOR", message: `kernel must assign ${FRAGMENT_OUTPUT}` });
  }
  const outDecl = new RegExp(`\\bout\\s+(?:(?:highp|mediump|lowp)\\s+)?vec4\\s+${FRAGMENT_OUTPUT}\\b`).exec(code);
  if (outDecl !== null) {
    issues.push({
      code: "E_REDECLARED_RUNTIME",
      message: `${FRAGMENT_OUTPUT} is declared by the preamble`,
      line: lineAt(code, outDecl.index),
    });
  }

  const declared = parseUniforms(code);
  for (const rt of RUNTIME_UNIFORMS) {
    const d = declared.get(rt.name);
    if (d !== undefined) {
      issues.push({ code: "E_REDECLARED_RUNTIME", message: `${rt.name} is declared by the preamble`, line: d.line });
    }
  }

  const expected = new Map<string, { readonly type: string; readonly arrayLength: number | undefined; readonly kind: "uniform" | "sampler" }>();
  for (const u of meta.uniforms) expected.set(u.name, { type: u.type, arrayLength: u.arrayLength, kind: "uniform" });
  for (const t of meta.inputs) expected.set(t.sampler, { type: "sampler2D", arrayLength: undefined, kind: "sampler" });
  for (const r of meta.resources) expected.set(r.sampler, { type: "sampler2D", arrayLength: undefined, kind: "sampler" });

  for (const [name, want] of [...expected].sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0))) {
    const got = declared.get(name);
    if (got === undefined) {
      issues.push({
        code: want.kind === "sampler" ? "E_MISSING_SAMPLER" : "E_MISSING_UNIFORM",
        message: `${meta.id} must declare uniform ${want.type} ${name}${want.arrayLength === undefined ? "" : `[${want.arrayLength}]`}`,
      });
    } else if (got.type !== want.type || got.arrayLength !== want.arrayLength) {
      const fmt = (t: string, n: number | undefined): string => (n === undefined ? t : `${t}[${n}]`);
      issues.push({
        code: "E_UNIFORM_TYPE",
        message: `${name} is declared as ${fmt(got.type, got.arrayLength)}, manifest says ${fmt(want.type, want.arrayLength)}`,
        line: got.line,
      });
    }
  }
  const runtimeNames = new Set(RUNTIME_UNIFORMS.map((u) => u.name));
  for (const [name, d] of declared) {
    if (!expected.has(name) && !runtimeNames.has(name)) {
      issues.push({ code: "E_UNDECLARED_UNIFORM", message: `uniform ${name} is not in the manifest for ${meta.id}`, line: d.line });
    }
  }

  const order = COMMON_MODULES.map((m) => m.name);
  const ranks = meta.includes.map((name) => order.indexOf(name));
  const sortedUnique = ranks.every((r, i) => r >= 0 && (i === 0 || r > (ranks[i - 1] ?? -1)));
  if (meta.includes[0] !== "preamble" || !sortedUnique) {
    issues.push({
      code: "E_INCLUDES",
      message: `includes must start with preamble and follow module order (${order.join(", ")}), got [${meta.includes.join(", ")}]`,
    });
  }
  for (const used of modulesCalled(code)) {
    if (!meta.includes.includes(used)) {
      issues.push({ code: "E_MISSING_INCLUDE", message: `${meta.id} calls into module ${used} but does not include it` });
    }
  }

  return issues;
}

// ---------------------------------------------------------------------------
// Assembly
// ---------------------------------------------------------------------------

function lookup(sources: ShaderSourceMap, file: string): string {
  if (!Object.hasOwn(sources, file)) throw new Error(`shader source not provided: ${file}`);
  const text = sources[file];
  if (text === undefined) throw new Error(`shader source not provided: ${file}`);
  return text;
}

const withNewline = (s: string): string => (s.endsWith("\n") ? s : `${s}\n`);

/** Prepend the target's version header to the shared vertex shader. */
export function assembleVertexShader(source: string, target: ShaderTarget): string {
  return SHADER_HEADERS[target] + source;
}

/**
 * Assemble a complete fragment shader for `kernelId`. Throws if the kernel is
 * unknown or a required source is missing (both are programmer errors).
 */
export function assembleFragmentShader(kernelId: string, sources: ShaderSourceMap, target: ShaderTarget): AssembledShader {
  const meta = getKernelMeta(kernelId);
  if (meta === undefined) throw new Error(`unknown kernel ${kernelId}`);

  const modules = COMMON_MODULES.filter((m) => meta.includes.includes(m.name));
  const header = SHADER_HEADERS[target];
  let prefix = header;
  for (const mod of modules) {
    prefix += `// --- module: ${mod.name} ---\n${withNewline(lookup(sources, mod.file))}`;
  }
  prefix += `// --- kernel: ${meta.id} ---\n`;
  const body = lookup(sources, meta.file);

  return {
    kernelId: meta.id,
    target,
    source: prefix + body,
    header,
    bodyOffset: prefix.length,
    bodyStartLine: countLines(prefix) + 1,
    modules: modules.map((m) => m.name),
  };
}
