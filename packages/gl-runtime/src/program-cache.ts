/**
 * Compiled kernel programs and typed uniform upload (docs/architecture.md,
 * section 5.5).
 *
 * - One fullscreen-triangle vertex shader is compiled once per cache and
 *   linked into every kernel program.
 * - Fragment shaders come from `assembleFragmentShader(kernelId, sources,
 *   "webgl2")`; kernel bodies are never edited (invariant 3).
 * - Uniform locations are looked up once at link time: the runtime uniforms
 *   (`u_canvasSize`, `u_tileOrigin`, `u_tileSize`), the kernel's own
 *   uniforms, its texture-input samplers (`u_<port>`) and its resource
 *   samplers (e.g. `u_source`). Sampler-to-unit assignment never changes, so
 *   it is uploaded once right after linking.
 * - Every failure path deletes the shader and program handles it created.
 *
 * Browser-safe: GL enums are read from the context, no Node APIs.
 */
import type { UniformValue } from "@inkgraph/graph-core";
import {
  FULLSCREEN_VERTEX_FILE,
  RUNTIME_UNIFORMS,
  assembleFragmentShader,
  assembleVertexShader,
  getKernelMeta,
  type AssembledShader,
  type KernelMeta,
  type ShaderSourceMap,
  type UniformMeta,
} from "@inkgraph/shader-lib";

/** Which step of program creation failed. */
export type ShaderStage = "vertex" | "fragment" | "link";

/** A shader failed to compile or a program failed to link. Carries the GL info log. */
export class ShaderCompileError extends Error {
  override readonly name = "ShaderCompileError";
  readonly stage: ShaderStage;
  readonly kernelId: string;
  /** The driver's info log, verbatim (may be empty on a lost context). */
  readonly infoLog: string;
  /**
   * 1-based line of the kernel body's first line in the assembled fragment
   * source, so `ERROR: 0:<line>` in the log can be mapped back to the
   * `.glsl` file (`line - bodyStartLine + 1`). Undefined for the vertex stage.
   */
  readonly bodyStartLine: number | undefined;

  constructor(stage: ShaderStage, kernelId: string, infoLog: string, bodyStartLine?: number) {
    const where =
      stage === "vertex"
        ? `the fullscreen vertex shader (${FULLSCREEN_VERTEX_FILE}) for kernel ${kernelId}`
        : stage === "fragment"
          ? `the fragment shader of kernel ${kernelId}`
          : `the program of kernel ${kernelId}`;
    const verb = stage === "link" ? "failed to link" : "failed to compile";
    const hint = bodyStartLine === undefined ? "" : ` (kernel body starts at line ${bodyStartLine} of the assembled source)`;
    super(`INKGRAPH: ${where} ${verb}${hint}:\n${infoLog.trim() === "" ? "(empty info log)" : infoLog.trim()}`);
    this.stage = stage;
    this.kernelId = kernelId;
    this.infoLog = infoLog;
    this.bodyStartLine = bodyStartLine;
  }
}

/** A sampler uniform and the texture unit it is permanently bound to. */
export interface TextureUnitBinding {
  /** Sampler uniform name, e.g. `u_in` or `u_source`. */
  readonly sampler: string;
  readonly unit: number;
  /** `input`: a texture input port; `resource`: an external resource from the plan. */
  readonly kind: "input" | "resource";
  /** Input port name (`kind: "input"`) or resource key (`kind: "resource"`). */
  readonly key: string;
}

export interface CompiledProgram {
  readonly kernelId: string;
  readonly program: WebGLProgram;
  /** Every uniform the runtime may set, by name; `null` if the driver optimized it out. */
  readonly uniforms: ReadonlyMap<string, WebGLUniformLocation | null>;
  readonly meta: KernelMeta;
  /** Texture inputs (sorted by port) on units 0..n-1, then resources (sorted by key). */
  readonly textureUnits: readonly TextureUnitBinding[];
}

/** Values of the three runtime uniforms (section 5.5), in canvas pixels. */
export interface RuntimeUniformValues {
  readonly u_canvasSize: readonly [number, number];
  readonly u_tileOrigin: readonly [number, number];
  readonly u_tileSize: readonly [number, number];
}

export interface ProgramCacheStats {
  /** Programs currently cached. */
  readonly programCount: number;
  /** Fragment shaders compiled and linked successfully over the cache's life. */
  readonly compileCount: number;
  /** Whether the shared vertex shader has been compiled. */
  readonly vertexShaderCompiled: boolean;
}

export interface ProgramCacheDisposeOptions {
  /** The context is lost: handles are already dead, so no `delete*` calls are made. */
  readonly contextLost?: boolean;
}

/**
 * Lazily compiles and caches one program per kernel id. Not safe to use
 * after `dispose()`.
 */
export class ProgramCache {
  readonly #gl: WebGL2RenderingContext;
  readonly #sources: ShaderSourceMap;
  readonly #programs = new Map<string, CompiledProgram>();
  #vertexShader: WebGLShader | null = null;
  #current: WebGLProgram | null = null;
  #compileCount = 0;
  #disposed = false;

  /**
   * @param shaderSources raw GLSL keyed by path relative to
   *   `packages/shader-lib/shaders/` (in Node: `loadAllShaderSources()` from
   *   `@inkgraph/shader-lib/node`; in a bundle: `?raw` imports).
   */
  constructor(gl: WebGL2RenderingContext, shaderSources: ShaderSourceMap) {
    this.#gl = gl;
    this.#sources = shaderSources;
  }

  /** The cached program for `kernelId`, compiling and linking it on first use. */
  getProgram(kernelId: string): CompiledProgram {
    this.#assertLive();
    const cached = this.#programs.get(kernelId);
    if (cached !== undefined) return cached;

    const meta = getKernelMeta(kernelId);
    if (meta === undefined) throw new Error(`ProgramCache: unknown kernel ${kernelId}`);
    const vertex = this.#getVertexShader(kernelId);
    const assembled = assembleFragmentShader(kernelId, this.#sources, "webgl2");
    const fragment = this.#compile(this.#gl.FRAGMENT_SHADER, assembled.source, "fragment", kernelId, assembled);
    const program = this.#link(vertex, fragment, kernelId);

    const compiled = this.#introspect(program, meta);
    this.#programs.set(kernelId, compiled);
    this.#compileCount += 1;
    return compiled;
  }

  /** True if `kernelId` is already compiled. */
  has(kernelId: string): boolean {
    return this.#programs.has(kernelId);
  }

  /** Make `compiled` the current program (skips redundant `useProgram` calls). */
  use(compiled: CompiledProgram): void {
    this.#assertLive();
    if (this.#current === compiled.program) return;
    this.#gl.useProgram(compiled.program);
    this.#current = compiled.program;
  }

  /**
   * Upload the runtime uniforms and the pass's kernel uniforms with the GLSL
   * type the manifest declares (`float` → `uniform1f`, `int` → `uniform1i`,
   * `vec2` → `uniform2f`, `vec4` → `uniform4f`, `vec4[N]` → zero-padded
   * `uniform4fv`). Makes `compiled` current first.
   *
   * Throws on a uniform the manifest does not know, a missing value, or a
   * value of the wrong shape: these are plan/manifest drift, and silently
   * skipping them would render wrong pixels.
   */
  uploadUniforms(
    compiled: CompiledProgram,
    meta: KernelMeta,
    runtimeUniforms: RuntimeUniformValues,
    passUniforms: Readonly<Record<string, UniformValue>>,
  ): void {
    this.use(compiled);
    for (const u of RUNTIME_UNIFORMS) this.#upload(compiled, u, runtimeUniforms[u.name as keyof RuntimeUniformValues]);

    const known = new Set(meta.uniforms.map((u) => u.name));
    for (const name of Object.keys(passUniforms)) {
      if (!known.has(name)) throw new Error(`ProgramCache: kernel ${meta.id} has no uniform ${name} (plan and manifest disagree)`);
    }
    for (const u of meta.uniforms) {
      if (!Object.hasOwn(passUniforms, u.name)) throw new Error(`ProgramCache: pass for ${meta.id} is missing uniform ${u.name}`);
      this.#upload(compiled, u, passUniforms[u.name] as UniformValue);
    }
  }

  getStats(): ProgramCacheStats {
    return {
      programCount: this.#programs.size,
      compileCount: this.#compileCount,
      vertexShaderCompiled: this.#vertexShader !== null,
    };
  }

  /**
   * Delete every cached program and the shared vertex shader. With
   * `{ contextLost: true }` only the tables are cleared. Idempotent.
   */
  dispose(options: ProgramCacheDisposeOptions = {}): void {
    if (this.#disposed) return;
    const gl = this.#gl;
    const callGl = options.contextLost !== true;
    if (callGl) {
      if (this.#current !== null) gl.useProgram(null);
      for (const compiled of this.#programs.values()) gl.deleteProgram(compiled.program);
      if (this.#vertexShader !== null) gl.deleteShader(this.#vertexShader);
    }
    this.#programs.clear();
    this.#vertexShader = null;
    this.#current = null;
    this.#disposed = true;
  }

  get disposed(): boolean {
    return this.#disposed;
  }

  // -------------------------------------------------------------------------

  #assertLive(): void {
    if (this.#disposed) throw new Error("ProgramCache: used after dispose()");
  }

  #getVertexShader(kernelId: string): WebGLShader {
    if (this.#vertexShader !== null) return this.#vertexShader;
    const source = this.#sources[FULLSCREEN_VERTEX_FILE];
    if (source === undefined || !Object.hasOwn(this.#sources, FULLSCREEN_VERTEX_FILE)) {
      throw new Error(`shader source not provided: ${FULLSCREEN_VERTEX_FILE}`);
    }
    this.#vertexShader = this.#compile(this.#gl.VERTEX_SHADER, assembleVertexShader(source, "webgl2"), "vertex", kernelId);
    return this.#vertexShader;
  }

  #compile(type: GLenum, source: string, stage: "vertex" | "fragment", kernelId: string, assembled?: AssembledShader): WebGLShader {
    const gl = this.#gl;
    // DOM typings say non-null, but createShader returns null on a lost context.
    const shader = gl.createShader(type) as WebGLShader | null;
    if (shader === null) throw new ShaderCompileError(stage, kernelId, "createShader returned null (is the WebGL context lost?)");
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (gl.getShaderParameter(shader, gl.COMPILE_STATUS) !== true) {
      const log = gl.getShaderInfoLog(shader) ?? "";
      gl.deleteShader(shader);
      throw new ShaderCompileError(stage, kernelId, log, assembled?.bodyStartLine);
    }
    return shader;
  }

  #link(vertex: WebGLShader, fragment: WebGLShader, kernelId: string): WebGLProgram {
    const gl = this.#gl;
    const program = gl.createProgram() as WebGLProgram | null;
    if (program === null) {
      gl.deleteShader(fragment);
      throw new ShaderCompileError("link", kernelId, "createProgram returned null (is the WebGL context lost?)");
    }
    gl.attachShader(program, vertex);
    gl.attachShader(program, fragment);
    gl.linkProgram(program);
    const ok = gl.getProgramParameter(program, gl.LINK_STATUS) === true;
    const log = ok ? "" : (gl.getProgramInfoLog(program) ?? "");
    // The linked program keeps its own copy; the per-kernel fragment shader is
    // not needed after linking. The shared vertex shader stays attached.
    gl.detachShader(program, fragment);
    gl.deleteShader(fragment);
    if (!ok) {
      gl.deleteProgram(program);
      throw new ShaderCompileError("link", kernelId, log);
    }
    return program;
  }

  #introspect(program: WebGLProgram, meta: KernelMeta): CompiledProgram {
    const gl = this.#gl;
    const textureUnits: TextureUnitBinding[] = [];
    for (const input of meta.inputs) {
      textureUnits.push({ sampler: input.sampler, unit: textureUnits.length, kind: "input", key: input.port });
    }
    for (const res of meta.resources) {
      textureUnits.push({ sampler: res.sampler, unit: textureUnits.length, kind: "resource", key: res.resource });
    }

    const names = [
      ...RUNTIME_UNIFORMS.map((u) => u.name),
      ...meta.uniforms.map((u) => u.name),
      ...textureUnits.map((t) => t.sampler),
    ];
    const uniforms = new Map<string, WebGLUniformLocation | null>();
    for (const name of names) uniforms.set(name, gl.getUniformLocation(program, name));

    // Sampler units are fixed for the program's lifetime: set them once.
    gl.useProgram(program);
    this.#current = program;
    for (const t of textureUnits) {
      const loc = uniforms.get(t.sampler) ?? null;
      if (loc !== null) gl.uniform1i(loc, t.unit);
    }

    return Object.freeze({ kernelId: meta.id, program, uniforms, meta, textureUnits: Object.freeze(textureUnits) });
  }

  #upload(compiled: CompiledProgram, u: UniformMeta, value: UniformValue | readonly number[] | undefined): void {
    const loc = compiled.uniforms.get(u.name) ?? null;
    if (value === undefined) throw new Error(`ProgramCache: no value for uniform ${u.name} of ${compiled.kernelId}`);
    const gl = this.#gl;
    const bad = (): never => {
      throw new TypeError(`ProgramCache: uniform ${u.name} of ${compiled.kernelId} expects ${describe(u)}, got ${JSON.stringify(value)}`);
    };

    if (u.arrayLength !== undefined) {
      if (u.type !== "vec4") bad();
      const length = u.arrayLength;
      if (!Array.isArray(value) || value.length > length) bad();
      const packed = new Float32Array(length * 4); // zero-padded past the last entry
      (value as readonly unknown[]).forEach((entry, i) => {
        if (!isNumberTuple(entry, 4)) bad();
        packed.set(entry as readonly number[], i * 4);
      });
      if (loc !== null) gl.uniform4fv(loc, packed);
      return;
    }

    switch (u.type) {
      case "float":
        if (typeof value !== "number" || !Number.isFinite(value)) bad();
        if (loc !== null) gl.uniform1f(loc, value as number);
        return;
      case "int":
        if (typeof value !== "number" || !Number.isInteger(value)) bad();
        if (loc !== null) gl.uniform1i(loc, value as number);
        return;
      case "vec2": {
        if (!isNumberTuple(value, 2)) bad();
        const [x, y] = value as readonly [number, number];
        if (loc !== null) gl.uniform2f(loc, x, y);
        return;
      }
      case "vec4": {
        if (!isNumberTuple(value, 4)) bad();
        const [x, y, z, w] = value as readonly [number, number, number, number];
        if (loc !== null) gl.uniform4f(loc, x, y, z, w);
        return;
      }
    }
  }
}

function isNumberTuple(value: unknown, length: number): boolean {
  return Array.isArray(value) && value.length === length && value.every((v) => typeof v === "number" && Number.isFinite(v));
}

function describe(u: UniformMeta): string {
  return u.arrayLength === undefined ? u.type : `${u.type}[${u.arrayLength}] (at most ${u.arrayLength} entries)`;
}
