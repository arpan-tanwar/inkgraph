/**
 * A recording mock of the parts of `WebGL2RenderingContext` gl-runtime uses.
 *
 * It tracks every created and deleted object, immutable texture storage,
 * texture parameters, framebuffer attachments and binding state, and it
 * behaves like a real context where that matters for correctness:
 *
 * - `checkFramebufferStatus` reports `FRAMEBUFFER_INCOMPLETE_ATTACHMENT` for
 *   an `RGBA16F` attachment unless `EXT_color_buffer_float` was enabled via
 *   `getExtension`, and for missing or deleted attachments.
 * - `texStorage2D` twice on one texture, or on a deleted one, throws.
 * - `drawArrays` throws on a feedback loop: the texture attached to the bound
 *   draw framebuffer is also bound to a texture unit.
 * - Calls on deleted objects throw, so use-after-delete bugs fail loudly.
 * - `getUniformLocation` parses the `uniform` declarations of the attached
 *   shaders, and `uniform*` calls throw unless the setter matches the
 *   declared GLSL type and the location belongs to the current program.
 * - `blitFramebuffer` checks bounds, matching formats and read != draw;
 *   `readPixels` checks the format/type combination against the attachment.
 * - A fragment source containing `INKGRAPH_MOCK_COMPILE_ERROR` fails to
 *   compile; `failLink = true` makes every link fail.
 *
 * Enum values match the WebGL2 spec.
 */

export const GL = {
  NO_ERROR: 0,
  TRIANGLES: 0x0004,
  TEXTURE_2D: 0x0de1,
  TEXTURE_MAG_FILTER: 0x2800,
  TEXTURE_MIN_FILTER: 0x2801,
  TEXTURE_WRAP_S: 0x2802,
  TEXTURE_WRAP_T: 0x2803,
  NEAREST: 0x2600,
  LINEAR: 0x2601,
  CLAMP_TO_EDGE: 0x812f,
  TEXTURE0: 0x84c0,
  RGBA8: 0x8058,
  R8: 0x8229,
  RGBA16F: 0x881a,
  RGBA32F: 0x8814,
  FRAMEBUFFER: 0x8d40,
  READ_FRAMEBUFFER: 0x8ca8,
  DRAW_FRAMEBUFFER: 0x8ca9,
  COLOR_ATTACHMENT0: 0x8ce0,
  FRAMEBUFFER_COMPLETE: 0x8cd5,
  FRAMEBUFFER_INCOMPLETE_ATTACHMENT: 0x8cd6,
  FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT: 0x8cd7,
  FRAGMENT_SHADER: 0x8b30,
  VERTEX_SHADER: 0x8b31,
  COMPILE_STATUS: 0x8b81,
  LINK_STATUS: 0x8b82,
  MAX_TEXTURE_SIZE: 0x0d33,
  NONE: 0,
  RGBA: 0x1908,
  UNSIGNED_BYTE: 0x1401,
  FLOAT: 0x1406,
  COLOR_BUFFER_BIT: 0x4000,
  UNPACK_ALIGNMENT: 0x0cf5,
  UNPACK_FLIP_Y_WEBGL: 0x9240,
  UNPACK_PREMULTIPLY_ALPHA_WEBGL: 0x9241,
  UNPACK_COLORSPACE_CONVERSION_WEBGL: 0x9243,
  BROWSER_DEFAULT_WEBGL: 0x9244,
  BLEND: 0x0be2,
  CULL_FACE: 0x0b44,
  DEPTH_TEST: 0x0b71,
  STENCIL_TEST: 0x0b90,
  SCISSOR_TEST: 0x0c11,
} as const;

/** The compile-failure trigger understood by the mock's `compileShader`. */
export const MOCK_COMPILE_ERROR_TOKEN = "INKGRAPH_MOCK_COMPILE_ERROR";

const COLOR_RENDERABLE_CORE = new Set<number>([GL.RGBA8, GL.R8]);
const FLOAT_FORMATS = new Set<number>([GL.RGBA16F, GL.RGBA32F]);

export interface TexStorageCall {
  readonly texture: MockTexture;
  readonly target: number;
  readonly levels: number;
  readonly internalFormat: number;
  readonly width: number;
  readonly height: number;
}

export interface MockTexture {
  readonly kind: "texture";
  readonly id: number;
  deleted: boolean;
  storage: { levels: number; internalFormat: number; width: number; height: number } | null;
  readonly params: Map<number, number>;
}

export interface MockFramebuffer {
  readonly kind: "framebuffer";
  readonly id: number;
  deleted: boolean;
  colorAttachment: MockTexture | null;
}

export interface MockShader {
  readonly kind: "shader";
  readonly id: number;
  readonly type: number;
  deleted: boolean;
  source: string;
  compiled: boolean;
}

export interface MockProgram {
  readonly kind: "program";
  readonly id: number;
  deleted: boolean;
  readonly shaders: MockShader[];
  linked: boolean;
  readonly locations: Map<string, MockUniformLocation | null>;
  readonly uniformValues: Map<string, UniformRecord>;
  /** Source of the fragment shader at successful link time (it may be detached afterwards). */
  linkedFragmentSource: string | null;
}

export interface MockVertexArray {
  readonly kind: "vertexArray";
  readonly id: number;
  deleted: boolean;
}

/** A declared uniform found by parsing the program's shader sources. */
export interface MockUniformLocation {
  readonly kind: "uniformLocation";
  readonly program: MockProgram;
  readonly name: string;
  /** GLSL type as declared, e.g. `vec4` or `sampler2D`. */
  readonly type: string;
  readonly arrayLength: number | undefined;
}

/** The last value set for one uniform: which setter, with which numbers. */
export interface UniformRecord {
  readonly setter: "uniform1f" | "uniform1i" | "uniform2f" | "uniform4f" | "uniform4fv";
  readonly type: string;
  readonly values: readonly number[];
}

export interface TexSubImageCall {
  readonly texture: MockTexture;
  readonly width: number;
  readonly height: number;
  readonly format: number;
  readonly type: number;
  /** `pixelStorei` state at upload time. */
  readonly pixelStore: ReadonlyMap<number, number | boolean>;
  readonly source: unknown;
}

export interface BlitRecord {
  readonly read: MockFramebuffer;
  readonly draw: MockFramebuffer | null;
  readonly src: readonly [number, number, number, number];
  readonly dst: readonly [number, number, number, number];
  readonly mask: number;
  readonly filter: number;
}

export interface ClearRecord {
  readonly framebuffer: MockFramebuffer | null;
  readonly color: readonly [number, number, number, number];
}

export interface ReadPixelsRecord {
  readonly framebuffer: MockFramebuffer;
  readonly rect: readonly [number, number, number, number];
  readonly format: number;
  readonly type: number;
}

export interface DrawRecord {
  readonly framebuffer: MockFramebuffer | null;
  readonly target: MockTexture | null;
  /** Textures bound to units at draw time, by unit index. */
  readonly sampled: ReadonlyMap<number, MockTexture>;
  readonly program: MockProgram | null;
  readonly viewport: readonly [number, number, number, number];
  readonly vertexArray: MockVertexArray | null;
  /** Snapshot of the current program's uniform values at draw time. */
  readonly uniforms: ReadonlyMap<string, UniformRecord>;
}

export interface MockGlOptions {
  /** Whether `getExtension("EXT_color_buffer_float")` succeeds. Default true. */
  readonly colorBufferFloat?: boolean;
  /** Report every framebuffer as incomplete (allocation failure tests). */
  readonly forceIncompleteFramebuffers?: boolean;
  readonly maxTextureSize?: number;
  readonly drawingBufferWidth?: number;
  readonly drawingBufferHeight?: number;
}

/** The recording mock. Cast with {@link asGl} where a `WebGL2RenderingContext` is expected. */
export class MockWebGL2 {
  // Enum constants, exposed as instance properties like a real context.
  readonly NO_ERROR = GL.NO_ERROR;
  readonly TRIANGLES = GL.TRIANGLES;
  readonly TEXTURE_2D = GL.TEXTURE_2D;
  readonly TEXTURE_MAG_FILTER = GL.TEXTURE_MAG_FILTER;
  readonly TEXTURE_MIN_FILTER = GL.TEXTURE_MIN_FILTER;
  readonly TEXTURE_WRAP_S = GL.TEXTURE_WRAP_S;
  readonly TEXTURE_WRAP_T = GL.TEXTURE_WRAP_T;
  readonly NEAREST = GL.NEAREST;
  readonly LINEAR = GL.LINEAR;
  readonly CLAMP_TO_EDGE = GL.CLAMP_TO_EDGE;
  readonly TEXTURE0 = GL.TEXTURE0;
  readonly RGBA8 = GL.RGBA8;
  readonly R8 = GL.R8;
  readonly RGBA16F = GL.RGBA16F;
  readonly RGBA32F = GL.RGBA32F;
  readonly FRAMEBUFFER = GL.FRAMEBUFFER;
  readonly READ_FRAMEBUFFER = GL.READ_FRAMEBUFFER;
  readonly DRAW_FRAMEBUFFER = GL.DRAW_FRAMEBUFFER;
  readonly COLOR_ATTACHMENT0 = GL.COLOR_ATTACHMENT0;
  readonly FRAMEBUFFER_COMPLETE = GL.FRAMEBUFFER_COMPLETE;
  readonly FRAMEBUFFER_INCOMPLETE_ATTACHMENT = GL.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
  readonly FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT = GL.FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;
  readonly FRAGMENT_SHADER = GL.FRAGMENT_SHADER;
  readonly VERTEX_SHADER = GL.VERTEX_SHADER;
  readonly COMPILE_STATUS = GL.COMPILE_STATUS;
  readonly LINK_STATUS = GL.LINK_STATUS;
  readonly MAX_TEXTURE_SIZE = GL.MAX_TEXTURE_SIZE;
  readonly NONE = GL.NONE;
  readonly RGBA = GL.RGBA;
  readonly UNSIGNED_BYTE = GL.UNSIGNED_BYTE;
  readonly FLOAT = GL.FLOAT;
  readonly COLOR_BUFFER_BIT = GL.COLOR_BUFFER_BIT;
  readonly UNPACK_ALIGNMENT = GL.UNPACK_ALIGNMENT;
  readonly UNPACK_FLIP_Y_WEBGL = GL.UNPACK_FLIP_Y_WEBGL;
  readonly UNPACK_PREMULTIPLY_ALPHA_WEBGL = GL.UNPACK_PREMULTIPLY_ALPHA_WEBGL;
  readonly UNPACK_COLORSPACE_CONVERSION_WEBGL = GL.UNPACK_COLORSPACE_CONVERSION_WEBGL;
  readonly BROWSER_DEFAULT_WEBGL = GL.BROWSER_DEFAULT_WEBGL;
  readonly BLEND = GL.BLEND;
  readonly CULL_FACE = GL.CULL_FACE;
  readonly DEPTH_TEST = GL.DEPTH_TEST;
  readonly STENCIL_TEST = GL.STENCIL_TEST;
  readonly SCISSOR_TEST = GL.SCISSOR_TEST;

  colorBufferFloat: boolean;
  forceIncompleteFramebuffers: boolean;
  /** Make every `linkProgram` fail. */
  failLink = false;
  /** Set by `loseContext()`; `isContextLost()` reports it. */
  lost = false;
  readonly maxTextureSize: number;
  drawingBufferWidth: number;
  drawingBufferHeight: number;

  readonly textures: MockTexture[] = [];
  readonly framebuffers: MockFramebuffer[] = [];
  readonly shaders: MockShader[] = [];
  readonly programs: MockProgram[] = [];
  readonly vertexArrays: MockVertexArray[] = [];
  readonly texStorageCalls: TexStorageCall[] = [];
  readonly draws: DrawRecord[] = [];
  /** Every method call by name, in order. */
  readonly calls: string[] = [];
  /** Extension names requested via `getExtension`, in order. */
  readonly extensionRequests: string[] = [];
  readonly texSubImageCalls: TexSubImageCall[] = [];
  readonly blits: BlitRecord[] = [];
  readonly clears: ClearRecord[] = [];
  readonly readPixelsCalls: ReadPixelsRecord[] = [];
  /** Current `pixelStorei` state. */
  readonly pixelStore = new Map<number, number | boolean>();
  /** Capabilities currently enabled via `enable`. */
  readonly enabled = new Set<number>();

  #nextId = 1;
  #extensionsEnabled = new Set<string>();
  #activeUnit = 0;
  readonly #unitBindings = new Map<number, MockTexture>();
  #drawFramebuffer: MockFramebuffer | null = null;
  #readFramebuffer: MockFramebuffer | null = null;
  #program: MockProgram | null = null;
  #vertexArray: MockVertexArray | null = null;
  #viewport: readonly [number, number, number, number] = [0, 0, 0, 0];
  #clearColor: readonly [number, number, number, number] = [0, 0, 0, 0];

  constructor(options: MockGlOptions = {}) {
    this.colorBufferFloat = options.colorBufferFloat ?? true;
    this.forceIncompleteFramebuffers = options.forceIncompleteFramebuffers ?? false;
    this.maxTextureSize = options.maxTextureSize ?? 16384;
    this.drawingBufferWidth = options.drawingBufferWidth ?? 300;
    this.drawingBufferHeight = options.drawingBufferHeight ?? 150;
  }

  /** Simulate `WEBGL_lose_context.loseContext()`: `isContextLost()` turns true. */
  loseContext(): void {
    this.lost = true;
  }

  /** Simulate a restore. Real contexts invalidate every handle; tests create new ones afterwards. */
  restoreContext(): void {
    this.lost = false;
  }

  get liveShaders(): MockShader[] {
    return this.shaders.filter((x) => !x.deleted);
  }

  get livePrograms(): MockProgram[] {
    return this.programs.filter((x) => !x.deleted);
  }

  get liveVertexArrays(): MockVertexArray[] {
    return this.vertexArrays.filter((x) => !x.deleted);
  }

  get currentProgram(): MockProgram | null {
    return this.#program;
  }

  // --- Inspection helpers ---------------------------------------------------

  get liveTextures(): MockTexture[] {
    return this.textures.filter((t) => !t.deleted);
  }

  get liveFramebuffers(): MockFramebuffer[] {
    return this.framebuffers.filter((f) => !f.deleted);
  }

  get deleteCallCount(): number {
    return this.calls.filter((c) => c.startsWith("delete")).length;
  }

  get boundDrawFramebuffer(): MockFramebuffer | null {
    return this.#drawFramebuffer;
  }

  get activeTextureUnit(): number {
    return this.#activeUnit;
  }

  /** The texture bound to `TEXTURE_2D` on a unit (default: the active unit). */
  boundTexture(unit: number = this.#activeUnit): MockTexture | null {
    return this.#unitBindings.get(unit) ?? null;
  }

  /** Throw if the bound draw framebuffer's attachment is also bound to any texture unit. */
  assertNoFeedbackLoop(): void {
    const attached = this.#drawFramebuffer?.colorAttachment ?? null;
    if (attached === null) return;
    for (const [unit, tex] of this.#unitBindings) {
      if (tex === attached) {
        throw new Error(`feedback loop: texture #${tex.id} is attached to framebuffer #${this.#drawFramebuffer?.id} and bound to unit ${unit}`);
      }
    }
  }

  // --- Extensions and parameters ---------------------------------------------

  getExtension(name: string): object | null {
    this.calls.push("getExtension");
    this.extensionRequests.push(name);
    if (name === "EXT_color_buffer_float" && this.colorBufferFloat) {
      this.#extensionsEnabled.add(name);
      return {};
    }
    return null;
  }

  getParameter(pname: number): unknown {
    this.calls.push("getParameter");
    if (pname === GL.MAX_TEXTURE_SIZE) return this.maxTextureSize;
    return null;
  }

  getError(): number {
    return GL.NO_ERROR;
  }

  isContextLost(): boolean {
    return this.lost;
  }

  enable(cap: number): void {
    this.calls.push("enable");
    this.enabled.add(cap);
  }

  disable(cap: number): void {
    this.calls.push("disable");
    this.enabled.delete(cap);
  }

  pixelStorei(pname: number, param: number | boolean): void {
    this.calls.push("pixelStorei");
    this.pixelStore.set(pname, param);
  }

  // --- Textures -------------------------------------------------------------

  createTexture(): MockTexture {
    this.calls.push("createTexture");
    const tex: MockTexture = { kind: "texture", id: this.#nextId++, deleted: false, storage: null, params: new Map() };
    this.textures.push(tex);
    return tex;
  }

  deleteTexture(tex: MockTexture | null): void {
    this.calls.push("deleteTexture");
    if (tex === null) return;
    if (tex.deleted) throw new Error(`texture #${tex.id} deleted twice`);
    tex.deleted = true;
    for (const [unit, bound] of this.#unitBindings) if (bound === tex) this.#unitBindings.delete(unit);
  }

  activeTexture(unitEnum: number): void {
    this.calls.push("activeTexture");
    this.#activeUnit = unitEnum - GL.TEXTURE0;
  }

  bindTexture(target: number, tex: MockTexture | null): void {
    this.calls.push("bindTexture");
    if (target !== GL.TEXTURE_2D) throw new Error(`unsupported texture target 0x${target.toString(16)}`);
    if (tex === null) {
      this.#unitBindings.delete(this.#activeUnit);
      return;
    }
    this.#assertAlive(tex, "bindTexture");
    this.#unitBindings.set(this.#activeUnit, tex);
  }

  texStorage2D(target: number, levels: number, internalFormat: number, width: number, height: number): void {
    this.calls.push("texStorage2D");
    const tex = this.#requireBoundTexture(target, "texStorage2D");
    if (tex.storage !== null) throw new Error(`texStorage2D: texture #${tex.id} already has immutable storage`);
    if (width < 1 || height < 1 || width > this.maxTextureSize || height > this.maxTextureSize) {
      throw new Error(`texStorage2D: invalid size ${width}x${height}`);
    }
    tex.storage = { levels, internalFormat, width, height };
    this.texStorageCalls.push({ texture: tex, target, levels, internalFormat, width, height });
  }

  texSubImage2D(target: number, level: number, x: number, y: number, ...rest: unknown[]): void {
    this.calls.push("texSubImage2D");
    const tex = this.#requireBoundTexture(target, "texSubImage2D");
    if (tex.storage === null) throw new Error(`texSubImage2D: texture #${tex.id} has no storage`);
    if (level !== 0) throw new Error("texSubImage2D: only level 0 is mocked");
    let width: number;
    let height: number;
    let format: number;
    let type: number;
    let source: unknown;
    if (rest.length === 5) {
      [width, height, format, type, source] = rest as [number, number, number, number, unknown];
      const view = source as ArrayBufferView | null;
      if (view !== null && view.byteLength !== width * height * 4) {
        throw new Error(`texSubImage2D: ${view.byteLength} bytes for ${width}x${height} RGBA`);
      }
    } else {
      [format, type, source] = rest as [number, number, unknown];
      const s = source as { width: number; height: number };
      width = s.width;
      height = s.height;
    }
    if (x < 0 || y < 0 || x + width > tex.storage.width || y + height > tex.storage.height) {
      throw new Error(`texSubImage2D: region exceeds ${tex.storage.width}x${tex.storage.height}`);
    }
    this.texSubImageCalls.push({ texture: tex, width, height, format, type, pixelStore: new Map(this.pixelStore), source });
  }

  texParameteri(target: number, pname: number, param: number): void {
    this.calls.push("texParameteri");
    this.#requireBoundTexture(target, "texParameteri").params.set(pname, param);
  }

  // --- Framebuffers ----------------------------------------------------------

  createFramebuffer(): MockFramebuffer {
    this.calls.push("createFramebuffer");
    const fb: MockFramebuffer = { kind: "framebuffer", id: this.#nextId++, deleted: false, colorAttachment: null };
    this.framebuffers.push(fb);
    return fb;
  }

  deleteFramebuffer(fb: MockFramebuffer | null): void {
    this.calls.push("deleteFramebuffer");
    if (fb === null) return;
    if (fb.deleted) throw new Error(`framebuffer #${fb.id} deleted twice`);
    fb.deleted = true;
    if (this.#drawFramebuffer === fb) this.#drawFramebuffer = null;
    if (this.#readFramebuffer === fb) this.#readFramebuffer = null;
  }

  bindFramebuffer(target: number, fb: MockFramebuffer | null): void {
    this.calls.push("bindFramebuffer");
    if (fb !== null) this.#assertAlive(fb, "bindFramebuffer");
    if (target === GL.FRAMEBUFFER || target === GL.DRAW_FRAMEBUFFER) this.#drawFramebuffer = fb;
    if (target === GL.FRAMEBUFFER || target === GL.READ_FRAMEBUFFER) this.#readFramebuffer = fb;
  }

  framebufferTexture2D(target: number, attachment: number, texTarget: number, tex: MockTexture | null, level: number): void {
    this.calls.push("framebufferTexture2D");
    const fb = this.#boundFramebuffer(target);
    if (fb === null) throw new Error("framebufferTexture2D: no framebuffer bound");
    if (attachment !== GL.COLOR_ATTACHMENT0) throw new Error("framebufferTexture2D: only COLOR_ATTACHMENT0 is mocked");
    if (texTarget !== GL.TEXTURE_2D || level !== 0) throw new Error("framebufferTexture2D: expected TEXTURE_2D level 0");
    if (tex !== null) this.#assertAlive(tex, "framebufferTexture2D");
    fb.colorAttachment = tex;
  }

  checkFramebufferStatus(target: number): number {
    this.calls.push("checkFramebufferStatus");
    const fb = this.#boundFramebuffer(target);
    if (fb === null) return GL.FRAMEBUFFER_COMPLETE; // the default framebuffer
    if (this.forceIncompleteFramebuffers) return GL.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    const tex = fb.colorAttachment;
    if (tex === null || tex.deleted) return GL.FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT;
    if (tex.storage === null) return GL.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
    const format = tex.storage.internalFormat;
    const renderable =
      COLOR_RENDERABLE_CORE.has(format) || (FLOAT_FORMATS.has(format) && this.#extensionsEnabled.has("EXT_color_buffer_float"));
    return renderable ? GL.FRAMEBUFFER_COMPLETE : GL.FRAMEBUFFER_INCOMPLETE_ATTACHMENT;
  }

  // --- Shaders, programs, VAOs (for later stages) ---------------------------

  createShader(type: number): MockShader {
    this.calls.push("createShader");
    const shader: MockShader = { kind: "shader", id: this.#nextId++, type, deleted: false, source: "", compiled: false };
    this.shaders.push(shader);
    return shader;
  }

  shaderSource(shader: MockShader, source: string): void {
    this.calls.push("shaderSource");
    this.#assertAlive(shader, "shaderSource");
    shader.source = source;
  }

  compileShader(shader: MockShader): void {
    this.calls.push("compileShader");
    this.#assertAlive(shader, "compileShader");
    shader.compiled = shader.source.startsWith("#version 300 es") && !shader.source.includes(MOCK_COMPILE_ERROR_TOKEN);
  }

  getShaderParameter(shader: MockShader, pname: number): unknown {
    return pname === GL.COMPILE_STATUS ? shader.compiled : null;
  }

  getShaderInfoLog(shader: MockShader): string {
    if (shader.compiled) return "";
    if (shader.source.includes(MOCK_COMPILE_ERROR_TOKEN)) {
      const line = shader.source.slice(0, shader.source.indexOf(MOCK_COMPILE_ERROR_TOKEN)).split("\n").length;
      return `ERROR: 0:${line}: '${MOCK_COMPILE_ERROR_TOKEN}' : syntax error`;
    }
    return "ERROR: 0:1: missing #version 300 es";
  }

  deleteShader(shader: MockShader | null): void {
    this.calls.push("deleteShader");
    if (shader === null) return;
    if (shader.deleted) throw new Error(`shader #${shader.id} deleted twice`);
    shader.deleted = true;
  }

  createProgram(): MockProgram {
    this.calls.push("createProgram");
    const program: MockProgram = {
      kind: "program",
      id: this.#nextId++,
      deleted: false,
      shaders: [],
      linked: false,
      locations: new Map(),
      uniformValues: new Map(),
      linkedFragmentSource: null,
    };
    this.programs.push(program);
    return program;
  }

  attachShader(program: MockProgram, shader: MockShader): void {
    this.calls.push("attachShader");
    this.#assertAlive(program, "attachShader");
    program.shaders.push(shader);
  }

  detachShader(program: MockProgram, shader: MockShader): void {
    this.calls.push("detachShader");
    this.#assertAlive(program, "detachShader");
    const i = program.shaders.indexOf(shader);
    if (i < 0) throw new Error(`detachShader: shader #${shader.id} is not attached to program #${program.id}`);
    program.shaders.splice(i, 1);
  }

  linkProgram(program: MockProgram): void {
    this.calls.push("linkProgram");
    this.#assertAlive(program, "linkProgram");
    program.linked = !this.failLink && program.shaders.length === 2 && program.shaders.every((s) => s.compiled);
    if (program.linked) {
      program.linkedFragmentSource = program.shaders.find((x) => x.type === GL.FRAGMENT_SHADER)?.source ?? null;
      // Record the declared uniforms now, like a real linker; shaders may be detached afterwards.
      const re = /\buniform\s+(?:(?:highp|mediump|lowp)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[\s*(\d+)\s*\])?\s*;/g;
      for (const shader of program.shaders) {
        const code = shader.source.replace(/\/\/[^\n]*/g, "");
        for (const m of code.matchAll(re)) {
          const [, type, name, len] = m as unknown as [string, string, string, string | undefined];
          program.locations.set(name, {
            kind: "uniformLocation",
            program,
            name,
            type,
            arrayLength: len === undefined ? undefined : Number.parseInt(len, 10),
          });
        }
      }
    }
  }

  getUniformLocation(program: MockProgram, name: string): MockUniformLocation | null {
    this.calls.push("getUniformLocation");
    this.#assertAlive(program, "getUniformLocation");
    if (!program.linked) throw new Error(`getUniformLocation: program #${program.id} is not linked`);
    return program.locations.get(name) ?? null;
  }

  uniform1f(loc: MockUniformLocation | null, x: number): void {
    this.#setUniform("uniform1f", loc, [x], ["float"]);
  }

  uniform1i(loc: MockUniformLocation | null, x: number): void {
    if (!Number.isInteger(x)) throw new Error(`uniform1i: ${x} is not an integer`);
    this.#setUniform("uniform1i", loc, [x], ["int", "sampler2D"]);
  }

  uniform2f(loc: MockUniformLocation | null, x: number, y: number): void {
    this.#setUniform("uniform2f", loc, [x, y], ["vec2"]);
  }

  uniform4f(loc: MockUniformLocation | null, x: number, y: number, z: number, w: number): void {
    this.#setUniform("uniform4f", loc, [x, y, z, w], ["vec4"]);
  }

  uniform4fv(loc: MockUniformLocation | null, data: Float32Array | readonly number[]): void {
    if (data.length === 0 || data.length % 4 !== 0) throw new Error(`uniform4fv: length ${data.length} is not a positive multiple of 4`);
    if (loc !== null && data.length > 4 * (loc.arrayLength ?? 1)) {
      throw new Error(`uniform4fv: ${data.length} floats exceed ${loc.name}[${loc.arrayLength ?? 1}]`);
    }
    this.#setUniform("uniform4fv", loc, [...data], ["vec4"]);
  }

  getProgramParameter(program: MockProgram, pname: number): unknown {
    return pname === GL.LINK_STATUS ? program.linked : null;
  }

  getProgramInfoLog(program: MockProgram): string {
    return program.linked ? "" : "link failed";
  }

  useProgram(program: MockProgram | null): void {
    this.calls.push("useProgram");
    if (program !== null) this.#assertAlive(program, "useProgram");
    this.#program = program;
  }

  deleteProgram(program: MockProgram | null): void {
    this.calls.push("deleteProgram");
    if (program === null) return;
    if (program.deleted) throw new Error(`program #${program.id} deleted twice`);
    program.deleted = true;
    if (this.#program === program) this.#program = null;
  }

  createVertexArray(): MockVertexArray {
    this.calls.push("createVertexArray");
    const vao: MockVertexArray = { kind: "vertexArray", id: this.#nextId++, deleted: false };
    this.vertexArrays.push(vao);
    return vao;
  }

  bindVertexArray(vao: MockVertexArray | null): void {
    this.calls.push("bindVertexArray");
    if (vao !== null) this.#assertAlive(vao, "bindVertexArray");
    this.#vertexArray = vao;
  }

  deleteVertexArray(vao: MockVertexArray | null): void {
    this.calls.push("deleteVertexArray");
    if (vao === null) return;
    if (vao.deleted) throw new Error(`vertex array #${vao.id} deleted twice`);
    vao.deleted = true;
    if (this.#vertexArray === vao) this.#vertexArray = null;
  }

  viewport(x: number, y: number, w: number, h: number): void {
    this.calls.push("viewport");
    this.#viewport = [x, y, w, h];
  }

  clearColor(r: number, g: number, b: number, a: number): void {
    this.calls.push("clearColor");
    this.#clearColor = [r, g, b, a];
  }

  clear(mask: number): void {
    this.calls.push("clear");
    if (mask !== GL.COLOR_BUFFER_BIT) throw new Error("clear: only COLOR_BUFFER_BIT is mocked");
    this.clears.push({ framebuffer: this.#drawFramebuffer, color: this.#clearColor });
  }

  blitFramebuffer(
    sx0: number,
    sy0: number,
    sx1: number,
    sy1: number,
    dx0: number,
    dy0: number,
    dx1: number,
    dy1: number,
    mask: number,
    filter: number,
  ): void {
    this.calls.push("blitFramebuffer");
    const read = this.#readFramebuffer;
    const draw = this.#drawFramebuffer;
    if (read === null) throw new Error("blitFramebuffer: no read framebuffer bound");
    const src = read.colorAttachment;
    if (src === null || src.storage === null) throw new Error("blitFramebuffer: read framebuffer has no attachment");
    if (draw !== null && draw.colorAttachment === src) throw new Error("blitFramebuffer: read and draw images are the same (feedback)");
    const inBounds = (s: { width: number; height: number }, x0: number, y0: number, x1: number, y1: number): boolean =>
      x0 >= 0 && y0 >= 0 && x1 <= s.width && y1 <= s.height && x1 > x0 && y1 > y0;
    if (!inBounds(src.storage, sx0, sy0, sx1, sy1)) throw new Error(`blitFramebuffer: source rect out of bounds`);
    if (draw !== null) {
      const dst = draw.colorAttachment;
      if (dst === null || dst.storage === null) throw new Error("blitFramebuffer: draw framebuffer has no attachment");
      if (!inBounds(dst.storage, dx0, dy0, dx1, dy1)) throw new Error(`blitFramebuffer: destination rect out of bounds`);
      if (FLOAT_FORMATS.has(src.storage.internalFormat) !== FLOAT_FORMATS.has(dst.storage.internalFormat)) {
        throw new Error("blitFramebuffer: float and fixed-point formats cannot be blitted into each other");
      }
    }
    this.blits.push({ read, draw, src: [sx0, sy0, sx1, sy1], dst: [dx0, dy0, dx1, dy1], mask, filter });
  }

  readPixels(x: number, y: number, w: number, h: number, format: number, type: number, dst: ArrayBufferView): void {
    this.calls.push("readPixels");
    const fb = this.#readFramebuffer;
    if (fb === null) throw new Error("readPixels: reading the default framebuffer is not mocked");
    const tex = fb.colorAttachment;
    if (tex === null || tex.storage === null) throw new Error("readPixels: no attachment");
    if (format !== GL.RGBA) throw new Error("readPixels: only RGBA is mocked");
    const wanted = FLOAT_FORMATS.has(tex.storage.internalFormat) ? GL.FLOAT : GL.UNSIGNED_BYTE;
    if (type !== wanted) throw new Error(`readPixels: type 0x${type.toString(16)} is invalid for this attachment`);
    const bytesPer = type === GL.FLOAT ? 16 : 4;
    if (dst.byteLength !== w * h * bytesPer) throw new Error(`readPixels: destination has ${dst.byteLength} bytes, need ${w * h * bytesPer}`);
    if (x < 0 || y < 0 || x + w > tex.storage.width || y + h > tex.storage.height) throw new Error("readPixels: rect out of bounds");
    this.readPixelsCalls.push({ framebuffer: fb, rect: [x, y, w, h], format, type });
  }

  // --- Drawing ----------------------------------------------------------------

  drawArrays(_mode: number, _first: number, _count: number): void {
    this.calls.push("drawArrays");
    this.assertNoFeedbackLoop();
    const fb = this.#drawFramebuffer;
    if (fb !== null && this.checkFramebufferStatus(GL.DRAW_FRAMEBUFFER) !== GL.FRAMEBUFFER_COMPLETE) {
      throw new Error(`drawArrays: framebuffer #${fb.id} is incomplete`);
    }
    this.draws.push({
      framebuffer: fb,
      target: fb?.colorAttachment ?? null,
      sampled: new Map(this.#unitBindings),
      program: this.#program,
      viewport: this.#viewport,
      vertexArray: this.#vertexArray,
      uniforms: new Map(this.#program?.uniformValues ?? []),
    });
  }

  // ---------------------------------------------------------------------------

  #setUniform(setter: UniformRecord["setter"], loc: MockUniformLocation | null, values: number[], types: readonly string[]): void {
    this.calls.push(setter);
    if (loc === null) return; // like GL: a null location is silently ignored
    if (this.#program !== loc.program) throw new Error(`${setter}: location ${loc.name} belongs to program #${loc.program.id}, not the current program`);
    if (!types.includes(loc.type)) throw new Error(`${setter}: ${loc.name} is declared ${loc.type}`);
    if (!values.every(Number.isFinite)) throw new Error(`${setter}: non-finite value for ${loc.name}`);
    loc.program.uniformValues.set(loc.name, { setter, type: loc.type, values });
  }

  #boundFramebuffer(target: number): MockFramebuffer | null {
    return target === GL.READ_FRAMEBUFFER ? this.#readFramebuffer : this.#drawFramebuffer;
  }

  #requireBoundTexture(target: number, op: string): MockTexture {
    if (target !== GL.TEXTURE_2D) throw new Error(`${op}: unsupported target`);
    const tex = this.#unitBindings.get(this.#activeUnit);
    if (tex === undefined) throw new Error(`${op}: no texture bound to unit ${this.#activeUnit}`);
    return tex;
  }

  #assertAlive(obj: { readonly kind: string; readonly id: number; readonly deleted: boolean }, op: string): void {
    if (obj.deleted) throw new Error(`${op}: ${obj.kind} #${obj.id} was deleted`);
  }
}

/** View the mock as the DOM type the runtime expects. */
export function asGl(mock: MockWebGL2): WebGL2RenderingContext {
  return mock as unknown as WebGL2RenderingContext;
}

/** The mock record behind a GL handle returned by the mock. */
export function texOf(handle: WebGLTexture): MockTexture {
  return handle as unknown as MockTexture;
}

export function fbOf(handle: WebGLFramebuffer): MockFramebuffer {
  return handle as unknown as MockFramebuffer;
}

/** Alias under the DOM-style name. */
export { MockWebGL2 as MockWebGL2RenderingContext };
