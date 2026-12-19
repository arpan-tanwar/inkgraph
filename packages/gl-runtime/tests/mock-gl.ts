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
} as const;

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
}

export interface MockVertexArray {
  readonly kind: "vertexArray";
  readonly id: number;
  deleted: boolean;
}

export interface DrawRecord {
  readonly framebuffer: MockFramebuffer | null;
  readonly target: MockTexture | null;
  /** Textures bound to units at draw time, by unit index. */
  readonly sampled: ReadonlyMap<number, MockTexture>;
  readonly program: MockProgram | null;
}

export interface MockGlOptions {
  /** Whether `getExtension("EXT_color_buffer_float")` succeeds. Default true. */
  readonly colorBufferFloat?: boolean;
  /** Report every framebuffer as incomplete (allocation failure tests). */
  readonly forceIncompleteFramebuffers?: boolean;
  readonly maxTextureSize?: number;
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

  colorBufferFloat: boolean;
  forceIncompleteFramebuffers: boolean;
  readonly maxTextureSize: number;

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

  #nextId = 1;
  #extensionsEnabled = new Set<string>();
  #activeUnit = 0;
  readonly #unitBindings = new Map<number, MockTexture>();
  #drawFramebuffer: MockFramebuffer | null = null;
  #readFramebuffer: MockFramebuffer | null = null;
  #program: MockProgram | null = null;
  #vertexArray: MockVertexArray | null = null;

  constructor(options: MockGlOptions = {}) {
    this.colorBufferFloat = options.colorBufferFloat ?? true;
    this.forceIncompleteFramebuffers = options.forceIncompleteFramebuffers ?? false;
    this.maxTextureSize = options.maxTextureSize ?? 16384;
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
    return false;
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
    shader.compiled = shader.source.startsWith("#version 300 es");
  }

  getShaderParameter(shader: MockShader, pname: number): unknown {
    return pname === GL.COMPILE_STATUS ? shader.compiled : null;
  }

  getShaderInfoLog(shader: MockShader): string {
    return shader.compiled ? "" : "ERROR: 0:1: missing #version 300 es";
  }

  deleteShader(shader: MockShader | null): void {
    this.calls.push("deleteShader");
    if (shader === null) return;
    if (shader.deleted) throw new Error(`shader #${shader.id} deleted twice`);
    shader.deleted = true;
  }

  createProgram(): MockProgram {
    this.calls.push("createProgram");
    const program: MockProgram = { kind: "program", id: this.#nextId++, deleted: false, shaders: [], linked: false };
    this.programs.push(program);
    return program;
  }

  attachShader(program: MockProgram, shader: MockShader): void {
    this.calls.push("attachShader");
    this.#assertAlive(program, "attachShader");
    program.shaders.push(shader);
  }

  linkProgram(program: MockProgram): void {
    this.calls.push("linkProgram");
    this.#assertAlive(program, "linkProgram");
    program.linked = program.shaders.length === 2 && program.shaders.every((s) => s.compiled);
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

  viewport(_x: number, _y: number, _w: number, _h: number): void {
    this.calls.push("viewport");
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
    });
  }

  // ---------------------------------------------------------------------------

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
