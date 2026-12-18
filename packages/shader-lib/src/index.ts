/**
 * @inkgraph/shader-lib: kernel manifest and shader assembler.
 *
 * This entry point is browser-safe (no Node APIs). Node code that wants to
 * read the `.glsl` files from disk imports `@inkgraph/shader-lib/node`;
 * bundlers can import the files directly via `@inkgraph/shader-lib/shaders/*`.
 */
export {
  BUILTIN_KERNEL_IDS,
  COMMON_MODULES,
  FRAGMENT_OUTPUT,
  FULLSCREEN_VERTEX_FILE,
  KERNEL_MANIFEST,
  PALETTE_ARRAY_LENGTH,
  RUNTIME_UNIFORMS,
  SHADER_DIRS,
  allShaderFiles,
  getCommonModule,
  getKernelMeta,
} from "./manifest.js";
export type {
  CommonModuleMeta,
  CommonModuleName,
  GlslUniformType,
  KernelMeta,
  KernelOutputType,
  ResourceInputMeta,
  TextureInputMeta,
  TexturePortType,
  UniformMeta,
} from "./manifest.js";

export {
  SHADER_HEADERS,
  SHADER_TARGETS,
  assembleFragmentShader,
  assembleVertexShader,
  checkBalance,
  findBannedPatterns,
  stripGlslComments,
  validateKernelSource,
} from "./assembler.js";
export type { AssembledShader, ShaderIssue, ShaderIssueCode, ShaderSourceMap, ShaderTarget } from "./assembler.js";
