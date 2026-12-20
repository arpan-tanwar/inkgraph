/**
 * @inkgraph/gl-runtime: executes an `inkplan` on a WebGL2 context.
 * Spec: docs/architecture.md, section 5.
 *
 * Stage 1: pass liveness and checkpoints, pooled render targets with
 * linear-scan aliasing, the LRU tile cache and ping-pong scheduling.
 * Stage 2: the kernel program cache with typed uniform upload, and
 * `InkGraphRenderer`, which executes plans full-frame or per tile.
 * Browser-safe: no Node APIs anywhere in this package's `src/`.
 */
export {
  OUTPUT_KERNEL_ID,
  computeLivenessIntervals,
  outputPassIndex,
  selectCheckpoints,
} from "./liveness.js";
export type { CheckpointKernelMeta, KernelMetaLookup, LivenessInterval } from "./liveness.js";

export { BYTES_PER_PIXEL, FboPool, assignAliasedTargets, bytesForTexture } from "./fbo-pool.js";
export type {
  AliasAssignment,
  AliasSlot,
  AssignAliasedTargetsOptions,
  FboPoolDisposeOptions,
  FboPoolOptions,
  FboPoolStats,
  GlTextureFormat,
  PooledTarget,
  TargetSpec,
} from "./fbo-pool.js";

export { DEFAULT_TILE_CACHE_BYTES, LruTileCache, tileCacheKey } from "./tile-cache.js";
export type {
  LruTileCacheOptions,
  TileCacheEntry,
  TileCacheStats,
  TileEvictionReason,
} from "./tile-cache.js";

export { pingPongWritesOutput, runPingPong } from "./ping-pong.js";
export type { PingPongOptions, PingPongResult, PingPongStep, ScratchSource } from "./ping-pong.js";

export { ProgramCache, ShaderCompileError } from "./program-cache.js";
export type {
  CompiledProgram,
  ProgramCacheDisposeOptions,
  ProgramCacheStats,
  RuntimeUniformValues,
  ShaderStage,
  TextureUnitBinding,
} from "./program-cache.js";

export { InkGraphRenderer } from "./renderer.js";
export type {
  ContextEventSource,
  ImageResourceData,
  InkGraphRendererOptions,
  RawImageData,
  RenderFullFrameOptions,
  RendererStats,
  ResourceStats,
  SetImageResourceOptions,
  TileResult,
} from "./renderer.js";
