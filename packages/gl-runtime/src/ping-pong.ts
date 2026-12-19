/**
 * Ping-pong scheduling for multi-draw kernels (docs/architecture.md, section
 * 5.3): separable blurs and iterative stencils such as `dot_gain@1`.
 *
 * WebGL forbids sampling a texture attached to the bound framebuffer, so the
 * draws alternate between the pass's assigned `output` and a `scratch`
 * texture borrowed from the pool for the duration of the pass. The parity is
 * arranged so the last draw always lands in `output`:
 *
 *     step i (0-based) of N:  read  = i === 0 ? source : previous write
 *                             write = (N - 1 - i) even ? output : scratch
 *
 *     N = 1:  source -> output
 *     N = 2:  source -> scratch, scratch -> output
 *     N = 3:  source -> output,  output -> scratch,  scratch -> output
 *     N = 4:  source -> scratch, scratch -> output,  output -> scratch, scratch -> output
 *
 * Consecutive steps always write different textures, so `read !== write` on
 * every step; `source` is only ever read. Scratch is borrowed only when
 * N >= 2 and is released in a `finally`, even if a draw throws.
 *
 * Browser-safe: no DOM, no Node APIs.
 */
import type { GlTextureFormat, PooledTarget } from "./fbo-pool.js";

/** The part of an `FboPool` ping-pong needs. */
export interface ScratchSource {
  acquire(format: GlTextureFormat, width: number, height: number): PooledTarget;
  release(target: PooledTarget): void;
}

/** One draw of a ping-pong sequence. */
export interface PingPongStep {
  /** 0-based step index. */
  readonly index: number;
  readonly iterations: number;
  /** Texture to sample: `source` on step 0, the previous step's write afterwards. */
  readonly read: WebGLTexture;
  /** Target to render into; bind `write.framebuffer`. Never holds `read`. */
  readonly write: PooledTarget;
  readonly isFirst: boolean;
  readonly isLast: boolean;
}

export interface PingPongOptions {
  /** Number of draws, an integer >= 1. */
  readonly iterations: number;
  /** The pass's input texture (margin-padded). Read on the first step only, never written. */
  readonly source: WebGLTexture;
  /** The pass's assigned output target. The last step always writes it. */
  readonly output: PooledTarget;
  /** Where the scratch texture is borrowed from; it gets `output`'s format and size. */
  readonly pool: ScratchSource;
  /** Issue one draw: bind `step.write.framebuffer`, sample `step.read`, draw. */
  readonly drawStep: (step: PingPongStep) => void;
}

export interface PingPongResult {
  /** Number of draws issued. */
  readonly draws: number;
  /** Whether a scratch texture was borrowed (iterations >= 2). */
  readonly usedScratch: boolean;
}

/** The target step `index` of `iterations` writes: output when the remaining step count is even. */
export function pingPongWritesOutput(index: number, iterations: number): boolean {
  return (iterations - 1 - index) % 2 === 0;
}

/** Run `iterations` ping-pong draws ending in `output`. See the module comment for the schedule. */
export function runPingPong(options: PingPongOptions): PingPongResult {
  const { iterations, source, output, pool, drawStep } = options;
  if (!Number.isInteger(iterations) || iterations < 1) {
    throw new RangeError(`ping-pong iterations must be an integer >= 1, got ${iterations}`);
  }
  if (source === output.texture) {
    throw new Error("ping-pong source must not be the output texture (the first draw would be a feedback loop)");
  }

  let scratch: PooledTarget | undefined;
  try {
    if (iterations >= 2) {
      scratch = pool.acquire(output.format, output.width, output.height);
      if (scratch.texture === source || scratch === output) {
        throw new Error("ping-pong scratch must differ from both the source and the output");
      }
    }
    let read: WebGLTexture = source;
    for (let index = 0; index < iterations; index += 1) {
      const write = pingPongWritesOutput(index, iterations) ? output : (scratch as PooledTarget);
      drawStep({ index, iterations, read, write, isFirst: index === 0, isLast: index === iterations - 1 });
      read = write.texture;
    }
    return { draws: iterations, usedScratch: scratch !== undefined };
  } finally {
    if (scratch !== undefined) pool.release(scratch);
  }
}
