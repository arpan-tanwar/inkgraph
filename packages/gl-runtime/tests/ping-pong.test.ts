import { describe, expect, it } from "vitest";
import { FboPool, pingPongWritesOutput, runPingPong, type PingPongStep } from "../src/index.js";
import { MockWebGL2, asGl, texOf } from "./mock-gl.js";

/** A pool, a source texture (the pass's margin-padded input) and the pass's output. */
function setup() {
  const mock = new MockWebGL2();
  const gl = asGl(mock);
  const pool = new FboPool(gl);
  const input = pool.acquire("R8", 260, 260);
  const output = pool.acquire("R8", 260, 260);
  return { mock, gl, pool, input, output };
}

/** A drawStep that drives the mock like the renderer will: bind write FBO, bind read texture, draw. */
function drawWith(gl: WebGL2RenderingContext, steps: PingPongStep[]) {
  return (step: PingPongStep): void => {
    steps.push(step);
    gl.bindFramebuffer(gl.FRAMEBUFFER, step.write.framebuffer);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, step.read);
    gl.drawArrays(gl.TRIANGLES, 0, 3); // the mock throws on a feedback loop
    gl.bindTexture(gl.TEXTURE_2D, null);
  };
}

describe("pingPongWritesOutput", () => {
  it("matches the documented schedules", () => {
    const schedule = (n: number) => Array.from({ length: n }, (_, i) => (pingPongWritesOutput(i, n) ? "O" : "S")).join("");
    expect(schedule(1)).toBe("O");
    expect(schedule(2)).toBe("SO");
    expect(schedule(3)).toBe("OSO");
    expect(schedule(4)).toBe("SOSO");
    expect(schedule(8)).toBe("SOSOSOSO");
  });
});

describe("runPingPong", () => {
  for (const iterations of [1, 2, 3, 4, 8]) {
    it(`runs ${iterations} iteration(s) without feedback loops, ending in output`, () => {
      const { mock, gl, pool, input, output } = setup();
      const steps: PingPongStep[] = [];
      const before = pool.getStats();
      const result = runPingPong({ iterations, source: input.texture, output, pool, drawStep: drawWith(gl, steps) });

      expect(result).toEqual({ draws: iterations, usedScratch: iterations >= 2 });
      expect(steps).toHaveLength(iterations);
      expect(mock.draws).toHaveLength(iterations);

      // First read is the source; source is never written.
      expect(steps[0]?.read).toBe(input.texture);
      for (const step of steps) expect(step.write).not.toBe(input);
      for (const draw of mock.draws) expect(draw.target).not.toBe(texOf(input.texture));

      // read !== write on every step, and each step reads the previous write.
      steps.forEach((step, i) => {
        expect(step.read).not.toBe(step.write.texture);
        expect(step.index).toBe(i);
        expect(step.isFirst).toBe(i === 0);
        expect(step.isLast).toBe(i === iterations - 1);
        if (i > 0) expect(step.read).toBe(steps[i - 1]?.write.texture);
      });

      // The last write is always the output.
      expect(steps.at(-1)?.write).toBe(output);
      expect(mock.draws.at(-1)?.target).toBe(texOf(output.texture));

      // Scratch only for N >= 2, sized like the output, and returned to the pool.
      const scratchTargets = new Set(steps.map((s) => s.write).filter((w) => w !== output));
      expect(scratchTargets.size).toBe(iterations >= 2 ? 1 : 0);
      for (const scratch of scratchTargets) {
        expect(scratch).toMatchObject({ format: output.format, width: output.width, height: output.height });
      }
      const after = pool.getStats();
      expect(after.inUseCount).toBe(before.inUseCount);
      expect(after.allocatedCount).toBe(before.allocatedCount + (iterations >= 2 ? 1 : 0));
    });
  }

  it("releases scratch when a draw throws", () => {
    const { pool, input, output } = setup();
    const before = pool.getStats().inUseCount;
    expect(() =>
      runPingPong({
        iterations: 4,
        source: input.texture,
        output,
        pool,
        drawStep: (step) => {
          if (step.index === 2) throw new Error("shader exploded");
        },
      }),
    ).toThrow("shader exploded");
    expect(pool.getStats().inUseCount).toBe(before);
    expect(pool.getStats().freeCount).toBe(1);
  });

  it("reuses one pooled scratch across consecutive passes", () => {
    const { gl, pool, input, output } = setup();
    runPingPong({ iterations: 2, source: input.texture, output, pool, drawStep: drawWith(gl, []) });
    runPingPong({ iterations: 3, source: input.texture, output, pool, drawStep: drawWith(gl, []) });
    expect(pool.getStats()).toMatchObject({ allocatedCount: 3, reuseCount: 1 });
  });

  it("rejects invalid iteration counts", () => {
    const { pool, input, output } = setup();
    for (const iterations of [0, -1, 1.5, Number.NaN]) {
      expect(() => runPingPong({ iterations, source: input.texture, output, pool, drawStep: () => {} })).toThrow(RangeError);
    }
    expect(pool.getStats().inUseCount).toBe(2);
  });

  it("rejects a source that is the output texture", () => {
    const { pool, output } = setup();
    expect(() => runPingPong({ iterations: 3, source: output.texture, output, pool, drawStep: () => {} })).toThrow(/feedback loop/);
  });

  it("the mock really catches feedback loops", () => {
    const { gl, output } = setup();
    gl.bindFramebuffer(gl.FRAMEBUFFER, output.framebuffer);
    gl.bindTexture(gl.TEXTURE_2D, output.texture);
    expect(() => gl.drawArrays(gl.TRIANGLES, 0, 3)).toThrow(/feedback loop/);
  });
});
