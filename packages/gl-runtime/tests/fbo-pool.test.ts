import { describe, expect, it, vi } from "vitest";
import {
  FboPool,
  assignAliasedTargets,
  bytesForTexture,
  computeLivenessIntervals,
  selectCheckpoints,
  type GlTextureFormat,
  type LivenessInterval,
} from "../src/index.js";
import { GL, MockWebGL2, asGl, fbOf, texOf } from "./mock-gl.js";
import { compileTwoColorRiso, diamondPlan, linearPlan } from "./helpers.js";

function makePool(options: { colorBufferFloat?: boolean } = {}) {
  const mock = new MockWebGL2(options);
  const onFallbackWarning = vi.fn<(message: string) => void>();
  const pool = new FboPool(asGl(mock), { onFallbackWarning });
  return { mock, pool, onFallbackWarning };
}

describe("bytesForTexture", () => {
  it("uses 8, 4 and 1 bytes per pixel", () => {
    expect(bytesForTexture("RGBA16F", 256, 256)).toBe(512 * 1024);
    expect(bytesForTexture("RGBA8", 256, 256)).toBe(256 * 1024);
    expect(bytesForTexture("R8", 260, 260)).toBe(260 * 260);
  });

  it("rejects non-positive and fractional sizes", () => {
    expect(() => bytesForTexture("R8", 0, 4)).toThrow(RangeError);
    expect(() => bytesForTexture("R8", 4, 2.5)).toThrow(RangeError);
  });
});

describe("FboPool allocation", () => {
  it("allocates immutable single-mip storage with LINEAR filtering and CLAMP_TO_EDGE", () => {
    const { mock, pool } = makePool();
    const cases: [GlTextureFormat, number][] = [
      ["RGBA16F", GL.RGBA16F],
      ["RGBA8", GL.RGBA8],
      ["R8", GL.R8],
    ];
    for (const [format, internalFormat] of cases) {
      const target = pool.acquire(format, 260, 130);
      const tex = texOf(target.texture);
      expect(mock.texStorageCalls.at(-1)).toMatchObject({ target: GL.TEXTURE_2D, levels: 1, internalFormat, width: 260, height: 130 });
      expect(tex.params.get(GL.TEXTURE_MIN_FILTER)).toBe(GL.LINEAR);
      expect(tex.params.get(GL.TEXTURE_MAG_FILTER)).toBe(GL.LINEAR);
      expect(tex.params.get(GL.TEXTURE_WRAP_S)).toBe(GL.CLAMP_TO_EDGE);
      expect(tex.params.get(GL.TEXTURE_WRAP_T)).toBe(GL.CLAMP_TO_EDGE);
      expect(target).toMatchObject({ format, width: 260, height: 130, bytes: bytesForTexture(format, 260, 130), pinned: false });
    }
    expect(mock.texStorageCalls).toHaveLength(3);
  });

  it("attaches one persistent framebuffer per texture and leaves bindings clean", () => {
    const { mock, pool } = makePool();
    const a = pool.acquire("R8", 64, 64);
    const b = pool.acquire("R8", 64, 64);
    expect(fbOf(a.framebuffer).colorAttachment).toBe(texOf(a.texture));
    expect(fbOf(b.framebuffer).colorAttachment).toBe(texOf(b.texture));
    expect(a.framebuffer).not.toBe(b.framebuffer);
    expect(mock.calls.filter((c) => c === "framebufferTexture2D")).toHaveLength(2);
    expect(mock.calls.filter((c) => c === "checkFramebufferStatus")).toHaveLength(2);
    expect(mock.boundDrawFramebuffer).toBeNull();
    expect(mock.boundTexture()).toBeNull();

    // Reusing a released target never re-attaches.
    pool.release(a);
    const again = pool.acquire("R8", 64, 64);
    expect(again).toBe(a);
    expect(mock.calls.filter((c) => c === "framebufferTexture2D")).toHaveLength(2);
  });

  it("throws and cleans up when the framebuffer is incomplete", () => {
    const mock = new MockWebGL2({ forceIncompleteFramebuffers: true });
    const pool = new FboPool(asGl(mock));
    expect(() => pool.acquire("RGBA8", 8, 8)).toThrow(/incomplete/);
    expect(mock.liveTextures).toHaveLength(0);
    expect(mock.liveFramebuffers).toHaveLength(0);
    expect(pool.getStats()).toMatchObject({ allocatedCount: 0, totalBytes: 0, inUseCount: 0 });
  });

  it("rejects invalid sizes", () => {
    const { pool } = makePool();
    expect(() => pool.acquire("R8", 0, 8)).toThrow(RangeError);
    expect(() => pool.acquire("R8", 8, -1)).toThrow(RangeError);
  });
});

describe("EXT_color_buffer_float fallback", () => {
  it("checks the extension once at construction", () => {
    const { mock, pool } = makePool();
    pool.acquire("RGBA16F", 4, 4);
    pool.acquire("RGBA16F", 8, 8);
    expect(mock.extensionRequests).toEqual(["EXT_color_buffer_float"]);
    expect(pool.usingFloatFallback).toBe(false);
  });

  it("serves RGBA16F as RGBA8 and warns exactly once", () => {
    const { mock, pool, onFallbackWarning } = makePool({ colorBufferFloat: false });
    expect(pool.usingFloatFallback).toBe(true);
    expect(onFallbackWarning).not.toHaveBeenCalled();
    const a = pool.acquire("RGBA16F", 16, 16);
    const b = pool.acquire("RGBA16F", 32, 32);
    pool.acquire("R8", 16, 16);
    expect(a.format).toBe("RGBA8");
    expect(a.bytes).toBe(16 * 16 * 4);
    expect(b.format).toBe("RGBA8");
    expect(mock.texStorageCalls.map((c) => c.internalFormat)).toEqual([GL.RGBA8, GL.RGBA8, GL.R8]);
    expect(onFallbackWarning).toHaveBeenCalledTimes(1);
    expect(onFallbackWarning.mock.calls[0]?.[0]).toMatch(/EXT_color_buffer_float/);
    expect(pool.getStats().usingFloatFallback).toBe(true);
  });

  it("pools fallback RGBA16F requests with RGBA8 ones", () => {
    const { pool } = makePool({ colorBufferFloat: false });
    const a = pool.acquire("RGBA8", 16, 16);
    pool.release(a);
    expect(pool.acquire("RGBA16F", 16, 16)).toBe(a);
  });

  it("would otherwise produce an incomplete RGBA16F framebuffer", () => {
    // Sanity check of the mock: without the extension enabled, RGBA16F is not color-renderable.
    const mock = new MockWebGL2({ colorBufferFloat: false });
    const gl = asGl(mock);
    const tex = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA16F, 4, 4);
    const fb = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    expect(gl.checkFramebufferStatus(gl.FRAMEBUFFER)).toBe(GL.FRAMEBUFFER_INCOMPLETE_ATTACHMENT);
  });
});

describe("FboPool lifecycle", () => {
  it("reuses released targets of the same format and size only", () => {
    const { pool } = makePool();
    const a = pool.acquire("R8", 64, 64);
    pool.release(a);
    expect(pool.acquire("R8", 64, 32)).not.toBe(a);
    expect(pool.acquire("RGBA8", 64, 64)).not.toBe(a);
    expect(pool.acquire("R8", 64, 64)).toBe(a);
    expect(pool.getStats()).toMatchObject({ allocatedCount: 3, reuseCount: 1, inUseCount: 3, freeCount: 0 });
  });

  it("tracks counts, bytes and peaks", () => {
    const { pool } = makePool();
    const a = pool.acquire("RGBA16F", 256, 256);
    const b = pool.acquire("RGBA16F", 256, 256);
    pool.release(a);
    pool.release(b);
    const c = pool.acquire("RGBA16F", 256, 256);
    expect(pool.getStats()).toEqual({
      allocatedCount: 2,
      freeCount: 1,
      inUseCount: 1,
      pinnedCount: 0,
      peakInUseCount: 2,
      totalBytes: 2 * 512 * 1024,
      peakBytes: 2 * 512 * 1024,
      reuseCount: 1,
      usingFloatFallback: false,
    });
    pool.release(c);
    expect(pool.trim()).toBe(2 * 512 * 1024);
    expect(pool.getStats()).toMatchObject({ allocatedCount: 0, freeCount: 0, totalBytes: 0, peakBytes: 2 * 512 * 1024 });
  });

  it("pins targets out of the pool and returns them on unpin", () => {
    const { pool } = makePool();
    const a = pool.acquire("R8", 32, 32);
    pool.pin(a);
    expect(a.pinned).toBe(true);
    expect(pool.getStats()).toMatchObject({ inUseCount: 0, pinnedCount: 1, freeCount: 0 });

    // A pinned target is never handed out again.
    const b = pool.acquire("R8", 32, 32);
    expect(b).not.toBe(a);
    pool.release(b);

    // trim() leaves pinned targets alone.
    pool.trim();
    expect(pool.owns(a)).toBe(true);

    pool.unpin(a);
    expect(a.pinned).toBe(false);
    expect(pool.getStats()).toMatchObject({ pinnedCount: 0, freeCount: 1 });
    expect(pool.acquire("R8", 32, 32)).toBe(a);
  });

  it("throws on double release", () => {
    const { pool } = makePool();
    const a = pool.acquire("R8", 8, 8);
    pool.release(a);
    expect(() => pool.release(a)).toThrow(/released twice/);
  });

  it("throws when releasing a pinned target", () => {
    const { pool } = makePool();
    const a = pool.acquire("R8", 8, 8);
    pool.pin(a);
    expect(() => pool.release(a)).toThrow(/pinned/);
    expect(pool.getStats().pinnedCount).toBe(1);
  });

  it("throws on invalid pin and unpin transitions", () => {
    const { pool } = makePool();
    const a = pool.acquire("R8", 8, 8);
    expect(() => pool.unpin(a)).toThrow(/not pinned/);
    pool.pin(a);
    expect(() => pool.pin(a)).toThrow(/only an acquired target/);
    pool.unpin(a);
    expect(() => pool.pin(a)).toThrow(/free/);
  });

  it("rejects targets from another pool", () => {
    const { pool } = makePool();
    const other = makePool().pool.acquire("R8", 8, 8);
    expect(() => pool.release(other)).toThrow(/does not belong/);
    expect(pool.owns(other)).toBe(false);
  });
});

describe("FboPool.dispose", () => {
  it("deletes every framebuffer and texture: free, in use and pinned", () => {
    const { mock, pool } = makePool();
    const free = pool.acquire("RGBA16F", 16, 16);
    pool.release(free);
    pool.acquire("R8", 16, 16);
    const pinned = pool.acquire("RGBA8", 16, 16);
    pool.pin(pinned);

    pool.dispose();
    expect(mock.textures).toHaveLength(3);
    expect(mock.framebuffers).toHaveLength(3);
    expect(mock.liveTextures).toHaveLength(0);
    expect(mock.liveFramebuffers).toHaveLength(0);
    expect(pool.getStats()).toMatchObject({ allocatedCount: 0, freeCount: 0, inUseCount: 0, pinnedCount: 0, totalBytes: 0 });
    expect(pool.disposed).toBe(true);
    expect(() => pool.acquire("R8", 4, 4)).toThrow(/after dispose/);
    expect(() => pool.dispose()).not.toThrow(); // idempotent: no double deletes
  });

  it("makes no GL delete calls after context loss", () => {
    const { mock, pool } = makePool();
    pool.acquire("RGBA16F", 16, 16);
    const p = pool.acquire("R8", 16, 16);
    pool.pin(p);
    pool.dispose({ contextLost: true });
    expect(mock.deleteCallCount).toBe(0);
    expect(mock.liveTextures).toHaveLength(2);
    expect(pool.getStats()).toMatchObject({ allocatedCount: 0, totalBytes: 0, pinnedCount: 0 });
  });
});

describe("assignAliasedTargets", () => {
  const rgba = (): { format: GlTextureFormat; width: number; height: number } => ({ format: "RGBA16F", width: 256, height: 256 });

  /** No two outputs sharing a slot may be live at the same pass. */
  function expectNoOverlap(intervals: readonly LivenessInterval[], slotOf: ReadonlyMap<string, number>): void {
    for (const a of intervals) {
      for (const b of intervals) {
        if (a === b || slotOf.get(a.node) === undefined || slotOf.get(a.node) !== slotOf.get(b.node)) continue;
        const overlap = a.startPass <= b.endPass && b.startPass <= a.endPass;
        expect(overlap, `${a.node} and ${b.node} share slot ${slotOf.get(a.node)}`).toBe(false);
      }
    }
  }

  /** Maximum number of intervals live at any one pass. */
  function maxOverlap(intervals: readonly LivenessInterval[]): number {
    const last = Math.max(...intervals.map((i) => i.endPass));
    let best = 0;
    for (let k = 0; k <= last; k += 1) best = Math.max(best, intervals.filter((i) => i.startPass <= k && k <= i.endPass).length);
    return best;
  }

  it("ping-pongs a linear chain between two textures", () => {
    const p = linearPlan(8);
    const intervals = computeLivenessIntervals(p);
    const { slots, slotOf } = assignAliasedTargets(intervals, rgba);
    expect(slots).toHaveLength(2);
    expect(slots.length).toBeLessThan(p.passes.length);
    expect([...slotOf.values()]).toEqual([0, 1, 0, 1, 0, 1, 0, 1, 0]);
    expectNoOverlap(intervals, slotOf);
  });

  it("needs three textures for a diamond, fewer than its pass count", () => {
    const p = diamondPlan();
    const intervals = computeLivenessIntervals(p);
    const { slots, slotOf } = assignAliasedTargets(intervals, rgba);
    expect(slots).toHaveLength(maxOverlap(intervals));
    expect(slots.length).toBe(3);
    expect(slots.length).toBeLessThan(p.passes.length);
    expectNoOverlap(intervals, slotOf);
    // src dies after `right` reads it (pass 2), so `mix` (pass 3) reuses its slot.
    expect(slotOf.get("mix")).toBe(slotOf.get("src"));
  });

  it("never gives a pass the slot of an input it reads", () => {
    const p = diamondPlan();
    const { slotOf } = assignAliasedTargets(computeLivenessIntervals(p), rgba);
    for (const pass of p.passes) {
      for (const producer of Object.values(pass.inputs)) expect(slotOf.get(producer)).not.toBe(slotOf.get(pass.node));
    }
  });

  it("aliases the two-color-riso fixture within separate format pools", () => {
    const riso = compileTwoColorRiso();
    const intervals = computeLivenessIntervals(riso);
    const formatOf = new Map(riso.passes.map((pass) => [pass.node, pass.output.format]));
    const { slots, slotOf, slotsPerPool } = assignAliasedTargets(intervals, (i) => ({
      format: formatOf.get(i.node) as GlTextureFormat,
      width: 256,
      height: 256,
    }));
    expectNoOverlap(intervals, slotOf);
    expect(slots.length).toBeLessThan(riso.passes.length);
    for (const slot of slots) for (const node of slot.nodes) expect(formatOf.get(node)).toBe(slot.format);
    for (const [key, count] of slotsPerPool) {
      const [format] = key.split(":");
      expect(count).toBe(maxOverlap(intervals.filter((i) => formatOf.get(i.node) === format)));
    }
  });

  it("keeps separate pools per size", () => {
    const intervals = computeLivenessIntervals(linearPlan(4));
    // Alternate between two sizes: same-size outputs are never adjacent, so each size pool needs one slot.
    const { slotsPerPool } = assignAliasedTargets(intervals, (i) => ({ format: "R8", width: i.startPass % 2 === 0 ? 256 : 260, height: 256 }));
    expect([...slotsPerPool.entries()].sort()).toEqual([
      ["R8:256x256", 1],
      ["R8:260x256", 1],
    ]);
  });

  it("gives retained (checkpoint) outputs dedicated slots that are never reused", () => {
    const p = diamondPlan();
    const intervals = computeLivenessIntervals(p);
    const retain = selectCheckpoints(p, () => undefined); // src (fan-out) and out
    const { slots, slotOf } = assignAliasedTargets(intervals, rgba, { retain });
    const srcSlot = slots[slotOf.get("src") as number];
    expect(srcSlot).toMatchObject({ retained: true, nodes: ["src"] });
    expect(slots[slotOf.get("out") as number]).toMatchObject({ retained: true, nodes: ["out"] });
    expectNoOverlap(intervals, slotOf);
  });

  it("skips outputs whose spec is null", () => {
    const intervals = computeLivenessIntervals(diamondPlan());
    const { slotOf } = assignAliasedTargets(intervals, (i) => (i.node === "src" ? null : rgba()));
    expect(slotOf.has("src")).toBe(false);
    expect(slotOf.size).toBe(4);
  });

  it("drives a real pool: acquiring per slot matches the assignment", () => {
    const { pool } = makePool();
    const p = linearPlan(6);
    const intervals = computeLivenessIntervals(p);
    // Simulate execution: acquire on write, release after the last read.
    const live = new Map<string, ReturnType<FboPool["acquire"]>>();
    p.passes.forEach((pass, k) => {
      live.set(pass.node, pool.acquire("RGBA16F", 256, 256));
      for (const interval of intervals) {
        if (interval.endPass === k && interval.startPass !== k) {
          pool.release(live.get(interval.node) as ReturnType<FboPool["acquire"]>);
          live.delete(interval.node);
        }
      }
    });
    expect(pool.getStats().allocatedCount).toBe(assignAliasedTargets(intervals, rgba).slots.length);
    expect(pool.getStats().peakInUseCount).toBe(2);
  });
});
