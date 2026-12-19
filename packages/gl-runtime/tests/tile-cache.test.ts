import { describe, expect, it, vi } from "vitest";
import { DEFAULT_TILE_CACHE_BYTES, FboPool, LruTileCache, tileCacheKey, type PooledTarget, type TileCacheEntry, type TileEvictionReason } from "../src/index.js";
import { MockWebGL2, asGl } from "./mock-gl.js";

const KEY_A = "00000000000000aa";
const KEY_B = "00000000000000bb";

/** A pool plus a cache wired the way the renderer will wire them. */
function setup(maxBytes: number, extra: { evictOversized?: boolean } = {}) {
  const mock = new MockWebGL2();
  const pool = new FboPool(asGl(mock));
  const evicted: [string, TileEvictionReason][] = [];
  const onEvict = vi.fn((entry: TileCacheEntry, reason: TileEvictionReason) => {
    evicted.push([entry.key, reason]);
    pool.unpin(entry.target);
  });
  const cache = new LruTileCache({ maxBytes, onEvict, ...extra });
  /** A pinned R8 tile of `side x height` (side*height bytes). */
  const tile = (side = 10, height = side): PooledTarget => {
    const t = pool.acquire("R8", side, height);
    pool.pin(t);
    return t;
  };
  return { pool, cache, tile, evicted, onEvict };
}

describe("tileCacheKey", () => {
  it("combines content key and tile coordinates", () => {
    expect(tileCacheKey(KEY_A, 3, 7)).toBe(`${KEY_A}:3:7`);
    expect(tileCacheKey(KEY_A, 1, 23)).not.toBe(tileCacheKey(KEY_A, 12, 3));
  });

  it("rejects negative or fractional coordinates", () => {
    expect(() => tileCacheKey(KEY_A, -1, 0)).toThrow(RangeError);
    expect(() => tileCacheKey(KEY_A, 0, 0.5)).toThrow(RangeError);
  });
});

describe("LruTileCache", () => {
  it("defaults to a 256 MiB budget", () => {
    expect(DEFAULT_TILE_CACHE_BYTES).toBe(268435456);
    expect(new LruTileCache().maxBytes).toBe(DEFAULT_TILE_CACHE_BYTES);
    expect(() => new LruTileCache({ maxBytes: -1 })).toThrow(RangeError);
  });

  it("tracks hits, misses and hit rate", () => {
    const { cache, tile } = setup(10_000);
    expect(cache.getStats().hitRate).toBe(0);
    const t = tile();
    expect(cache.get(KEY_A, 0, 0)).toBeUndefined();
    cache.set(KEY_A, 0, 0, t);
    expect(cache.get(KEY_A, 0, 0)).toBe(t);
    expect(cache.get(KEY_A, 0, 0)).toBe(t);
    expect(cache.get(KEY_B, 0, 0)).toBeUndefined();
    expect(cache.getStats()).toEqual({
      entryCount: 1,
      totalBytes: 100,
      maxBytes: 10_000,
      hits: 2,
      misses: 2,
      evictions: 0,
      hitRate: 0.5,
    });
    // peek and has do not count.
    cache.peek(KEY_A, 0, 0);
    cache.has(KEY_B, 1, 1);
    expect(cache.getStats()).toMatchObject({ hits: 2, misses: 2 });
    cache.resetStats();
    expect(cache.getStats()).toMatchObject({ hits: 0, misses: 0, hitRate: 0 });
  });

  it("evicts least recently used entries first when over budget", () => {
    const { cache, tile, evicted, pool } = setup(300); // three 100-byte tiles fit
    cache.set(KEY_A, 0, 0, tile());
    cache.set(KEY_A, 1, 0, tile());
    cache.set(KEY_A, 2, 0, tile());
    expect(evicted).toEqual([]);
    cache.set(KEY_A, 3, 0, tile());
    expect(evicted).toEqual([[`${KEY_A}:0:0`, "budget"]]);
    cache.set(KEY_A, 4, 0, tile(20, 10)); // 200 bytes: 500 total, evicts the two oldest
    expect(evicted.map(([k]) => k)).toEqual([`${KEY_A}:0:0`, `${KEY_A}:1:0`, `${KEY_A}:2:0`]);
    expect(cache.entries().map((e) => e.key)).toEqual([`${KEY_A}:3:0`, `${KEY_A}:4:0`]);
    expect(cache.getStats()).toMatchObject({ entryCount: 2, totalBytes: 300, evictions: 3 });
    // Evicted textures went back to the pool's free list.
    expect(pool.getStats()).toMatchObject({ pinnedCount: 2, freeCount: 3 });
  });

  it("promotes an entry to most recently used on get", () => {
    const { cache, tile, evicted } = setup(300);
    cache.set(KEY_A, 0, 0, tile());
    cache.set(KEY_A, 1, 0, tile());
    cache.set(KEY_A, 2, 0, tile());
    cache.get(KEY_A, 0, 0); // 0:0 is now MRU, 1:0 is LRU
    cache.set(KEY_A, 3, 0, tile());
    expect(evicted).toEqual([[`${KEY_A}:1:0`, "budget"]]);
    expect(cache.entries().map((e) => e.tileX)).toEqual([2, 0, 3]);
  });

  it("replaces an existing key, evicting the old target", () => {
    const { cache, tile, evicted, onEvict } = setup(1000);
    const first = tile();
    const second = tile(20);
    cache.set(KEY_A, 0, 0, first);
    cache.set(KEY_B, 0, 0, tile());
    cache.set(KEY_A, 0, 0, second);
    expect(evicted).toEqual([[`${KEY_A}:0:0`, "replaced"]]);
    expect(onEvict.mock.calls[0]?.[0].target).toBe(first);
    expect(cache.peek(KEY_A, 0, 0)).toBe(second);
    expect(cache.getStats()).toMatchObject({ entryCount: 2, totalBytes: 400 + 100, evictions: 0 });
    // The replacement is MRU.
    expect(cache.entries().map((e) => e.contentKey)).toEqual([KEY_B, KEY_A]);
  });

  it("re-setting the same target refreshes recency without evicting it", () => {
    const { cache, tile, onEvict } = setup(1000);
    const t = tile();
    cache.set(KEY_A, 0, 0, t);
    cache.set(KEY_B, 0, 0, tile());
    cache.set(KEY_A, 0, 0, t);
    expect(onEvict).not.toHaveBeenCalled();
    expect(cache.getStats().totalBytes).toBe(200);
    expect(cache.entries().map((e) => e.contentKey)).toEqual([KEY_B, KEY_A]);
  });

  it("keeps a single oversized entry by default, evicting everything older", () => {
    const { cache, tile, evicted } = setup(150);
    cache.set(KEY_A, 0, 0, tile());
    const big = tile(20); // 400 bytes > 150
    expect(cache.set(KEY_A, 1, 0, big)).toBe(true);
    expect(evicted).toEqual([[`${KEY_A}:0:0`, "budget"]]);
    expect(cache.peek(KEY_A, 1, 0)).toBe(big);
    expect(cache.getStats()).toMatchObject({ entryCount: 1, totalBytes: 400 });
    // The next insert evicts it.
    cache.set(KEY_A, 2, 0, tile());
    expect(evicted.at(-1)).toEqual([`${KEY_A}:1:0`, "budget"]);
  });

  it("can be configured to evict an oversized entry immediately", () => {
    const { cache, tile, evicted } = setup(150, { evictOversized: true });
    expect(cache.set(KEY_A, 0, 0, tile(20))).toBe(false);
    expect(evicted).toEqual([[`${KEY_A}:0:0`, "budget"]]);
    expect(cache.getStats()).toMatchObject({ entryCount: 0, totalBytes: 0 });
  });

  it("clear() evicts every entry, oldest first", () => {
    const { cache, tile, evicted, pool } = setup(1000);
    cache.set(KEY_A, 0, 0, tile());
    cache.set(KEY_A, 0, 1, tile());
    cache.get(KEY_A, 0, 0);
    cache.clear();
    expect(evicted).toEqual([
      [`${KEY_A}:0:1`, "cleared"],
      [`${KEY_A}:0:0`, "cleared"],
    ]);
    expect(cache.getStats()).toMatchObject({ entryCount: 0, totalBytes: 0, hits: 1 });
    expect(pool.getStats()).toMatchObject({ pinnedCount: 0, freeCount: 2 });
  });

  it("delete() removes one entry", () => {
    const { cache, tile, evicted } = setup(1000);
    cache.set(KEY_A, 0, 0, tile());
    expect(cache.delete(KEY_A, 0, 0)).toBe(true);
    expect(cache.delete(KEY_A, 0, 0)).toBe(false);
    expect(evicted).toEqual([[`${KEY_A}:0:0`, "deleted"]]);
  });

  it("setMaxBytes() shrinks the cache LRU-first", () => {
    const { cache, tile, evicted } = setup(1000);
    for (let x = 0; x < 5; x += 1) cache.set(KEY_A, x, 0, tile());
    cache.setMaxBytes(250);
    expect(evicted.map(([k]) => k)).toEqual([`${KEY_A}:0:0`, `${KEY_A}:1:0`, `${KEY_A}:2:0`]);
    expect(cache.getStats()).toMatchObject({ entryCount: 2, totalBytes: 200, maxBytes: 250 });
  });

  it("charges real RGBA16F tile sizes against the default budget", () => {
    const mock = new MockWebGL2();
    const pool = new FboPool(asGl(mock));
    const cache = new LruTileCache({ onEvict: (e) => pool.unpin(e.target) });
    const t = pool.acquire("RGBA16F", 256, 256);
    pool.pin(t);
    cache.set(KEY_A, 0, 0, t);
    expect(cache.getStats().totalBytes).toBe(512 * 1024);
    // 512 tiles of 512 KiB fill 256 MiB exactly.
    expect(DEFAULT_TILE_CACHE_BYTES / t.bytes).toBe(512);
  });
});
