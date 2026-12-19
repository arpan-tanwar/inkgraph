/**
 * Byte-budgeted LRU cache of rendered tiles (docs/architecture.md, section
 * 5.4).
 *
 * Key: `(contentKey, tileX, tileY)`. Value: a pinned pooled texture holding
 * the tile's interior. Because content keys are Merkle hashes (section 4.1),
 * the cache is never invalidated explicitly: stale entries simply stop being
 * looked up and age out.
 *
 * The cache does not talk to the GPU. Evicted entries are handed to
 * `onEvict`, whose job is to give the texture back (normally
 * `pool.unpin(entry.target)`).
 *
 * Browser-safe: no DOM, no Node APIs.
 */
import type { PooledTarget } from "./fbo-pool.js";

/** Default cache budget: 256 MiB. */
export const DEFAULT_TILE_CACHE_BYTES = 256 * 1024 * 1024;

/** Cache key for one tile of one content key. Content keys are hex, so `:` never collides. */
export function tileCacheKey(contentKey: string, tileX: number, tileY: number): string {
  if (!Number.isInteger(tileX) || !Number.isInteger(tileY) || tileX < 0 || tileY < 0) {
    throw new RangeError(`tile coordinates must be non-negative integers, got (${tileX}, ${tileY})`);
  }
  return `${contentKey}:${tileX}:${tileY}`;
}

export interface TileCacheEntry {
  readonly key: string;
  readonly contentKey: string;
  readonly tileX: number;
  readonly tileY: number;
  readonly target: PooledTarget;
  /** Bytes charged against the budget (`target.bytes`). */
  readonly bytes: number;
}

export interface TileCacheStats {
  readonly entryCount: number;
  readonly totalBytes: number;
  readonly maxBytes: number;
  readonly hits: number;
  readonly misses: number;
  /** Entries removed to bring the cache back under budget (not replacements, `delete` or `clear`). */
  readonly evictions: number;
  /** `hits / (hits + misses)`, or 0 before the first lookup. */
  readonly hitRate: number;
}

/** Why an entry left the cache. */
export type TileEvictionReason = "budget" | "replaced" | "deleted" | "cleared";

export interface LruTileCacheOptions {
  /** Byte budget. Default {@link DEFAULT_TILE_CACHE_BYTES}. */
  readonly maxBytes?: number;
  /** Called for every entry that leaves the cache; release its texture here. */
  readonly onEvict?: (entry: TileCacheEntry, reason: TileEvictionReason) => void;
  /**
   * If true, an entry that alone exceeds `maxBytes` is evicted right after
   * insertion. By default the newest entry is never evicted by its own
   * insert, so a single oversized tile still caches (everything older goes).
   */
  readonly evictOversized?: boolean;
}

function assertBudget(maxBytes: number): void {
  if (!Number.isFinite(maxBytes) || maxBytes < 0) {
    throw new RangeError(`maxBytes must be a finite non-negative number, got ${maxBytes}`);
  }
}

/**
 * LRU over a `Map`, whose iteration order is insertion order: the first entry
 * is least recently used, `get` re-inserts to promote to most recently used.
 */
export class LruTileCache {
  readonly #entries = new Map<string, TileCacheEntry>();
  readonly #onEvict: ((entry: TileCacheEntry, reason: TileEvictionReason) => void) | undefined;
  readonly #evictOversized: boolean;
  #maxBytes: number;
  #totalBytes = 0;
  #hits = 0;
  #misses = 0;
  #evictions = 0;

  constructor(options: LruTileCacheOptions = {}) {
    const maxBytes = options.maxBytes ?? DEFAULT_TILE_CACHE_BYTES;
    assertBudget(maxBytes);
    this.#maxBytes = maxBytes;
    this.#onEvict = options.onEvict;
    this.#evictOversized = options.evictOversized ?? false;
  }

  get maxBytes(): number {
    return this.#maxBytes;
  }

  get totalBytes(): number {
    return this.#totalBytes;
  }

  get size(): number {
    return this.#entries.size;
  }

  /** Look up a tile, counting a hit or miss and promoting a hit to most recently used. */
  get(contentKey: string, tileX: number, tileY: number): PooledTarget | undefined {
    const key = tileCacheKey(contentKey, tileX, tileY);
    const entry = this.#entries.get(key);
    if (entry === undefined) {
      this.#misses += 1;
      return undefined;
    }
    this.#hits += 1;
    this.#entries.delete(key);
    this.#entries.set(key, entry);
    return entry.target;
  }

  /** Look up a tile without touching stats or recency. */
  peek(contentKey: string, tileX: number, tileY: number): PooledTarget | undefined {
    return this.#entries.get(tileCacheKey(contentKey, tileX, tileY))?.target;
  }

  has(contentKey: string, tileX: number, tileY: number): boolean {
    return this.#entries.has(tileCacheKey(contentKey, tileX, tileY));
  }

  /**
   * Insert a tile as most recently used, replacing (and evicting with reason
   * `"replaced"`) any entry under the same key that holds a different target,
   * then evict least recently used entries until `totalBytes <= maxBytes`.
   *
   * Returns true if the tile is cached after the call (false only when
   * `evictOversized` is set and the tile alone exceeds the budget).
   */
  set(contentKey: string, tileX: number, tileY: number, target: PooledTarget): boolean {
    const key = tileCacheKey(contentKey, tileX, tileY);
    const existing = this.#entries.get(key);
    if (existing !== undefined) {
      this.#remove(existing);
      if (existing.target !== target) this.#onEvict?.(existing, "replaced");
    }
    const entry: TileCacheEntry = Object.freeze({ key, contentKey, tileX, tileY, target, bytes: target.bytes });
    this.#entries.set(key, entry);
    this.#totalBytes += entry.bytes;
    this.#enforceBudget(this.#evictOversized ? undefined : key);
    return this.#entries.has(key);
  }

  /** Remove one tile, evicting it with reason `"deleted"`. Returns true if it was cached. */
  delete(contentKey: string, tileX: number, tileY: number): boolean {
    const entry = this.#entries.get(tileCacheKey(contentKey, tileX, tileY));
    if (entry === undefined) return false;
    this.#remove(entry);
    this.#onEvict?.(entry, "deleted");
    return true;
  }

  /** Evict every entry (reason `"cleared"`), oldest first. Stats counters are kept. */
  clear(): void {
    const all = [...this.#entries.values()];
    this.#entries.clear();
    this.#totalBytes = 0;
    for (const entry of all) this.#onEvict?.(entry, "cleared");
  }

  /** Change the budget, evicting least recently used entries if the cache no longer fits. */
  setMaxBytes(maxBytes: number): void {
    assertBudget(maxBytes);
    this.#maxBytes = maxBytes;
    this.#enforceBudget(undefined);
  }

  /** Entries from least to most recently used. */
  entries(): readonly TileCacheEntry[] {
    return [...this.#entries.values()];
  }

  getStats(): TileCacheStats {
    const lookups = this.#hits + this.#misses;
    return {
      entryCount: this.#entries.size,
      totalBytes: this.#totalBytes,
      maxBytes: this.#maxBytes,
      hits: this.#hits,
      misses: this.#misses,
      evictions: this.#evictions,
      hitRate: lookups === 0 ? 0 : this.#hits / lookups,
    };
  }

  /** Reset hit, miss and eviction counters. */
  resetStats(): void {
    this.#hits = 0;
    this.#misses = 0;
    this.#evictions = 0;
  }

  #remove(entry: TileCacheEntry): void {
    this.#entries.delete(entry.key);
    this.#totalBytes -= entry.bytes;
  }

  /** Evict LRU-first until within budget, never evicting `protectedKey`. */
  #enforceBudget(protectedKey: string | undefined): void {
    if (this.#totalBytes <= this.#maxBytes) return;
    for (const entry of [...this.#entries.values()]) {
      if (this.#totalBytes <= this.#maxBytes) break;
      if (entry.key === protectedKey) continue;
      this.#remove(entry);
      this.#evictions += 1;
      this.#onEvict?.(entry, "budget");
    }
  }
}
