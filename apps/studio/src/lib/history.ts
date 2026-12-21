/**
 * Bounded, immutable undo/redo history with edit coalescing.
 *
 * Every operation returns a new {@link HistoryState}; the old one is never
 * touched, so a history can live directly in React state. Continuous gestures
 * (dragging a knob, moving a node) pass the same `coalesceKey` on every
 * intermediate push: pushes that arrive within `coalesceMs` of the previous
 * one replace `present` instead of growing `past`, so the whole gesture is a
 * single undo step.
 */

export const DEFAULT_HISTORY_LIMIT = 80;
export const DEFAULT_COALESCE_MS = 450;

export interface HistoryState<T> {
  /** Oldest first; `past[past.length - 1]` is what one undo restores. */
  readonly past: readonly T[];
  readonly present: T;
  /** Nearest first; `future[0]` is what one redo restores. */
  readonly future: readonly T[];
  /** Maximum length of `past`. */
  readonly maxEntries: number;
  /** Key of the last push, or `null` if it had none (or after undo/redo). */
  readonly lastCoalesceKey: string | null;
  /** Timestamp (ms) of the last push; `-Infinity` before any push. */
  readonly lastPushAt: number;
}

export interface PushOptions {
  /** Pushes sharing a key within `coalesceMs` collapse into one undo step. */
  readonly coalesceKey?: string;
  /** Current time in ms (defaults to `Date.now()`). */
  readonly now?: number;
  readonly coalesceMs?: number;
}

function normalizeLimit(maxEntries: number): number {
  if (!Number.isFinite(maxEntries)) return DEFAULT_HISTORY_LIMIT;
  return Math.max(1, Math.floor(maxEntries));
}

export function createHistory<T>(initial: T, maxEntries: number = DEFAULT_HISTORY_LIMIT): HistoryState<T> {
  return {
    past: [],
    present: initial,
    future: [],
    maxEntries: normalizeLimit(maxEntries),
    lastCoalesceKey: null,
    lastPushAt: Number.NEGATIVE_INFINITY,
  };
}

/**
 * Record `next` as the new present. Returns `state` itself when `next` is
 * the current present (`Object.is`), so reference equality means "nothing
 * changed". Any redo branch is discarded.
 */
export function pushHistory<T>(state: HistoryState<T>, next: T, options: PushOptions = {}): HistoryState<T> {
  if (Object.is(state.present, next)) return state;
  const now = options.now ?? Date.now();
  const coalesceMs = options.coalesceMs ?? DEFAULT_COALESCE_MS;
  const key = options.coalesceKey ?? null;

  const coalesce =
    key !== null && key === state.lastCoalesceKey && now - state.lastPushAt <= coalesceMs && now >= state.lastPushAt;

  if (coalesce) {
    return { ...state, present: next, future: [], lastPushAt: now };
  }

  const appended = [...state.past, state.present];
  const past = appended.length > state.maxEntries ? appended.slice(appended.length - state.maxEntries) : appended;
  return { ...state, past, present: next, future: [], lastCoalesceKey: key, lastPushAt: now };
}

export function canUndo<T>(state: HistoryState<T>): boolean {
  return state.past.length > 0;
}

export function canRedo<T>(state: HistoryState<T>): boolean {
  return state.future.length > 0;
}

/** Step back one entry. Returns `state` unchanged if there is nothing to undo. */
export function undoHistory<T>(state: HistoryState<T>): HistoryState<T> {
  const previous = state.past[state.past.length - 1];
  if (state.past.length === 0) return state;
  return {
    ...state,
    past: state.past.slice(0, -1),
    present: previous as T,
    future: [state.present, ...state.future],
    lastCoalesceKey: null,
    lastPushAt: Number.NEGATIVE_INFINITY,
  };
}

/** Step forward one entry. Returns `state` unchanged if there is nothing to redo. */
export function redoHistory<T>(state: HistoryState<T>): HistoryState<T> {
  if (state.future.length === 0) return state;
  const [next, ...rest] = state.future;
  const appended = [...state.past, state.present];
  const past = appended.length > state.maxEntries ? appended.slice(appended.length - state.maxEntries) : appended;
  return {
    ...state,
    past,
    present: next as T,
    future: rest,
    lastCoalesceKey: null,
    lastPushAt: Number.NEGATIVE_INFINITY,
  };
}

/**
 * Swap `present` without recording an undo step (for non-undoable syncs such
 * as auto-initialisation). `past` and `future` are kept.
 */
export function replacePresent<T>(state: HistoryState<T>, next: T): HistoryState<T> {
  if (Object.is(state.present, next)) return state;
  return { ...state, present: next };
}
