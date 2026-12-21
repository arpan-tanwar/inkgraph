import { describe, expect, it } from "vitest";

import {
  DEFAULT_COALESCE_MS,
  DEFAULT_HISTORY_LIMIT,
  canRedo,
  canUndo,
  createHistory,
  pushHistory,
  redoHistory,
  replacePresent,
  undoHistory,
  type HistoryState,
} from "../src/lib/history";

function pushAll(state: HistoryState<number>, values: readonly number[], start = 0): HistoryState<number> {
  // 1s apart: never coalesce.
  return values.reduce((s, v, i) => pushHistory(s, v, { now: start + i * 1000 }), state);
}

describe("createHistory", () => {
  it("starts empty with defaults", () => {
    const h = createHistory("a");
    expect(h.past).toEqual([]);
    expect(h.future).toEqual([]);
    expect(h.present).toBe("a");
    expect(h.maxEntries).toBe(DEFAULT_HISTORY_LIMIT);
    expect(h.lastCoalesceKey).toBeNull();
    expect(canUndo(h)).toBe(false);
    expect(canRedo(h)).toBe(false);
    expect(DEFAULT_HISTORY_LIMIT).toBe(80);
    expect(DEFAULT_COALESCE_MS).toBe(450);
  });

  it("normalizes a bad limit", () => {
    expect(createHistory(0, 0).maxEntries).toBe(1);
    expect(createHistory(0, 3.7).maxEntries).toBe(3);
    expect(createHistory(0, Number.NaN).maxEntries).toBe(DEFAULT_HISTORY_LIMIT);
  });
});

describe("push / undo / redo", () => {
  it("pushes, undoes and redoes in order", () => {
    let h = pushAll(createHistory(0), [1, 2, 3]);
    expect(h.past).toEqual([0, 1, 2]);
    expect(h.present).toBe(3);

    h = undoHistory(h);
    expect(h.present).toBe(2);
    expect(h.future).toEqual([3]);
    h = undoHistory(h);
    expect(h.present).toBe(1);
    expect(h.future).toEqual([2, 3]);
    expect(canRedo(h)).toBe(true);

    h = redoHistory(h);
    expect(h.present).toBe(2);
    expect(h.past).toEqual([0, 1]);
    expect(h.future).toEqual([3]);
  });

  it("does not mutate the previous state", () => {
    const a = createHistory(0);
    const b = pushHistory(a, 1, { now: 0 });
    const c = undoHistory(b);
    expect(a.present).toBe(0);
    expect(a.past).toEqual([]);
    expect(b.present).toBe(1);
    expect(b.past).toEqual([0]);
    expect(c.present).toBe(0);
  });

  it("returns the same state when undo/redo has nothing to do", () => {
    const h = createHistory(0);
    expect(undoHistory(h)).toBe(h);
    expect(redoHistory(h)).toBe(h);
  });

  it("truncates the redo branch on a new push", () => {
    let h = pushAll(createHistory(0), [1, 2, 3]);
    h = undoHistory(undoHistory(h));
    expect(h.future).toEqual([2, 3]);
    h = pushHistory(h, 9, { now: 99_000 });
    expect(h.present).toBe(9);
    expect(h.future).toEqual([]);
    expect(h.past).toEqual([0, 1]);
    expect(canRedo(h)).toBe(false);
  });

  it("caps past at maxEntries, dropping the oldest", () => {
    const h = pushAll(createHistory(0, 3), [1, 2, 3, 4, 5]);
    expect(h.past).toEqual([2, 3, 4]);
    expect(h.present).toBe(5);
    const back = undoHistory(undoHistory(undoHistory(h)));
    expect(back.present).toBe(2);
    expect(canUndo(back)).toBe(false);
  });

  it("keeps the cap on redo too", () => {
    let h = pushAll(createHistory(0, 2), [1, 2]);
    h = undoHistory(h);
    h = redoHistory(h);
    expect(h.past.length).toBeLessThanOrEqual(2);
    expect(h.present).toBe(2);
  });

  it("is a no-op when pushing the same value (Object.is)", () => {
    const obj = { a: 1 };
    const h = createHistory(obj);
    expect(pushHistory(h, obj)).toBe(h);
    const n = createHistory(Number.NaN);
    expect(pushHistory(n, Number.NaN)).toBe(n);
    // Structurally equal but a different reference is a real edit.
    expect(pushHistory(h, { a: 1 }, { now: 0 }).past).toHaveLength(1);
  });
});

describe("coalescing", () => {
  it("collapses same-key pushes inside the window into one undo step", () => {
    let h = createHistory(0);
    h = pushHistory(h, 1, { coalesceKey: "knob:lpi", now: 1000 });
    h = pushHistory(h, 2, { coalesceKey: "knob:lpi", now: 1100 });
    h = pushHistory(h, 3, { coalesceKey: "knob:lpi", now: 1500 }); // 400ms after the previous push
    expect(h.present).toBe(3);
    expect(h.past).toEqual([0]);
    expect(undoHistory(h).present).toBe(0);
  });

  it("measures the window from the last push (a long continuous drag stays one step)", () => {
    let h = createHistory(0);
    for (let i = 1; i <= 20; i++) h = pushHistory(h, i, { coalesceKey: "drag:n1", now: i * 300 });
    expect(h.past).toEqual([0]);
    expect(h.present).toBe(20);
  });

  it("starts a new step when the window has elapsed", () => {
    let h = createHistory(0);
    h = pushHistory(h, 1, { coalesceKey: "k", now: 1000 });
    h = pushHistory(h, 2, { coalesceKey: "k", now: 1000 + DEFAULT_COALESCE_MS + 1 });
    expect(h.past).toEqual([0, 1]);
  });

  it("coalesces exactly at the window edge and honours a custom window", () => {
    let h = createHistory(0);
    h = pushHistory(h, 1, { coalesceKey: "k", now: 0 });
    h = pushHistory(h, 2, { coalesceKey: "k", now: DEFAULT_COALESCE_MS });
    expect(h.past).toEqual([0]);
    h = pushHistory(h, 3, { coalesceKey: "k", now: DEFAULT_COALESCE_MS + 60, coalesceMs: 50 });
    expect(h.past).toEqual([0, 2]);
  });

  it("does not coalesce across different keys or keyless pushes", () => {
    let h = createHistory(0);
    h = pushHistory(h, 1, { coalesceKey: "a", now: 0 });
    h = pushHistory(h, 2, { coalesceKey: "b", now: 10 });
    expect(h.past).toEqual([0, 1]);
    h = pushHistory(h, 3, { now: 20 });
    h = pushHistory(h, 4, { now: 30 });
    expect(h.past).toEqual([0, 1, 2, 3]);
  });

  it("clears the redo branch when coalescing", () => {
    let h = createHistory(0);
    h = pushHistory(h, 1, { coalesceKey: "k", now: 0 });
    h = pushHistory(h, 2, { now: 10_000 });
    h = undoHistory(h);
    expect(h.future).toEqual([2]);
    // Undo resets the coalesce key, so this starts a fresh step.
    h = pushHistory(h, 5, { coalesceKey: "k", now: 10_010 });
    expect(h.future).toEqual([]);
    expect(h.past).toEqual([0, 1]);
  });
});

describe("replacePresent", () => {
  it("swaps the present without an undo step and keeps both stacks", () => {
    let h = pushAll(createHistory(0), [1, 2]);
    h = undoHistory(h);
    const r = replacePresent(h, 42);
    expect(r.present).toBe(42);
    expect(r.past).toEqual(h.past);
    expect(r.future).toEqual(h.future);
    expect(replacePresent(r, 42)).toBe(r);
  });
});
