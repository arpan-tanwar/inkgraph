import { describe, expect, it } from "vitest";

import {
  KNOB_DRAG_PX,
  KNOB_MAX_ANGLE,
  KNOB_MIN_ANGLE,
  clampNumber,
  dragDelta,
  dragToValue,
  formatControlValue,
  normalizeHexInput,
  parseControlInput,
  quantizeToStep,
  stepDecimals,
  stepDetent,
  valueToAngle,
} from "../src/lib/control-math";

describe("control math", () => {
  it("clamps, including NaN", () => {
    expect(clampNumber(5, 0, 1)).toBe(1);
    expect(clampNumber(-5, 0, 1)).toBe(0);
    expect(clampNumber(Number.NaN, 2, 3)).toBe(2);
  });

  it("counts step decimals", () => {
    expect(stepDecimals(1)).toBe(0);
    expect(stepDecimals(0.5)).toBe(1);
    expect(stepDecimals(0.01)).toBe(2);
    expect(stepDecimals(2.5e-7)).toBe(8);
    expect(stepDecimals(0)).toBe(0);
  });

  it("quantizes to the step grid without float noise", () => {
    expect(quantizeToStep(0.1 + 0.2, 0, 1, 0.01)).toBe(0.3);
    expect(quantizeToStep(87.4, 20, 150, 1)).toBe(87);
    expect(quantizeToStep(-91, -90, 90, 0.5)).toBe(-90);
    expect(quantizeToStep(3.26, 0, 10, 0.5)).toBe(3.5);
    expect(quantizeToStep(0.123, 0, 1, 0)).toBe(0.123);
  });

  it("maps values onto a 270° sweep", () => {
    expect(valueToAngle(0, 0, 1)).toBe(KNOB_MIN_ANGLE);
    expect(valueToAngle(1, 0, 1)).toBe(KNOB_MAX_ANGLE);
    expect(valueToAngle(0.5, 0, 1)).toBe(0);
    expect(valueToAngle(5, 5, 5)).toBe(KNOB_MIN_ANGLE);
  });

  it("drags a full range over KNOB_DRAG_PX, 10x slower with fine", () => {
    expect(dragToValue(0, KNOB_DRAG_PX, 0, 1, 0.01, false)).toBe(1);
    expect(dragToValue(0, KNOB_DRAG_PX, 0, 1, 0.01, true)).toBe(0.1);
    expect(dragToValue(0.5, -KNOB_DRAG_PX / 2, 0, 1, 0.01, false)).toBe(0);
    expect(dragDelta(KNOB_DRAG_PX, 20, 150, true)).toBeCloseTo(13, 9);
  });

  it("formats and parses values", () => {
    expect(formatControlValue(85, 1, "lpi")).toBe("85 lpi");
    expect(formatControlValue(15, 0.5, "°")).toBe("15.0°");
    expect(formatControlValue(0.22, 0.01)).toBe("0.22");
    expect(parseControlInput(" 12,5 ")).toBe(12.5);
    expect(parseControlInput("85 lpi")).toBe(85);
    expect(parseControlInput("abc")).toBeNull();
    expect(parseControlInput("--")).toBeNull();
  });

  it("normalizes hex input", () => {
    expect(normalizeHexInput("#ff3b1d")).toBe("#FF3B1D");
    expect(normalizeHexInput(" 1e40ff ")).toBe("#1E40FF");
    expect(normalizeHexInput("#FFF")).toBeNull();
    expect(normalizeHexInput("#GGGGGG")).toBeNull();
    expect(normalizeHexInput("#1234567")).toBeNull();
  });

  it("steps detents with wraparound", () => {
    expect(stepDetent(0, 1, 3)).toBe(1);
    expect(stepDetent(2, 1, 3)).toBe(0);
    expect(stepDetent(0, -1, 3)).toBe(2);
    expect(stepDetent(-1, 1, 3)).toBe(0);
    expect(stepDetent(-1, -1, 3)).toBe(2);
    expect(stepDetent(0, 1, 0)).toBe(-1);
  });
});
