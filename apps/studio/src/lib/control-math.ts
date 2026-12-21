/**
 * Pure math shared by the tactile hardware controls (knob, detent switch,
 * color chip), kept out of the components so it can be unit-tested.
 */

/** Knob sweep: 270° from 7:30 to 4:30, angles in degrees clockwise from 12:00. */
export const KNOB_MIN_ANGLE = -135;
export const KNOB_MAX_ANGLE = 135;

/** Pixels of vertical drag that sweep a knob through its whole range. */
export const KNOB_DRAG_PX = 180;

export function clampNumber(value: number, min: number, max: number): number {
  if (Number.isNaN(value)) return min;
  return Math.min(max, Math.max(min, value));
}

/** Number of decimals in `step` (0.01 -> 2, 1 -> 0, 2.5e-3 -> 4). */
export function stepDecimals(step: number): number {
  if (!Number.isFinite(step) || step <= 0) return 0;
  const s = String(step);
  const exp = /e-(\d+)$/.exec(s);
  if (exp !== null) {
    const mantissa = s.split("e")[0] ?? "";
    return Number(exp[1]) + (mantissa.split(".")[1]?.length ?? 0);
  }
  return s.split(".")[1]?.length ?? 0;
}

/** Snap `value` to the step grid anchored at `min`, clamp to `[min, max]`, and strip float noise. */
export function quantizeToStep(value: number, min: number, max: number, step: number): number {
  const clamped = clampNumber(value, min, max);
  if (!(step > 0)) return clamped;
  const snapped = min + Math.round((clamped - min) / step) * step;
  const decimals = Math.max(stepDecimals(step), stepDecimals(min));
  return clampNumber(Number(snapped.toFixed(Math.min(12, decimals))), min, max);
}

/** Map a value to the knob's needle angle. */
export function valueToAngle(value: number, min: number, max: number): number {
  if (!(max > min)) return KNOB_MIN_ANGLE;
  const t = (clampNumber(value, min, max) - min) / (max - min);
  return KNOB_MIN_ANGLE + t * (KNOB_MAX_ANGLE - KNOB_MIN_ANGLE);
}

/** Unquantized value change for `dyPx` pixels of upward drag (`fine` = 0.1x). */
export function dragDelta(dyPx: number, min: number, max: number, fine: boolean): number {
  return (dyPx / KNOB_DRAG_PX) * (max - min) * (fine ? 0.1 : 1);
}

/** New value after dragging `dyPx` pixels upward from `startValue` (`fine` = 0.1x). */
export function dragToValue(startValue: number, dyPx: number, min: number, max: number, step: number, fine: boolean): number {
  return quantizeToStep(startValue + dragDelta(dyPx, min, max, fine), min, max, step);
}

/** Display string for a value at its step precision. */
export function formatControlValue(value: number, step: number, unit?: string): string {
  const decimals = Math.min(4, stepDecimals(step));
  const text = Number.isFinite(value) ? value.toFixed(decimals) : "--";
  return unit === undefined || unit === "" ? text : `${text}${unit === "°" ? "" : " "}${unit}`;
}

/** Parse what a user typed into a knob's exact-value field, or `null`. */
export function parseControlInput(text: string): number | null {
  const cleaned = text.trim().replace(/,/g, ".").replace(/[^0-9eE+\-.]/g, "");
  if (cleaned === "") return null;
  const n = Number(cleaned);
  return Number.isFinite(n) ? n : null;
}

/**
 * Normalize a typed hex color: accepts `#RRGGBB` or `RRGGBB` (any case,
 * surrounding whitespace ignored) and returns uppercase `#RRGGBB`, or `null`.
 */
export function normalizeHexInput(text: string): string | null {
  const t = text.trim();
  const body = t.startsWith("#") ? t.slice(1) : t;
  return /^[0-9A-Fa-f]{6}$/.test(body) ? `#${body.toUpperCase()}` : null;
}

/** Index of the next detent from `index` in `direction`, wrapping around `count`. */
export function stepDetent(index: number, direction: -1 | 1, count: number): number {
  if (count <= 0) return -1;
  const i = index < 0 ? (direction > 0 ? -1 : 0) : index;
  return (((i + direction) % count) + count) % count;
}
