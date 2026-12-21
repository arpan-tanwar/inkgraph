/**
 * RotaryKnob: an SVG dial with a tick ring and a high-contrast needle.
 *
 * Drag vertically to turn (hold Shift for 0.1x precision), scroll the wheel,
 * or use the keyboard (Arrow keys, Shift for 10x steps, PageUp/PageDown,
 * Home/End). Double-click the value to type an exact number: Enter commits,
 * Escape cancels. `onChange` fires for every detent; `onCommit` once a
 * gesture ends (pointer up, wheel idle, key up, typed value), which is where
 * an undo history should close its coalescing window.
 */
import {
  memo,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent as ReactKeyboardEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";

import {
  KNOB_MAX_ANGLE,
  KNOB_MIN_ANGLE,
  clampNumber,
  dragDelta,
  formatControlValue,
  parseControlInput,
  quantizeToStep,
  valueToAngle,
} from "../../lib/control-math";

export interface RotaryKnobProps {
  readonly label: string;
  readonly value: number;
  readonly min: number;
  readonly max: number;
  readonly step?: number;
  readonly unit?: string;
  /** Needle color (default vermilion `#FF3B1D`). */
  readonly accent?: string;
  /** Dial diameter in px (default 56). */
  readonly size?: number;
  readonly disabled?: boolean;
  readonly format?: (value: number) => string;
  readonly onChange: (value: number) => void;
  readonly onCommit?: () => void;
  readonly className?: string;
}

const TICKS = 21;
const WHEEL_IDLE_MS = 220;

function polar(cx: number, cy: number, r: number, deg: number): readonly [number, number] {
  const rad = ((deg - 90) * Math.PI) / 180;
  return [cx + r * Math.cos(rad), cy + r * Math.sin(rad)];
}

export const RotaryKnob = memo(function RotaryKnob({
  label,
  value,
  min,
  max,
  step = 0.01,
  unit,
  accent = "#FF3B1D",
  size = 56,
  disabled = false,
  format,
  onChange,
  onCommit,
  className,
}: RotaryKnobProps) {
  const labelId = useId();
  const dialRef = useRef<HTMLDivElement>(null);
  /** `acc` is the unquantized dial position, so Shift (0.1x) can be toggled mid-drag without a jump. */
  const drag = useRef<{ pointerId: number; lastY: number; acc: number } | null>(null);
  const editingRef = useRef(false);
  const wheelTimer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [dragging, setDragging] = useState(false);

  // Latest props for the native wheel listener.
  const latest = useRef({ value, min, max, step, disabled, onChange, onCommit });
  latest.current = { value, min, max, step, disabled, onChange, onCommit };

  const display = format !== undefined ? format(value) : formatControlValue(value, step, unit);

  const emit = useCallback(
    (next: number) => {
      const q = quantizeToStep(next, min, max, step);
      if (q !== value) onChange(q);
    },
    [min, max, step, value, onChange],
  );

  // React's onWheel is passive; a native non-passive listener lets us preventDefault page scroll.
  useEffect(() => {
    const el = dialRef.current;
    if (el === null) return;
    const onWheel = (e: WheelEvent): void => {
      const s = latest.current;
      if (s.disabled) return;
      e.preventDefault();
      const dir = e.deltaY < 0 ? 1 : e.deltaY > 0 ? -1 : 0;
      if (dir === 0) return;
      const mult = e.shiftKey ? 10 : 1;
      const next = quantizeToStep(s.value + dir * s.step * mult, s.min, s.max, s.step);
      if (next !== s.value) s.onChange(next);
      if (wheelTimer.current !== null) clearTimeout(wheelTimer.current);
      wheelTimer.current = setTimeout(() => {
        wheelTimer.current = null;
        latest.current.onCommit?.();
      }, WHEEL_IDLE_MS);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      if (wheelTimer.current !== null) clearTimeout(wheelTimer.current);
    };
  }, []);

  const onPointerDown = (e: ReactPointerEvent<HTMLDivElement>): void => {
    if (disabled || editing || e.button !== 0) return;
    e.preventDefault();
    e.currentTarget.focus();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { pointerId: e.pointerId, lastY: e.clientY, acc: value };
    setDragging(true);
  };

  const onPointerMove = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current;
    if (d === null || d.pointerId !== e.pointerId) return;
    d.acc = clampNumber(d.acc + dragDelta(d.lastY - e.clientY, min, max, e.shiftKey), min, max);
    d.lastY = e.clientY;
    emit(d.acc);
  };

  const endDrag = (e: ReactPointerEvent<HTMLDivElement>): void => {
    const d = drag.current;
    if (d === null || d.pointerId !== e.pointerId) return;
    drag.current = null;
    setDragging(false);
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    onCommit?.();
  };

  const onKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (disabled) return;
    const mult = e.shiftKey ? 10 : 1;
    let next: number | null = null;
    switch (e.key) {
      case "ArrowUp":
      case "ArrowRight":
        next = value + step * mult;
        break;
      case "ArrowDown":
      case "ArrowLeft":
        next = value - step * mult;
        break;
      case "PageUp":
        next = value + step * 10;
        break;
      case "PageDown":
        next = value - step * 10;
        break;
      case "Home":
        next = min;
        break;
      case "End":
        next = max;
        break;
      case "Enter":
        beginEdit();
        e.preventDefault();
        return;
      default:
        return;
    }
    e.preventDefault();
    emit(next);
  };

  const onKeyUp = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (["ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "PageUp", "PageDown", "Home", "End"].includes(e.key)) {
      onCommit?.();
    }
  };

  function beginEdit(): void {
    if (disabled) return;
    editingRef.current = true;
    setDraft(String(value));
    setEditing(true);
  }

  const commitEdit = (): void => {
    if (!editingRef.current) return;
    editingRef.current = false;
    const parsed = parseControlInput(draft);
    setEditing(false);
    if (parsed !== null) {
      emit(parsed);
      onCommit?.();
    }
    dialRef.current?.focus();
  };

  const cancelEdit = (): void => {
    editingRef.current = false;
    setEditing(false);
    dialRef.current?.focus();
  };

  // --- Geometry ---
  const c = size / 2;
  const ringR = c - 3;
  const bodyR = c - 9;
  const angle = valueToAngle(value, min, max);
  const [nx, ny] = polar(c, c, bodyR - 3, angle);
  const [hx, hy] = polar(c, c, 4, angle);
  const ticks = Array.from({ length: TICKS }, (_, i) => {
    const a = KNOB_MIN_ANGLE + (i / (TICKS - 1)) * (KNOB_MAX_ANGLE - KNOB_MIN_ANGLE);
    const major = i % 5 === 0;
    const [x1, y1] = polar(c, c, ringR, a);
    const [x2, y2] = polar(c, c, ringR - (major ? 5 : 3), a);
    const lit = a <= angle + 1e-6;
    return { key: i, x1, y1, x2, y2, major, lit };
  });

  const style = { "--knob-accent": accent, "--knob-size": `${size}px` } as CSSProperties;

  return (
    <div
      className={["hw-knob", disabled ? "hw-knob--disabled" : "", dragging ? "hw-knob--dragging" : "", className ?? ""]
        .filter(Boolean)
        .join(" ")}
      style={style}
    >
      <span id={labelId} className="hw-knob__label">
        {label}
      </span>
      <div
        ref={dialRef}
        className="hw-knob__dial"
        role="slider"
        tabIndex={disabled ? -1 : 0}
        aria-labelledby={labelId}
        aria-valuemin={min}
        aria-valuemax={max}
        aria-valuenow={value}
        aria-valuetext={display}
        aria-disabled={disabled || undefined}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onKeyDown={onKeyDown}
        onKeyUp={onKeyUp}
        onDoubleClick={beginEdit}
        title="Drag ↕ (Shift: fine) · wheel · double-click to type"
      >
        <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} aria-hidden="true" focusable="false">
          {ticks.map((t) => (
            <line
              key={t.key}
              x1={t.x1}
              y1={t.y1}
              x2={t.x2}
              y2={t.y2}
              className={["hw-knob__tick", t.major ? "hw-knob__tick--major" : "", t.lit ? "hw-knob__tick--lit" : ""]
                .filter(Boolean)
                .join(" ")}
            />
          ))}
          <circle cx={c + 2} cy={c + 2} r={bodyR} className="hw-knob__shadow" />
          <circle cx={c} cy={c} r={bodyR} className="hw-knob__body" />
          <circle cx={c} cy={c} r={bodyR - 5} className="hw-knob__cap" />
          <line x1={hx} y1={hy} x2={nx} y2={ny} className="hw-knob__needle" />
          <circle cx={c} cy={c} r={2.5} className="hw-knob__hub" />
        </svg>
      </div>
      {editing ? (
        <input
          className="hw-knob__input"
          value={draft}
          autoFocus
          inputMode="decimal"
          aria-label={`${label} exact value`}
          onChange={(e) => setDraft(e.target.value)}
          onBlur={commitEdit}
          onKeyDown={(e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              commitEdit();
            } else if (e.key === "Escape") {
              e.preventDefault();
              cancelEdit();
            }
          }}
        />
      ) : (
        <button type="button" className="hw-knob__value" onDoubleClick={beginEdit} disabled={disabled} tabIndex={-1}>
          {display}
        </button>
      )}
    </div>
  );
});
