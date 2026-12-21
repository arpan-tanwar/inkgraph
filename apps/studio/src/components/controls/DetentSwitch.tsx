/**
 * DetentSwitch: a chunky stepped hardware selector.
 *
 * A `radiogroup` of hard-bordered detents; the active one is printed solid
 * (dark bezel, or fluoro for "live" switches). Arrow keys step between
 * detents with wraparound and Home/End jump to the ends; focus follows the
 * selection (roving tabindex), as for a native radio group.
 */
import { memo, useId, useRef, type KeyboardEvent as ReactKeyboardEvent, type ReactElement } from "react";

import { stepDetent } from "../../lib/control-math";

export interface DetentOption<T extends string | number> {
  readonly value: T;
  readonly label: string;
  /** Tooltip / longer description. */
  readonly title?: string;
}

export interface DetentSwitchProps<T extends string | number> {
  readonly label: string;
  readonly options: readonly DetentOption<T>[];
  readonly value: T;
  readonly onChange: (value: T) => void;
  /** Active detent ink: `dark` (default) or `fluoro`. */
  readonly tone?: "dark" | "fluoro";
  readonly disabled?: boolean;
  /** Hide the label visually (it stays the group's accessible name). */
  readonly hideLabel?: boolean;
  readonly className?: string;
}

function DetentSwitchImpl<T extends string | number>({
  label,
  options,
  value,
  onChange,
  tone = "dark",
  disabled = false,
  hideLabel = false,
  className,
}: DetentSwitchProps<T>): ReactElement {
  const labelId = useId();
  const buttons = useRef<Array<HTMLButtonElement | null>>([]);
  const activeIndex = options.findIndex((o) => o.value === value);

  const select = (index: number): void => {
    const option = options[index];
    if (option === undefined || disabled) return;
    if (option.value !== value) onChange(option.value);
    buttons.current[index]?.focus();
  };

  const onKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (disabled || options.length === 0) return;
    let next: number | null = null;
    switch (e.key) {
      case "ArrowLeft":
      case "ArrowUp":
        next = stepDetent(activeIndex, -1, options.length);
        break;
      case "ArrowRight":
      case "ArrowDown":
        next = stepDetent(activeIndex, 1, options.length);
        break;
      case "Home":
        next = 0;
        break;
      case "End":
        next = options.length - 1;
        break;
      default:
        return;
    }
    e.preventDefault();
    select(next);
  };

  return (
    <div
      className={["hw-detent", `hw-detent--${tone}`, disabled ? "hw-detent--disabled" : "", className ?? ""]
        .filter(Boolean)
        .join(" ")}
    >
      <span id={labelId} className={hideLabel ? "visually-hidden" : "hw-detent__label"}>
        {label}
      </span>
      <div
        className="hw-detent__track"
        role="radiogroup"
        aria-labelledby={labelId}
        aria-disabled={disabled || undefined}
        onKeyDown={onKeyDown}
      >
        {options.map((option, i) => {
          const active = i === activeIndex;
          const focusable = active || (activeIndex === -1 && i === 0);
          return (
            <button
              key={String(option.value)}
              ref={(el) => {
                buttons.current[i] = el;
              }}
              type="button"
              role="radio"
              aria-checked={active}
              tabIndex={disabled ? -1 : focusable ? 0 : -1}
              disabled={disabled}
              title={option.title}
              className={["hw-detent__stop", active ? "hw-detent__stop--active" : ""].filter(Boolean).join(" ")}
              onClick={() => select(i)}
            >
              {option.label}
            </button>
          );
        })}
      </div>
    </div>
  );
}

export const DetentSwitch = memo(DetentSwitchImpl) as typeof DetentSwitchImpl;
